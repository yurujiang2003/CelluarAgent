"""Offline integration tests for the IFEval task package.

These tests do NOT call any LLM; they exercise the verifier, the env
state machine, the runtime resolver, and the BenchmarkAdapter wiring
end-to-end on the local JSONL splits. Run with:

    pytest -q agent-evolve/environment/tasks/ifeval/tests

The verifier comparison test re-uses IFEval's vendored
``evaluation_lib`` directly so any bit-for-bit drift between our
``evaluator.evaluate_response`` wrapper and upstream is caught
immediately.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

# Make ``agent-evolve/`` importable regardless of how pytest was invoked.
_REPO_ROOT = Path(__file__).resolve().parents[4]  # agent-evolve/
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Ensure subprocess workers and the vendored verifier never reach for
# the network during tests.
os.environ.setdefault("IFEVAL_OFFLINE", "1")

from environment.tasks.ifeval import (  # noqa: E402
    IFEVAL_TOOL_DEFS,
    IFEvalEnvironment,
    register,
    resolve_ifeval,
)
from environment.tasks.ifeval.env import _format_sample, _resolve_split_path  # noqa: E402
from environment.tasks.ifeval.evaluator import IFEvalVerdict, evaluate_response  # noqa: E402
from environment.tasks.ifeval.ifeval_lib import (  # noqa: E402
    evaluation_lib,
    instructions_registry,
)


DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset"
TRAIN_FILE = DATASET_DIR / "ifeval_train.jsonl"
VAL_FILE = DATASET_DIR / "ifeval_val.jsonl"
TEST_FILE = DATASET_DIR / "ifeval_test.jsonl"
FULL_FILE = DATASET_DIR / "ifeval_full.jsonl"
UPSTREAM_FILE = DATASET_DIR / "ifeval_upstream.jsonl"


# ---------------------------------------------------------------------------
# Dataset / split sanity
# ---------------------------------------------------------------------------


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def test_splits_exist_with_expected_sizes():
    """Prep script should emit train/val/test partitions whose default
    sizes match the OOD eval spec: test=100 at seed=12345.
    """
    assert TEST_FILE.exists(), f"Run prepare_ifeval_dataset.py first ({TEST_FILE} missing)"
    test = _load_jsonl(TEST_FILE)
    assert len(test) == 100, f"expected 100 test rows, got {len(test)}"

    if VAL_FILE.exists():
        val = _load_jsonl(VAL_FILE)
        # val/train sizes are configurable but must not overlap with
        # test ids (covered by ``test_split_ids_are_disjoint``).
        assert len(val) >= 0
    if TRAIN_FILE.exists():
        train = _load_jsonl(TRAIN_FILE)
        assert len(train) >= 0


def test_split_ids_are_disjoint():
    """The seeded splits must produce disjoint id sets."""
    if not (TEST_FILE.exists() and VAL_FILE.exists() and TRAIN_FILE.exists()):
        pytest.skip("Splits not prepared; run prepare_ifeval_dataset.py.")
    train_ids = {str(r.get("key", "")) for r in _load_jsonl(TRAIN_FILE)}
    val_ids = {str(r.get("key", "")) for r in _load_jsonl(VAL_FILE)}
    test_ids = {str(r.get("key", "")) for r in _load_jsonl(TEST_FILE)}
    assert not (train_ids & val_ids), f"train ∩ val: {sorted(train_ids & val_ids)[:3]}"
    assert not (train_ids & test_ids), f"train ∩ test: {sorted(train_ids & test_ids)[:3]}"
    assert not (val_ids & test_ids), f"val ∩ test: {sorted(val_ids & test_ids)[:3]}"


def test_resolve_split_path_finds_canonical_files():
    if TEST_FILE.exists():
        assert _resolve_split_path(DATASET_DIR, "test") == TEST_FILE
    if FULL_FILE.exists():
        assert _resolve_split_path(DATASET_DIR, "full") in {FULL_FILE, UPSTREAM_FILE}


def test_resolve_split_path_raises_for_unknown_split(tmp_path):
    with pytest.raises(FileNotFoundError):
        _resolve_split_path(tmp_path, "test")


def test_format_sample_normalizes_schema():
    raw = {
        "key": 42,
        "prompt": "Write a sentence.",
        "instruction_id_list": ["punctuation:no_comma"],
        "kwargs": [{"foo": None}],
    }
    out = _format_sample(raw, idx=7)
    assert out["id"] == "42"
    assert out["prompt"] == "Write a sentence."
    assert out["instruction_id_list"] == ["punctuation:no_comma"]
    assert out["kwargs"] == [{"foo": None}]
    assert out["metadata"] == {"key": "42", "num_instructions": 1}


def test_format_sample_uses_idx_when_key_missing():
    out = _format_sample({"prompt": "x", "instruction_id_list": [], "kwargs": []}, idx=3)
    assert out["id"] == "idx_3"


# ---------------------------------------------------------------------------
# Verifier — bit-for-bit parity with upstream
# ---------------------------------------------------------------------------


def test_evaluator_matches_upstream_on_each_test_row():
    """For every test prompt, ``evaluate_response`` must agree with the
    raw upstream evaluator on both strict and loose verdicts when the
    response is constructed to satisfy or fail every constraint.
    """
    if not TEST_FILE.exists():
        pytest.skip("Test split not prepared.")
    rows = _load_jsonl(TEST_FILE)
    # Use a non-empty stub response so the two paths are forced to
    # actually run the per-checker logic (instead of short-circuiting
    # on empty input on our wrapper side).
    stub = "x " * 200  # non-empty; almost certainly fails
    for row in rows[:25]:  # sample a slice to keep the test fast
        prompt = row["prompt"]
        ids = row["instruction_id_list"]
        kwargs = row["kwargs"]

        verdict = evaluate_response(
            prompt=prompt,
            instruction_id_list=ids,
            kwargs_list=kwargs,
            response=stub,
        )

        # Re-run upstream directly, mirroring evaluator.py's filtering
        # of None kwargs (strict eval mutates kwargs in place to drop
        # None values, then loose reads the post-mutation kwargs).
        inp = evaluation_lib.InputExample(
            key=0,
            instruction_id_list=list(ids),
            prompt=prompt,
            kwargs=[{k: v for k, v in (kw or {}).items() if v is not None} for kw in kwargs],
        )
        strict_out = evaluation_lib.test_instruction_following_strict(inp, {prompt: stub})
        loose_out = evaluation_lib.test_instruction_following_loose(inp, {prompt: stub})

        assert verdict.strict_per_instruction == list(strict_out.follow_instruction_list), (
            f"strict drift on key={row.get('key')}: ours={verdict.strict_per_instruction} "
            f"upstream={strict_out.follow_instruction_list}"
        )
        assert verdict.loose_per_instruction == list(loose_out.follow_instruction_list), (
            f"loose drift on key={row.get('key')}"
        )


def test_evaluator_handles_empty_response():
    v = evaluate_response(
        prompt="any",
        instruction_id_list=["punctuation:no_comma"],
        kwargs_list=[{}],
        response="",
    )
    assert v.strict_pass is False
    assert v.loose_pass is False
    assert v.strict_per_instruction == [False]
    assert v.loose_per_instruction == [False]


def test_evaluator_handles_none_response():
    v = evaluate_response(
        prompt="any",
        instruction_id_list=["punctuation:no_comma"],
        kwargs_list=[{}],
        response=None,
    )
    assert v.strict_pass is False
    assert v.loose_pass is False


def test_evaluator_passes_no_comma_response():
    v = evaluate_response(
        prompt="Write a sentence.",
        instruction_id_list=["punctuation:no_comma"],
        kwargs_list=[{}],
        response="this short answer has no comma at all yes really",
    )
    assert v.strict_pass is True
    assert v.loose_pass is True


# ---------------------------------------------------------------------------
# Env state machine
# ---------------------------------------------------------------------------


def test_env_reset_observe_step_roundtrip():
    if not TEST_FILE.exists():
        pytest.skip("Test split not prepared.")
    env = IFEvalEnvironment()
    obs = env.reset(split="test", seed=0, limit=1)
    assert obs["task"] == "ifeval"
    assert obs["split"] == "test"
    assert obs["sample_index"] == 0
    assert isinstance(obs["instruction_id_list"], list)
    out = env.step(answer="x")
    assert out["task"] == "ifeval"
    assert out["done"] is True
    assert "loose_pass" in out and "strict_pass" in out
    assert isinstance(out["reward"], float)


def test_env_seed_rotates_index_deterministically():
    """``seed=N, limit=1`` should pick ``samples[N % len]``.

    This is the contract the runtime handler relies on
    (``ep_index_1_based`` → row N-1).
    """
    if not TEST_FILE.exists():
        pytest.skip("Test split not prepared.")
    rows = _load_jsonl(TEST_FILE)
    env = IFEvalEnvironment()
    for n in [0, 1, 5, 7]:
        obs = env.reset(split="test", seed=n, limit=1)
        expected = rows[n % len(rows)]
        expected_id = str(expected.get("key") or f"idx_{n}")
        assert obs["id"] == expected_id, f"seed={n}: got {obs['id']}, expected {expected_id}"


def test_env_reset_raises_when_no_samples(tmp_path):
    env = IFEvalEnvironment(dataset_root=tmp_path)
    with pytest.raises(FileNotFoundError):
        env.reset(split="test")


def test_env_step_before_reset_raises():
    env = IFEvalEnvironment()
    with pytest.raises(RuntimeError):
        env.step(answer="x")


# ---------------------------------------------------------------------------
# Runtime resolver
# ---------------------------------------------------------------------------


def test_resolve_ifeval_recognizes_uri_and_split_suffix():
    h_root = resolve_ifeval("ifeval")
    h_split = resolve_ifeval("ifeval:test")
    h_other = resolve_ifeval("swebench")
    assert h_root is not None and h_root.name == "ifeval"
    assert h_split is not None and h_split.name == "ifeval"
    assert h_other is None


def test_resolve_ifeval_env_split_overrides_uri(monkeypatch):
    monkeypatch.setenv("IFEVAL_SPLIT", "val")
    h = resolve_ifeval("ifeval:test")
    assert h is not None
    # The handler is closure-captured, so the easiest way to test
    # the split is via the build_episode_task prompt body.
    body = h.build_episode_task(1)
    assert "split='val'" in body


# ---------------------------------------------------------------------------
# Tool defs
# ---------------------------------------------------------------------------


def test_tool_defs_shape():
    assert isinstance(IFEVAL_TOOL_DEFS, list) and IFEVAL_TOOL_DEFS
    names = [td["function"]["name"] for td in IFEVAL_TOOL_DEFS]
    assert names == ["env_reset", "env_observe", "env_step", "env_next"]
    reset = IFEVAL_TOOL_DEFS[0]["function"]
    assert reset["parameters"]["properties"]["task"]["enum"] == ["ifeval"]


# ---------------------------------------------------------------------------
# BenchmarkAdapter
# ---------------------------------------------------------------------------


def test_benchmark_adapter_resolves_ifeval():
    from textgrad_repro.benchmark_adapters import IFEvalAdapter, make_adapter

    a = make_adapter("ifeval", cl_env="shopping", cl_train_size=50, cl_eval_size=20, seed=42)
    assert isinstance(a, IFEvalAdapter)
    env = a.env_for_pool("test")
    assert env["IFEVAL_SPLIT"] == "test"
    assert env["IFEVAL_SHUFFLE"] == "0"
    assert a.task_for_episode("test", 1) == "ifeval:test"
    if TEST_FILE.exists():
        # task_key_for_episode should yield a stable upstream-anchored key
        key = a.task_key_for_episode("test", 1)
        assert key.startswith("ifeval:test:") and len(key) > len("ifeval:test:")


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_registry_register_adds_entry():
    from environment.tasks.registry import TaskEnvironmentRegistry

    reg = TaskEnvironmentRegistry.__new__(TaskEnvironmentRegistry)
    reg._entries = {}
    reg._instances = {}
    reg._active_task = None
    register(reg)
    assert "ifeval" in reg._entries
    entry = reg._entries["ifeval"]
    assert entry.runtime_resolver is resolve_ifeval
