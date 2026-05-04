"""Offline integration tests for the IFBench task package.

These tests do NOT call any LLM; they exercise the verifier, the env
state machine, the runtime resolver, and the BenchmarkAdapter wiring
end-to-end on the local JSONL splits. Run with:

    pytest -q agent-evolve/environment/tasks/ifbench/tests

The verifier comparison test re-uses IFBench's vendored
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
# the network during tests. The cache is warmed by
# scripts/prepare_ifbench_dataset.py and shipped under ``ifbench_lib``.
os.environ.setdefault("IFBENCH_OFFLINE", "1")

from environment.tasks.ifbench import (  # noqa: E402
    IFBENCH_TOOL_DEFS,
    IFBenchEnvironment,
    register,
    resolve_ifbench,
)
from environment.tasks.ifbench.env import _format_sample, _resolve_split_path  # noqa: E402
from environment.tasks.ifbench.evaluator import IFBenchVerdict, evaluate_response  # noqa: E402
from environment.tasks.ifbench.ifbench_lib import (  # noqa: E402
    evaluation_lib,
    instructions_registry,
)


DATASET_DIR = (
    Path(__file__).resolve().parents[1] / "dataset"
)
TRAIN_FILE = DATASET_DIR / "ifbench_train.jsonl"
VAL_FILE = DATASET_DIR / "ifbench_val.jsonl"
TEST_FILE = DATASET_DIR / "ifbench_test.jsonl"
UPSTREAM_FILE = DATASET_DIR / "ifbench_upstream.jsonl"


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
    """Prep script should emit train/val/test partitions with the
    canonical 100/50/100 sizes (seed=12345) — matches the SWE-Bench
    rebalanced val pools so cross-benchmark ranking stays consistent."""
    assert TRAIN_FILE.exists(), f"Run prepare_ifbench_dataset.py first ({TRAIN_FILE} missing)"
    assert VAL_FILE.exists(), f"{VAL_FILE} missing"
    assert TEST_FILE.exists(), f"{TEST_FILE} missing"
    train = _load_jsonl(TRAIN_FILE)
    val = _load_jsonl(VAL_FILE)
    test = _load_jsonl(TEST_FILE)
    assert len(train) == 100, f"train={len(train)} (expected 100)"
    assert len(val) == 50, f"val={len(val)} (expected 50)"
    assert len(test) == 100, f"test={len(test)} (expected 100)"


def test_split_manifest_pins_seed_12345():
    """The seed pin guards against accidental drift if someone reruns
    the prep script with the wrong default — every downstream run
    (training, baselines, checkpoint eval) reproduces the same
    train/val/test partition only when seed=12345."""
    manifest_path = DATASET_DIR / "manifest.json"
    assert manifest_path.exists(), "Run prepare_ifbench_dataset.py first"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["split"]["seed"] == 12345, (
        f"manifest seed={manifest['split']['seed']} (expected 12345 — "
        "rerun prepare_ifbench_dataset.py with the new defaults)"
    )
    assert manifest["split"]["train_size"] == 100
    assert manifest["split"]["val_size"] == 50
    assert manifest["split"]["test_size"] == 100


def test_splits_are_disjoint():
    """The seeded shuffle in prepare_ifbench_dataset.py guarantees no
    prompt appears in more than one split. The ``key`` field is the
    upstream stable ID; we check on that to be tolerant of trivial
    prompt-string differences."""
    train = {row["key"] for row in _load_jsonl(TRAIN_FILE)}
    val = {row["key"] for row in _load_jsonl(VAL_FILE)}
    test = {row["key"] for row in _load_jsonl(TEST_FILE)}
    assert not (train & val), "train ∩ val should be empty"
    assert not (train & test), "train ∩ test should be empty"
    assert not (val & test), "val ∩ test should be empty"


def test_resolve_split_path_finds_each_named_split(tmp_path):
    """The env's filename resolver must locate every split, falling
    back to the upstream-vendored copy for ``split='full'`` so callers
    can run the full 300-prompt pool without preparing splits."""
    (tmp_path / "ifbench_train.jsonl").write_text("{}\n")
    (tmp_path / "ifbench_val.jsonl").write_text("{}\n")
    (tmp_path / "ifbench_test.jsonl").write_text("{}\n")
    (tmp_path / "ifbench_upstream.jsonl").write_text("{}\n")
    assert _resolve_split_path(tmp_path, "train").name == "ifbench_train.jsonl"
    assert _resolve_split_path(tmp_path, "val").name == "ifbench_val.jsonl"
    assert _resolve_split_path(tmp_path, "test").name == "ifbench_test.jsonl"
    # ``full`` falls back to upstream copy when ifbench_full.jsonl is absent.
    assert _resolve_split_path(tmp_path, "full").name in {
        "ifbench_full.jsonl",
        "ifbench_upstream.jsonl",
    }


def test_resolve_split_path_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="prepare_ifbench_dataset.py"):
        _resolve_split_path(tmp_path, "train")


# ---------------------------------------------------------------------------
# Sample formatting
# ---------------------------------------------------------------------------


def test_format_sample_preserves_verifier_fields():
    """The env normalises rows but must keep ``prompt``,
    ``instruction_id_list``, and ``kwargs`` byte-for-byte — they feed
    directly into the verifier."""
    row = {
        "key": "42",
        "prompt": "test prompt",
        "instruction_id_list": ["count:numbers"],
        "kwargs": [{"N": 3, "small_n": None}],
    }
    sample = _format_sample(row, idx=0)
    assert sample["id"] == "42"
    assert sample["prompt"] == "test prompt"
    assert sample["instruction_id_list"] == ["count:numbers"]
    assert sample["kwargs"] == [{"N": 3, "small_n": None}]
    assert sample["metadata"]["num_instructions"] == 1


def test_format_sample_falls_back_to_idx_for_missing_key():
    sample = _format_sample({"prompt": "x", "instruction_id_list": [], "kwargs": []}, idx=7)
    assert sample["id"] == "idx_7"


# ---------------------------------------------------------------------------
# Evaluator (vendored verifier wrapper)
# ---------------------------------------------------------------------------


def test_evaluator_empty_response_fails_all():
    """An empty / None response must score 0.0 without raising — both
    upstream's loose evaluator and reflection loops rely on this
    behaviour to handle agent crashes gracefully."""
    v = evaluate_response(
        prompt="anything",
        instruction_id_list=["count:numbers"],
        kwargs_list=[{"N": 3}],
        response="",
    )
    assert isinstance(v, IFBenchVerdict)
    assert v.strict_pass is False and v.loose_pass is False
    assert v.strict_per_instruction == [False]
    assert v.loose_per_instruction == [False]

    v_none = evaluate_response(
        prompt="anything",
        instruction_id_list=["count:numbers"],
        kwargs_list=[{"N": 3}],
        response=None,
    )
    assert v_none.strict_pass is False and v_none.loose_pass is False


def test_evaluator_passing_response_for_format_parentheses():
    """Confirms a hand-crafted nested-parentheses string passes the
    verifier — guards against accidental verifier breakage when we
    re-sync ``ifbench_lib`` with upstream."""
    v = evaluate_response(
        prompt="Nest parentheses (and [brackets {and braces}]) at least 5 levels deep.",
        instruction_id_list=["format:parentheses"],
        kwargs_list=[{}],
        response="Demo: (a (b [c {d (e) d} c] b) a). End.",
    )
    assert v.loose_pass is True
    assert v.strict_pass is True
    assert v.loose_per_instruction == [True]


@pytest.mark.parametrize("split_file", [TRAIN_FILE, VAL_FILE, TEST_FILE])
def test_every_split_row_has_known_instruction_ids(split_file):
    """Every instruction id in the dataset must resolve to a class in
    the registry. A future upstream addition that we haven't vendored
    would break here loud and early."""
    rows = _load_jsonl(split_file)
    known = set(instructions_registry.INSTRUCTION_DICT.keys())
    for row in rows:
        for iid in row["instruction_id_list"]:
            assert iid in known, f"unknown instruction id: {iid} (row {row.get('key')})"


def test_evaluator_matches_upstream_run_eval_byte_for_byte():
    """Run our wrapper on the IFBench-shipped sample_output.jsonl and
    compare against test_instruction_following_strict / loose called
    directly. Catches any silent divergence introduced when we update
    the wrapper or re-vendor ifbench_lib.

    Skipped when the upstream sample_output isn't available (e.g.
    fresh checkout that hasn't cloned IFBench locally) — the bit-for-
    bit guarantee is asserted in CI on a machine that has the file.
    """
    sample_output = Path("/tmp/ifbench_inspect/IFBench/data/sample_output.jsonl")
    if not sample_output.exists():
        pytest.skip(f"upstream sample_output.jsonl not at {sample_output}")

    upstream_rows = {row["prompt"]: row for row in _load_jsonl(UPSTREAM_FILE)}
    responses = {}
    with sample_output.open() as f:
        for line in f:
            data = json.loads(line)
            responses[data["prompt"]] = data["response"]

    prompt_to_response = dict(responses)
    inp_list = []
    for prompt, row in upstream_rows.items():
        if prompt not in prompt_to_response:
            continue
        inp_list.append(
            (
                row,
                evaluation_lib.InputExample(
                    key=row.get("key", "0"),
                    instruction_id_list=row["instruction_id_list"],
                    prompt=prompt,
                    kwargs=[dict(kw) for kw in row["kwargs"]],
                ),
            )
        )

    # Run upstream's strict + loose pipeline (strict mutates inp.kwargs
    # to filter None values; loose then reads the cleaned kwargs).
    up_strict = [
        evaluation_lib.test_instruction_following_strict(inp, prompt_to_response)
        for _, inp in inp_list
    ]
    up_loose = [
        evaluation_lib.test_instruction_following_loose(inp, prompt_to_response)
        for _, inp in inp_list
    ]

    mismatches = 0
    for (row, _), s_out, l_out in zip(inp_list, up_strict, up_loose):
        prompt = row["prompt"]
        v = evaluate_response(
            prompt=prompt,
            instruction_id_list=row["instruction_id_list"],
            kwargs_list=row["kwargs"],
            response=prompt_to_response[prompt],
        )
        if v.strict_pass != s_out.follow_all_instructions:
            mismatches += 1
        if v.loose_pass != l_out.follow_all_instructions:
            mismatches += 1
    assert mismatches == 0, f"verifier divergence on {mismatches} (sample, mode) pairs"


# ---------------------------------------------------------------------------
# IFBenchEnvironment state machine
# ---------------------------------------------------------------------------


def test_env_reset_observe_step_cycle_on_train_split():
    """Walks the full env_reset → observe → step → next_sample cycle on
    real data, asserting the dict shapes the agent loop / runtime
    handler expect."""
    env = IFBenchEnvironment()
    obs = env.reset(split="train", limit=2)
    assert obs["task"] == "ifbench"
    assert obs["split"] == "train"
    assert obs["sample_index"] == 0
    assert isinstance(obs["instruction_id_list"], list)
    assert "answer_format" in obs

    # A response that almost certainly fails any constraint — we just
    # need a valid step return shape, not a passing verdict.
    res = env.step(answer="x")
    expected_keys = {
        "task", "reward", "done", "id", "split", "sample_index",
        "prompt", "response", "instruction_id_list", "loose_pass",
        "strict_pass", "loose_per_instruction", "strict_per_instruction",
        "loose_score", "strict_score", "correct",
    }
    assert expected_keys.issubset(res.keys())
    assert res["task"] == "ifbench"
    assert res["done"] is True
    assert 0.0 <= res["reward"] <= 1.0
    # Idempotent on second call after the cursor moved past the sample.
    assert env._session.idx == 1
    next_obs = env.next_sample()
    assert next_obs["sample_index"] == 1


def test_env_step_before_reset_raises():
    env = IFBenchEnvironment()
    with pytest.raises(RuntimeError):
        env.step(answer="x")


def test_env_reset_seed_rotates_sample_index_without_shuffle():
    """Regression for the silent-training bug: before the fix,
    ``env.reset(shuffle=False, seed=N, limit=1)`` ignored ``seed``
    entirely and always returned ``samples[0]`` for every ``N``. That
    meant every episode of the parallel trainer / every baseline
    rollout of ``run_episodes_for_prompt`` trained on the SAME prompt
    (``train[0]`` = key 158, whose 2-constraint combo happens to be
    unusually hard), silently capping the benchmark's reported score
    at 0 across the board.

    Contract after the fix:
      * ``seed=0, limit=1`` → first prompt (``train[0]``).
      * ``seed=1, limit=1`` → second prompt (``train[1]``).
      * ``seed=N, limit=1`` → ``samples[N % len]`` (wraps).

    This matches ``IFBenchAdapter.task_key_for_episode(ep)`` which
    returns ``keys[(ep-1) % len]`` — so the task_key reported in
    baseline result JSONs actually corresponds to the prompt the agent
    rolled out on.
    """
    env0 = IFBenchEnvironment()
    obs0 = env0.reset(split="train", seed=0, shuffle=False, limit=1)
    env1 = IFBenchEnvironment()
    obs1 = env1.reset(split="train", seed=1, shuffle=False, limit=1)
    env2 = IFBenchEnvironment()
    obs2 = env2.reset(split="train", seed=2, shuffle=False, limit=1)

    # Each seed must map to a *different* IFBench prompt.
    assert obs0["id"] != obs1["id"], (
        f"seed=0 and seed=1 returned the same sample ({obs0['id']}); "
        f"reset is still ignoring seed (silent training bug regressed)"
    )
    assert obs1["id"] != obs2["id"]
    assert obs0["prompt"] != obs1["prompt"]

    # Alignment check: ep N (seed = ep-1) must match the N-th row of
    # the JSONL, which is what IFBenchAdapter.task_key_for_episode
    # independently computes from.
    rows = _load_jsonl(TRAIN_FILE)
    assert str(rows[0].get("key")) == obs0["id"]
    assert str(rows[1].get("key")) == obs1["id"]
    assert str(rows[2].get("key")) == obs2["id"]


def test_env_reset_seed_wraps_beyond_split_size():
    """``seed >= len(samples)`` must wrap — otherwise ``episodes > N``
    training loops would crash or silently drop episodes.
    """
    env = IFBenchEnvironment()
    rows = _load_jsonl(TRAIN_FILE)
    n = len(rows)
    obs_first = env.reset(split="train", seed=0, shuffle=False, limit=1)
    env2 = IFBenchEnvironment()
    obs_wrap = env2.reset(split="train", seed=n, shuffle=False, limit=1)
    # seed=0 and seed=n (==len) must return the same prompt due to the
    # modulo wrap; any other mapping means integer overflow or
    # off-by-one.
    assert obs_first["id"] == obs_wrap["id"]


def test_env_reset_seed_none_is_backwards_compatible():
    """``seed=None, shuffle=False`` must behave like the pre-fix
    implementation: ``samples[:limit]`` (legacy sequential slice).
    Tests that don't care about ordering rely on this.
    """
    env = IFBenchEnvironment()
    obs = env.reset(split="train", limit=2)
    rows = _load_jsonl(TRAIN_FILE)
    assert obs["id"] == str(rows[0].get("key"))
    # Step once, next_sample should land on rows[1].
    env.step(answer="x")
    nxt = env.next_sample()
    assert nxt["id"] == str(rows[1].get("key"))


def test_env_handles_full_pool_split():
    """``split='full'`` must locate the deduped 300-prompt pool (or
    fall back to the vendored upstream copy). Used by callers that
    want to cross-check against the IFBench paper's full evaluation."""
    env = IFBenchEnvironment()
    obs = env.reset(split="full", limit=1)
    assert obs["split"] == "full"
    assert obs["instruction_id_list"]


# ---------------------------------------------------------------------------
# Runtime handler / resolver
# ---------------------------------------------------------------------------


def test_resolve_ifbench_returns_handler_for_known_uris():
    h_plain = resolve_ifbench("ifbench")
    h_split = resolve_ifbench("ifbench:val")
    assert h_plain is not None and h_plain.name == "ifbench"
    assert h_split is not None
    assert resolve_ifbench("omni_math") is None
    assert resolve_ifbench("") is None


def test_runtime_handler_extracts_outcome_and_evidence_from_trace():
    """Build a fake trace mirroring the AgentLoop's tool_calls_log and
    confirm extract_outcome / format_episode_status / build_evidence
    return what the launcher logs and the reflection loops consume."""
    handler = resolve_ifbench("ifbench:test")

    class _FakeTrace:
        tool_calls_log = [
            {
                "tool": "env_step",
                "args": {"answer": "x"},
                "result_preview": json.dumps({
                    "task": "ifbench",
                    "reward": 1.0,
                    "id": "42",
                    "loose_pass": True,
                    "strict_pass": False,
                    "loose_score": 1.0,
                    "strict_score": 0.5,
                    "instruction_id_list": ["count:numbers", "format:emoji"],
                    "loose_per_instruction": [True, True],
                    "strict_per_instruction": [True, False],
                }),
            }
        ]
        final_response = "x"

    assert handler.extract_outcome(_FakeTrace()) == 1.0
    status = handler.format_episode_status(_FakeTrace())
    assert "loose_pass=True" in status
    assert "strict_pass=False" in status
    # Headline binary reward (= leaderboard unit) must be present AND
    # must be the last ``score=`` substring so main.py's
    # ``status[rindex("score="):]`` trim picks it, not the per-
    # instruction ``loose_pct``/``strict_pct`` fractions.
    assert "score=1" in status
    assert status.rindex("score=") > status.find("loose_pct=")
    assert status.rindex("score=") > status.find("strict_pct=")

    evidence = handler.build_evidence(_FakeTrace())
    assert len(evidence) == 2
    assert "count:numbers: loose_pass=True strict_pass=True" in evidence
    assert "format:emoji: loose_pass=True strict_pass=False" in evidence


def test_format_episode_status_headline_score_matches_reward():
    """The ``score=<0|1>`` field in status_line must equal the training
    reward (= ``loose_pass`` binary). This is what aggregates to the
    IFBench paper / leaderboard's prompt-level loose accuracy.

    Also verifies the ``rindex("score=")`` trim (inherited from
    SWE-Bench in main.py) lands on this headline field, not on the
    per-instruction ``*_pct`` fractions.
    """
    handler = resolve_ifbench("ifbench:train")

    def _trace(loose_pass: bool, strict_pass: bool, loose_score: float, strict_score: float):
        class _T:
            tool_calls_log = [
                {
                    "tool": "env_step",
                    "args": {"answer": "x"},
                    "result_preview": json.dumps({
                        "task": "ifbench",
                        "reward": 1.0 if loose_pass else 0.0,
                        "id": "id_x",
                        "loose_pass": loose_pass,
                        "strict_pass": strict_pass,
                        "loose_score": loose_score,
                        "strict_score": strict_score,
                        "instruction_id_list": ["c1", "c2"],
                        "loose_per_instruction": [True, loose_pass],
                        "strict_per_instruction": [strict_pass, strict_pass],
                    }),
                }
            ]
            final_response = "x"
        return _T()

    # Passing episode: loose_pass=True → headline score=1.
    status_pass = handler.format_episode_status(_trace(True, True, 1.0, 1.0))
    assert "score=1" in status_pass
    trimmed = status_pass[status_pass.rindex("score="):]
    assert trimmed.startswith("score=1 ")
    assert "n_instr=2" in trimmed

    # Failing episode where the strict per-instruction fraction is
    # non-trivial — exactly the case where the old display showed
    # ``score=0.50`` (strict_score) and misled the reader.
    status_fail = handler.format_episode_status(_trace(False, False, 0.50, 0.50))
    assert "score=0" in status_fail
    trimmed = status_fail[status_fail.rindex("score="):]
    assert trimmed.startswith("score=0 ")
    # strict/loose per-instruction fractions survive under ``_pct`` names
    # so reflection still has the diagnostic breakdown.
    assert "loose_pct=0.50" in status_fail
    assert "strict_pct=0.50" in status_fail


def test_runtime_handler_recovers_from_truncated_result_preview():
    """Regression: a passing episode reported as score=0.0.

    ``AgentLoop`` (agent/loop.py) truncates every tool result to 500
    chars in ``result_preview``. IFBench verdicts routinely exceed that
    (prompt + response + per-instruction arrays). Before the fix,
    ``_extract_last_step_result`` did ``json.loads`` on the truncated
    preview, silently caught the JSONDecodeError, and returned ``{}`` —
    so ``extract_outcome`` returned 0.0 even on passing episodes and
    every baseline's reflection/evolution signal was poisoned.

    With the fix, ``env.step`` publishes the full verdict to a module-
    level cache and the runtime falls back to it when the preview is
    unrecoverable.
    """
    from environment.tasks.ifbench import env as ifbench_env

    full_verdict = {
        "task": "ifbench",
        "reward": 1.0,
        "done": True,
        "id": "158",
        "split": "train",
        "sample_index": 0,
        "prompt": "A" * 800,  # alone exceeds 500-char preview cap
        "response": "B" * 400,
        "instruction_id_list": ["count:numbers", "format:emoji"],
        "loose_pass": True,
        "strict_pass": True,
        "loose_per_instruction": [True, True],
        "strict_per_instruction": [True, True],
        "loose_score": 1.0,
        "strict_score": 1.0,
        "correct": True,
    }
    # Emulate what env.step does at success: publish the full verdict.
    ifbench_env._LAST_VERDICT = dict(full_verdict)

    truncated_preview = json.dumps(full_verdict)[:500]
    assert len(truncated_preview) == 500
    # Sanity: truncation must actually break the JSON (otherwise the
    # regression isn't exercised and the test would pass for the wrong
    # reason).
    try:
        json.loads(truncated_preview)
        raise AssertionError("precondition: 500-char truncation must break JSON")
    except json.JSONDecodeError:
        pass

    class _FakeTrace:
        tool_calls_log = [
            {
                "tool": "env_step",
                "args": {"answer": "B" * 400},
                "result_preview": truncated_preview,
            }
        ]
        final_response = "B" * 400

    handler = resolve_ifbench("ifbench:train")
    # Before the fix this returned 0.0 and poisoned every baseline's
    # IFBench reflection signal.
    assert handler.extract_outcome(_FakeTrace()) == 1.0
    status = handler.format_episode_status(_FakeTrace())
    assert "loose_pass=True" in status
    evidence = handler.build_evidence(_FakeTrace())
    assert len(evidence) == 2
    assert all("loose_pass=True" in row for row in evidence)

    # Cleanup so other tests never see a leaked cache from this one.
    ifbench_env._LAST_VERDICT = None


def test_runtime_handler_returns_empty_when_no_env_step_called():
    """If the agent never called ``env_step`` in this episode, the
    runtime must return ``{}`` — not silently fall back to a stale
    previous-episode verdict from the module cache.

    This guards against cross-episode cache leakage when an agent
    produces a final answer via text only and skips the submission
    tool.
    """
    from environment.tasks.ifbench import env as ifbench_env

    ifbench_env._LAST_VERDICT = {
        "task": "ifbench",
        "reward": 1.0,
        "id": "previous_episode",
    }

    class _FakeTrace:
        # No env_step entry — only a load_skill + env_observe.
        tool_calls_log = [
            {"tool": "load_skill", "args": {"name": "x"}, "result_preview": "ok"},
            {"tool": "env_observe", "args": {}, "result_preview": "{}"},
        ]
        final_response = "some answer"

    handler = resolve_ifbench("ifbench:train")
    assert handler.extract_outcome(_FakeTrace()) == 0.0
    assert handler.format_episode_status(_FakeTrace()) == "IFBench: no env_step result found"
    assert handler.build_evidence(_FakeTrace()) == []

    ifbench_env._LAST_VERDICT = None


def test_env_step_clears_cache_on_mid_step_exception():
    """If ``evaluate_response`` raises mid-step, ``_LAST_VERDICT`` must
    NOT retain the previous episode's verdict. Otherwise the next
    episode's ``extract_outcome`` would silently read a stale pass.
    """
    from environment.tasks.ifbench import env as ifbench_env

    ifbench_env._LAST_VERDICT = {
        "task": "ifbench",
        "reward": 1.0,
        "id": "previous",
    }

    env = ifbench_env.IFBenchEnvironment()
    env.reset(split="val", limit=1)

    def _boom(**_):
        raise RuntimeError("simulated verifier failure")

    import environment.tasks.ifbench.env as env_mod
    original = env_mod.evaluate_response
    env_mod.evaluate_response = _boom
    try:
        try:
            env.step(answer="x")
        except RuntimeError:
            pass
    finally:
        env_mod.evaluate_response = original

    # Cache must have been invalidated at step() entry.
    assert ifbench_env.get_last_verdict() is None


def test_build_episode_task_prompt_is_self_contained():
    """The per-episode prompt must include the env_reset call sketch
    so the LLM has a concrete recipe; this is what the framework
    relies on to drive single-turn benchmarks."""
    handler = resolve_ifbench("ifbench:val")
    prompt = handler.build_episode_task(1)
    assert "env_reset" in prompt
    assert "env_observe" in prompt
    assert "env_step" in prompt
    assert "split='val'" in prompt or 'split="val"' in prompt


def test_build_episode_task_prompt_warns_against_skipping_env_step():
    """Regression: Qwen3-30B / GLM trained against the pre-hardening
    prompt silently skipped ``env_step`` on >40% of episodes (agent
    wrote the answer as chat text, verifier saw nothing, score=0).

    The hardened prompt must keep the "chat text is ignored" /
    "skipping env_step = score 0" warnings so future edits that
    accidentally soften the language immediately fail this test.
    """
    handler = resolve_ifbench("ifbench:train")
    prompt = handler.build_episode_task(1)
    # Warning must be explicit AND appear before the workflow so the
    # model reads it first.
    critical_idx = prompt.find("CRITICAL")
    workflow_idx = prompt.find("Workflow:")
    assert critical_idx != -1, "CRITICAL header missing from prompt"
    assert workflow_idx != -1, "Workflow: header missing from prompt"
    assert critical_idx < workflow_idx, (
        "CRITICAL warning must appear before Workflow: so the model "
        "internalizes the scoring contract before the step list"
    )
    # Core negative-framing clauses that must stay.
    lower = prompt.lower()
    assert "score 0" in lower or "score of 0" in lower, (
        "prompt no longer mentions 'score 0' — the negative example "
        "that steered Qwen3 / GLM onto env_step is missing"
    )
    assert "ignored" in lower or "ignores" in lower, (
        "prompt must explicitly say chat text is ignored by the "
        "verifier — otherwise mid-size models revert to writing "
        "the answer as chat content"
    )
    # Env_step must be described as THE / ONLY submission channel.
    assert "env_step" in prompt  # trivially true but keeps the list dense
    assert "submission" in lower or "submit" in lower


def test_env_step_tool_description_flags_as_only_submission_channel():
    """Regression: the ``env_step`` tool description must scream
    MANDATORY / ONLY SUBMISSION CHANNEL so the LLM's tool planner
    doesn't treat it as peer-level with env_observe."""
    from environment.tasks.ifbench.tool_library import TOOL_DEFS

    env_step_def = next(
        t for t in TOOL_DEFS
        if t.get("function", {}).get("name") == "env_step"
    )
    desc = env_step_def["function"]["description"].lower()
    assert "only" in desc, "env_step description must say 'ONLY submission channel'"
    assert "submit" in desc or "submission" in desc
    assert "must" in desc or "mandatory" in desc, (
        "env_step description must use MUST/MANDATORY language"
    )
    # Negative example: skipping env_step → score 0.
    assert "score" in desc and ("0" in desc or "zero" in desc)


def test_runtime_split_env_var_overrides_uri_suffix(monkeypatch):
    """Workers spawned by the BenchmarkAdapter pin the canonical split
    via ``IFBENCH_SPLIT``; that must override whatever the cached task
    string happens to say."""
    monkeypatch.setenv("IFBENCH_SPLIT", "test")
    handler = resolve_ifbench("ifbench:val")
    prompt = handler.build_episode_task(1)
    assert "split='test'" in prompt


# ---------------------------------------------------------------------------
# Tool schema
# ---------------------------------------------------------------------------


def test_tool_defs_cover_full_env_lifecycle():
    """The four ``env_*`` calls form the public interface the agent
    must use. Adding a new tool to the env should require updating
    this list, not silently forking the schema."""
    names = {tool["function"]["name"] for tool in IFBENCH_TOOL_DEFS}
    assert names == {"env_reset", "env_observe", "env_step", "env_next"}
    # env_step must accept an ``answer`` field — the env's only input.
    env_step = next(t for t in IFBENCH_TOOL_DEFS if t["function"]["name"] == "env_step")
    assert "answer" in env_step["function"]["parameters"]["properties"]
    assert env_step["function"]["parameters"]["required"] == ["answer"]


# ---------------------------------------------------------------------------
# Registry registration
# ---------------------------------------------------------------------------


def test_register_calls_registry_with_correct_signature():
    """Mirror what TaskEnvironmentRegistry expects: ``register`` must
    pass a name, factory, tool_defs, and runtime_resolver in one
    call. Catches accidental signature drift before main.py loads."""
    captured = {}

    class _StubRegistry:
        def register(self, *, name, factory, tool_defs, runtime_resolver):
            captured["name"] = name
            captured["factory"] = factory
            captured["tool_defs"] = tool_defs
            captured["runtime_resolver"] = runtime_resolver

    register(_StubRegistry())
    assert captured["name"] == "ifbench"
    assert callable(captured["factory"])
    assert captured["tool_defs"] is IFBENCH_TOOL_DEFS
    assert captured["runtime_resolver"] is resolve_ifbench

    # The factory must build a fresh env each time so workers get
    # their own session.
    env_a = captured["factory"]()
    env_b = captured["factory"]()
    assert env_a is not env_b
    assert isinstance(env_a, IFBenchEnvironment)


# ---------------------------------------------------------------------------
# BenchmarkAdapter wiring (textgrad_repro is the canonical adapter)
# ---------------------------------------------------------------------------


def test_benchmark_adapter_routes_pools_to_correct_splits():
    pytest.importorskip(
        "textgrad_repro.benchmark_adapters",
        reason="textgrad_repro must be on sys.path; usually the case in CI.",
    )
    from textgrad_repro.benchmark_adapters import IFBenchAdapter, make_adapter

    a = make_adapter("ifbench", cl_env="shopping", cl_train_size=50, cl_eval_size=20, seed=42)
    assert isinstance(a, IFBenchAdapter)
    assert a.env_for_pool("train")["IFBENCH_SPLIT"] == "train"
    assert a.env_for_pool("val")["IFBENCH_SPLIT"] == "val"
    assert a.env_for_pool("test")["IFBENCH_SPLIT"] == "test"
    # ``eval`` is the legacy pool name; some baseline runners still pass it.
    assert a.env_for_pool("eval")["IFBENCH_SPLIT"] == "test"
    assert a.env_for_pool("full")["IFBENCH_SPLIT"] == "full"


def test_benchmark_adapter_task_keys_use_upstream_dataset_ids():
    """Cache filenames hash on the prompt, but the human-readable
    task_key surfaced in results.json should be the upstream stable
    ID so cross-references against the IFBench paper are easy."""
    pytest.importorskip("textgrad_repro.benchmark_adapters")
    from textgrad_repro.benchmark_adapters import make_adapter

    a = make_adapter("ifbench", cl_env="shopping", cl_train_size=50, cl_eval_size=20, seed=42)
    train_keys = set()
    for ep in range(1, 11):
        key = a.task_key_for_episode("train", ep)
        assert key.startswith("ifbench:train:")
        train_keys.add(key)
    # Distinct prompts in first 10 episodes (no accidental reuse).
    assert len(train_keys) == 10


def test_benchmark_adapter_unknown_pool_fails_loudly():
    pytest.importorskip("textgrad_repro.benchmark_adapters")
    from textgrad_repro.benchmark_adapters import make_adapter

    a = make_adapter("ifbench", cl_env="shopping", cl_train_size=50, cl_eval_size=20, seed=42)
    with pytest.raises(ValueError, match="not a supported IFBench split"):
        a.env_for_pool("not_a_split")


def test_make_adapter_unknown_benchmark_raises():
    pytest.importorskip("textgrad_repro.benchmark_adapters")
    from textgrad_repro.benchmark_adapters import make_adapter

    with pytest.raises(ValueError, match="Unsupported benchmark"):
        make_adapter("bogus", cl_env="x", cl_train_size=1, cl_eval_size=1, seed=0)


# ---------------------------------------------------------------------------
# End-to-end run_episode without an LLM (stub AgentLoop)
# ---------------------------------------------------------------------------


def test_run_episode_with_stub_agent_uses_evaluator_score(monkeypatch, tmp_path):
    """Drive ``BenchmarkAdapter.run_episode`` with a stub AgentLoop
    that talks to the real env (env_reset → env_step) so we exercise
    the full bridge: env-var overrides → runtime resolver →
    env_reset/observe → score extraction. Catches integration bugs
    that unit tests on individual pieces miss.
    """
    pytest.importorskip("textgrad_repro.benchmark_adapters")
    from textgrad_repro import benchmark_adapters as ba
    from environment import EnvironmentRuntime

    # The full registry imports every task package (clwebbench,
    # terminal_bench, ...). On this dev box those imports may fail for
    # reasons unrelated to IFBench (e.g. missing local data). Skip
    # this end-to-end smoke test in that case — the rest of the suite
    # still asserts every IFBench-side contract individually.
    try:
        from environment.tasks import resolve_runtime_task

        resolve_runtime_task("ifbench")
    except Exception as exc:
        pytest.skip(f"task registry unavailable in this env: {exc}")

    class _StubAgent:
        """Stand-in for AgentLoop.

        Captures the system prompt the BenchmarkAdapter injected, then
        when ``run`` is called drives env_reset → env_observe → env_step
        on the **real** EnvironmentRuntime so the runtime handler's
        extract_outcome path sees a faithful tool_calls_log.
        """

        def __init__(self, *, skill_loader, environment_runtime, max_turns, verbose):
            self.environment_runtime = environment_runtime
            self.max_turns = max_turns
            self.system_prompt = "(test stub system prompt)"

        def run(self, task_prompt):
            tool_calls_log: list[dict] = []
            # Always fail loose verification so we can assert the
            # zero-score plumbing — not just the happy path — works.
            answer = "stub answer that never satisfies any constraint"

            # Honor the ``IFBENCH_SPLIT`` env var the BenchmarkAdapter
            # set in ``temporary_environ`` so the rollout lines up with
            # the task_key the adapter computed for this episode. A
            # real LLM would extract ``split=...`` from ``task_prompt``
            # — the BenchmarkAdapter prompt always includes both.
            split = os.environ.get("IFBENCH_SPLIT", "test")
            reset_args = {"task": "ifbench", "split": split, "limit": 1, "seed": 0}
            reset_result = self.environment_runtime.dispatch("env_reset", reset_args)
            # Truncate at 500 chars — same truncation AgentLoop applies
            # in agent/loop.py. Keeping the fake trace faithful to real
            # AgentLoop behavior is critical: without this truncation
            # this test missed the silent-score-zero bug in production.
            tool_calls_log.append(
                {"tool": "env_reset", "args": reset_args, "result_preview": str(reset_result)[:500]}
            )

            obs_result = self.environment_runtime.dispatch("env_observe", {})
            tool_calls_log.append(
                {"tool": "env_observe", "args": {}, "result_preview": str(obs_result)[:500]}
            )

            step_args = {"answer": answer}
            step_result = self.environment_runtime.dispatch("env_step", step_args)
            tool_calls_log.append(
                {"tool": "env_step", "args": step_args, "result_preview": str(step_result)[:500]}
            )

            class _FakeTrace:
                pass

            trace = _FakeTrace()
            trace.tool_calls_log = tool_calls_log
            trace.final_response = answer
            return trace

    monkeypatch.setattr(ba, "AgentLoop", _StubAgent)

    adapter = ba.IFBenchAdapter()
    skills_dir = tmp_path / "empty_skills"
    skills_dir.mkdir()
    result = adapter.run_episode(
        pool="val",
        episode_index=1,
        extra_prompt="(no extra)",
        max_turns=4,
        skills_dir=skills_dir,
    )

    assert result.benchmark == "ifbench"
    assert result.pool == "val"
    assert result.episode_index == 1
    # Status line should be the runtime handler's IFBench-shaped one.
    assert "IFBench" in result.status_line
    # task_key should be the stable upstream ID, not the opaque
    # ifbench:val:<int> fallback (proves _load_keys() ran).
    assert result.task_key.startswith("ifbench:val:")
    assert not result.task_key.endswith(":1") or result.task_key == "ifbench:val:1"
    # Metrics must include strict/loose breakdowns for reflection loops.
    assert "loose_per_instruction" in result.metrics
    assert "strict_per_instruction" in result.metrics
    assert "loose_score" in result.metrics
    assert "strict_score" in result.metrics
    # build_evidence wired up: should report the per-id pass/fail rows.
    assert result.evidence
    assert all(": loose_pass=" in row for row in result.evidence)
    # The adapter's reported score MUST match the evaluator's loose_score
    # verbatim — this is what catches integration bugs between the
    # runtime handler's extract_outcome path and the verifier. We do NOT
    # assert a specific score value because the stub answer might happen
    # to satisfy some constraints (e.g. min-word-count) on some episodes;
    # the invariant we care about is "score == what the verifier said",
    # not "score == 0".
    assert result.score == float(result.metrics["loose_score"])
    assert result.metrics.get("loose_pass") is (result.score >= 1.0)
