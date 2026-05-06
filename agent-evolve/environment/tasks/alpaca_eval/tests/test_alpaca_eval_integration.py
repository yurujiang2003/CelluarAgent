"""Offline integration tests for the AlpacaEval task package.

These tests do NOT call any LLM; they exercise the env state machine,
the runtime resolver, the BenchmarkAdapter wiring, and the judge
parser/templating end-to-end. The judge LLM call is monkeypatched so
the suite runs offline. Run with:

    pytest -q agent-evolve/environment/tasks/alpaca_eval/tests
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

from environment.tasks.alpaca_eval import (  # noqa: E402
    AlpacaEvalEnvironment,
    register,
    resolve_alpaca_eval,
    TOOL_DEFS_V1,
    TOOL_DEFS_V2,
)
from environment.tasks.alpaca_eval.env import (  # noqa: E402
    _filename_candidates,
    _format_sample,
    _resolve_split_path,
    get_last_verdict,
)
from environment.tasks.alpaca_eval import judge as ae_judge  # noqa: E402
from environment.tasks.alpaca_eval.judge import (  # noqa: E402
    JudgeVerdict,
    _parse_judge_text,
    _resolve_judge_config,
    _split_im_messages,
)
from environment.tasks.alpaca_eval.runtime import _peel_variant_split  # noqa: E402


DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset"
V1_TEST_FILE = DATASET_DIR / "alpaca_eval_test.jsonl"
V2_TEST_FILE = DATASET_DIR / "alpaca_eval_2_test.jsonl"
V1_FULL_FILE = DATASET_DIR / "alpaca_eval_full.jsonl"
V2_FULL_FILE = DATASET_DIR / "alpaca_eval_2_full.jsonl"


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# Dataset / split sanity
# ---------------------------------------------------------------------------


def test_test_split_size_matches_spec():
    """Both variants must ship a 100-row test pool (seed=12345 spec)."""
    if not V1_TEST_FILE.exists():
        pytest.skip("Run prepare_alpaca_eval_dataset.py first.")
    v1_rows = _load_jsonl(V1_TEST_FILE)
    v2_rows = _load_jsonl(V2_TEST_FILE)
    assert len(v1_rows) == 100, f"v1 test = {len(v1_rows)}"
    assert len(v2_rows) == 100, f"v2 test = {len(v2_rows)}"


def test_variants_share_paired_ids():
    """The two variants must use the SAME 100 instructions, with the
    SAME ``id`` per instruction. This is the contract the
    cross-variant comparison depends on (otherwise AE 1.0 vs AE 2.0
    numbers would not be apples-to-apples).
    """
    if not (V1_TEST_FILE.exists() and V2_TEST_FILE.exists()):
        pytest.skip("Splits not prepared.")
    v1 = _load_jsonl(V1_TEST_FILE)
    v2 = _load_jsonl(V2_TEST_FILE)
    assert len(v1) == len(v2)
    for a, b in zip(v1, v2):
        assert a["id"] == b["id"], f"id mismatch: {a['id']} vs {b['id']}"
        assert a["instruction"] == b["instruction"]
        assert a["reference_generator"] == "text_davinci_003"
        assert b["reference_generator"] == "gpt4_1106_preview"


def test_filename_candidates_priority_order():
    cands = _filename_candidates("alpaca_eval", "test")
    assert cands == ["alpaca_eval_test.jsonl", "test.jsonl"]
    cands_full = _filename_candidates("alpaca_eval_2", "full")
    assert "alpaca_eval_2_full.jsonl" in cands_full
    assert "alpaca_eval_2_upstream.jsonl" in cands_full


def test_resolve_split_path_finds_canonical(tmp_path):
    p = tmp_path / "alpaca_eval_test.jsonl"
    p.write_text("{}\n")
    assert _resolve_split_path(tmp_path, "alpaca_eval", "test") == p


def test_resolve_split_path_raises_when_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        _resolve_split_path(tmp_path, "alpaca_eval", "test")


def test_format_sample_normalizes_schema():
    raw = {
        "id": "alpaca_eval_0001",
        "instruction": "Write a haiku.",
        "reference_output": "Old pond, frog jumps in, splash.",
        "reference_generator": "text_davinci_003",
        "source_dataset": "vicuna",
    }
    out = _format_sample(raw, idx=0)
    assert out["id"] == "alpaca_eval_0001"
    assert out["instruction"] == "Write a haiku."
    assert out["reference_output"].startswith("Old pond")
    assert out["source_dataset"] == "vicuna"


def test_format_sample_falls_back_to_idx():
    out = _format_sample({"instruction": "x", "output": "y", "generator": "z"}, idx=42)
    assert out["id"] == "idx_42"
    assert out["reference_output"] == "y"
    assert out["reference_generator"] == "z"


# ---------------------------------------------------------------------------
# Judge prompt rendering
# ---------------------------------------------------------------------------


def test_split_im_messages_yields_two_roles():
    template = (
        "<|im_start|>system\nfoo\n<|im_end|>"
        "<|im_start|>user\nbar\n<|im_end|>"
    )
    msgs = _split_im_messages(template)
    assert msgs == [
        {"role": "system", "content": "foo"},
        {"role": "user", "content": "bar"},
    ]


def test_judge_prompt_contains_both_outputs():
    msgs = ae_judge._render_prompt(
        instruction="What is 2+2?",
        output_m="Four.",
        output_big_m="Five.",
    )
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    user_text = msgs[1]["content"]
    assert "Four." in user_text
    assert "Five." in user_text
    assert "What is 2+2?" in user_text


# ---------------------------------------------------------------------------
# Judge parser robustness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("m", "m"),
        ("M", "M"),
        ("  m  ", "m"),
        ("`M`", "M"),
        ('"m"', "m"),
        ("Best Model: M", "M"),
        ("Identifier = m", "m"),
        ("The best model is m", "m"),
        ("", None),
        ("   ", None),
        ("ms", None),  # ambiguous, must not coerce
        ("blah blah blah", None),
    ],
)
def test_parse_judge_text(raw, expected):
    assert _parse_judge_text(raw) == expected


def test_resolve_judge_config_falls_back_to_openai_envs(monkeypatch):
    monkeypatch.delenv("ALPACAEVAL_JUDGE_API_KEY", raising=False)
    monkeypatch.delenv("ALPACAEVAL_JUDGE_BASE_URL", raising=False)
    monkeypatch.delenv("ALPACAEVAL_JUDGE_MODEL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    model, key, base = _resolve_judge_config()
    # OpenRouter base URL → use OpenRouter slug
    assert model == "openai/gpt-4o-mini"
    assert key == "sk-test"
    assert base == "https://openrouter.ai/api/v1"


def test_resolve_judge_config_explicit_model_wins(monkeypatch):
    monkeypatch.setenv("ALPACAEVAL_JUDGE_MODEL", "qwen/qwen3-235b-a22b")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    model, _, _ = _resolve_judge_config()
    assert model == "qwen/qwen3-235b-a22b"


def test_resolve_judge_config_no_base_url_uses_dated_openai(monkeypatch):
    monkeypatch.delenv("ALPACAEVAL_JUDGE_API_KEY", raising=False)
    monkeypatch.delenv("ALPACAEVAL_JUDGE_BASE_URL", raising=False)
    monkeypatch.delenv("ALPACAEVAL_JUDGE_MODEL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    model, _, base = _resolve_judge_config()
    assert model == "gpt-4o-mini-2024-07-18"
    assert base is None


# ---------------------------------------------------------------------------
# Judge side randomization
# ---------------------------------------------------------------------------


def test_judge_pair_randomizes_side_by_seed(monkeypatch):
    """Same ``side_seed`` → same side; different seeds may produce
    different sides (statistically over many seeds, both M and m
    should appear).
    """
    captured: list[tuple[str, str]] = []

    def stub_call(messages, **kwargs):
        # Read which output appeared first ('m' slot).
        user = next(m["content"] for m in messages if m["role"] == "user")
        # Determine which side held the agent_output (which we tagged
        # with a unique sentinel).
        if "AGENT_SENTINEL" in user.split('"model_identifier": "m"', 1)[-1].split(
            '"model_identifier": "M"'
        )[0]:
            captured.append(("m", "agent_in_m"))
        else:
            captured.append(("M", "agent_in_M"))
        return ("m", None)

    monkeypatch.setattr(ae_judge, "_call_judge", stub_call)
    monkeypatch.setattr(ae_judge, "_resolve_judge_config", lambda: ("stub", "sk", None))

    for seed in range(40):
        ae_judge.judge_pair(
            instruction="prompt",
            agent_output="AGENT_SENTINEL_response",
            reference_output="REFERENCE_response",
            side_seed=seed,
        )
    sides = {c[0] for c in captured}
    assert sides == {"m", "M"}, f"both sides must appear over many seeds, got {sides}"

    # Same seed must always hit the same side.
    captured.clear()
    for _ in range(3):
        ae_judge.judge_pair(
            instruction="p",
            agent_output="AGENT_SENTINEL_a",
            reference_output="REFERENCE_b",
            side_seed=12345,
        )
    assert len({c[0] for c in captured}) == 1, "deterministic on seed"


def test_judge_pair_decodes_m_into_agent_or_reference(monkeypatch):
    """When the judge says ``m``, the verdict should reflect whether
    the agent occupied the ``m`` slot for that side seed.
    """
    monkeypatch.setattr(ae_judge, "_resolve_judge_config", lambda: ("stub", "sk", None))

    # Judge always says "m"
    monkeypatch.setattr(ae_judge, "_call_judge", lambda messages, **kw: ("m", None))
    saw_agent_win = False
    saw_reference_win = False
    for seed in range(40):
        v = ae_judge.judge_pair(
            instruction="p",
            agent_output="agent answer",
            reference_output="ref answer",
            side_seed=seed,
        )
        if v.side_for_agent == "m":
            assert v.win == 1.0 and v.preferred == "agent"
            saw_agent_win = True
        else:
            assert v.win == 0.0 and v.preferred == "reference"
            saw_reference_win = True
    assert saw_agent_win and saw_reference_win


def test_judge_pair_unparseable_returns_tie(monkeypatch):
    monkeypatch.setattr(ae_judge, "_resolve_judge_config", lambda: ("stub", "sk", None))
    monkeypatch.setattr(ae_judge, "_call_judge", lambda messages, **kw: ("blah", None))
    v = ae_judge.judge_pair(
        instruction="p",
        agent_output="a",
        reference_output="b",
        side_seed=0,
    )
    assert v.win == 0.5
    assert v.judge_error is not None


# ---------------------------------------------------------------------------
# Env state machine (with stubbed judge)
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clear_last_verdict_cache():
    """Each test gets a clean ``_LAST_VERDICT_BY_TASK`` cache so cross-
    test leakage cannot confuse the runtime fallback path.
    """
    from environment.tasks.alpaca_eval.env import _LAST_VERDICT_BY_TASK
    _LAST_VERDICT_BY_TASK.clear()
    yield
    _LAST_VERDICT_BY_TASK.clear()


def _stub_winner_judge(monkeypatch):
    """Pin the judge to "agent always wins" so env tests are deterministic."""
    import environment.tasks.alpaca_eval.env as env_mod

    def stub(*, instruction, agent_output, reference_output, side_seed, judge_model=None):
        return JudgeVerdict(
            preferred="agent",
            win=1.0,
            side_for_agent="m",
            judge_model="stub",
            judge_raw="m",
            judge_error=None,
            elapsed_s=0.0,
        )

    monkeypatch.setattr(env_mod, "judge_pair", stub)


def test_env_v1_reset_observe_step(monkeypatch):
    if not V1_TEST_FILE.exists():
        pytest.skip("Splits not prepared.")
    _stub_winner_judge(monkeypatch)
    env = AlpacaEvalEnvironment(variant="alpaca_eval")
    obs = env.reset(split="test", seed=0, limit=1)
    assert obs["task"] == "alpaca_eval"
    assert obs["reference_generator"] == "text_davinci_003"
    out = env.step(answer="agent reply")
    assert out["reward"] == 1.0
    assert out["task"] == "alpaca_eval"


def test_env_v2_uses_gpt4_reference(monkeypatch):
    if not V2_TEST_FILE.exists():
        pytest.skip("Splits not prepared.")
    _stub_winner_judge(monkeypatch)
    env = AlpacaEvalEnvironment(variant="alpaca_eval_2")
    obs = env.reset(split="test", seed=0, limit=1)
    assert obs["task"] == "alpaca_eval_2"
    assert obs["reference_generator"] == "gpt4_1106_preview"


def test_env_empty_answer_shortcuts_to_loss(monkeypatch):
    """An empty agent answer should NOT trigger a judge call — that
    would waste an LLM call on a trivially losing case.
    """
    if not V1_TEST_FILE.exists():
        pytest.skip("Splits not prepared.")
    import environment.tasks.alpaca_eval.env as env_mod

    judge_calls = []

    def stub(*, instruction, agent_output, reference_output, side_seed, judge_model=None):
        judge_calls.append(agent_output)
        return JudgeVerdict("agent", 1.0, "m", "stub", "m", None, 0.0)

    monkeypatch.setattr(env_mod, "judge_pair", stub)
    env = AlpacaEvalEnvironment(variant="alpaca_eval")
    env.reset(split="test", seed=0, limit=1)
    out = env.step(answer="")
    assert out["reward"] == 0.0
    assert out["judge_error"] == "empty agent response"
    assert judge_calls == []  # no judge call was made


def test_env_seed_rotates_index_deterministically(monkeypatch):
    if not V1_TEST_FILE.exists():
        pytest.skip("Splits not prepared.")
    _stub_winner_judge(monkeypatch)
    env = AlpacaEvalEnvironment(variant="alpaca_eval")
    rows = _load_jsonl(V1_TEST_FILE)
    for n in [0, 1, 5, 7]:
        obs = env.reset(split="test", seed=n, limit=1)
        assert obs["id"] == rows[n % len(rows)]["id"]


def test_env_step_publishes_module_cache(monkeypatch):
    if not V1_TEST_FILE.exists():
        pytest.skip("Splits not prepared.")
    _stub_winner_judge(monkeypatch)
    env = AlpacaEvalEnvironment(variant="alpaca_eval")
    env.reset(split="test", seed=0, limit=1)
    env.step(answer="reply")
    cached = get_last_verdict("alpaca_eval")
    assert cached is not None
    assert cached["task"] == "alpaca_eval"
    assert cached["reward"] == 1.0


# ---------------------------------------------------------------------------
# Runtime resolver
# ---------------------------------------------------------------------------


def test_peel_variant_split():
    assert _peel_variant_split("alpaca_eval") == ("alpaca_eval", None)
    assert _peel_variant_split("alpaca_eval:test") == ("alpaca_eval", "test")
    assert _peel_variant_split("alpaca_eval_2") == ("alpaca_eval_2", None)
    assert _peel_variant_split("alpaca_eval_2:full") == ("alpaca_eval_2", "full")
    assert _peel_variant_split("ifbench") is None
    assert _peel_variant_split("alpaca_eval_3") is None


def test_resolve_alpaca_eval_returns_handler():
    h1 = resolve_alpaca_eval("alpaca_eval")
    h2 = resolve_alpaca_eval("alpaca_eval_2:test")
    none = resolve_alpaca_eval("swebench")
    assert h1 is not None and h1.name == "alpaca_eval"
    assert h2 is not None and h2.name == "alpaca_eval_2"
    assert none is None


def test_resolve_alpaca_eval_env_override(monkeypatch):
    monkeypatch.setenv("ALPACAEVAL_VARIANT", "alpaca_eval_2")
    monkeypatch.setenv("ALPACAEVAL_SPLIT", "val")
    h = resolve_alpaca_eval("alpaca_eval:test")
    assert h is not None
    body = h.build_episode_task(1)
    # env var wins for both variant and split
    assert "task='alpaca_eval_2'" in body
    assert "split='val'" in body


# ---------------------------------------------------------------------------
# Tool defs
# ---------------------------------------------------------------------------


def test_tool_defs_v1_v2_distinct_task_enum():
    assert TOOL_DEFS_V1[0]["function"]["parameters"]["properties"]["task"]["enum"] == ["alpaca_eval"]
    assert TOOL_DEFS_V2[0]["function"]["parameters"]["properties"]["task"]["enum"] == ["alpaca_eval_2"]
    # Same tool surface otherwise
    n1 = [td["function"]["name"] for td in TOOL_DEFS_V1]
    n2 = [td["function"]["name"] for td in TOOL_DEFS_V2]
    assert n1 == n2 == ["env_reset", "env_observe", "env_step", "env_next"]


# ---------------------------------------------------------------------------
# BenchmarkAdapter
# ---------------------------------------------------------------------------


def test_benchmark_adapters_route_to_correct_variants():
    from textgrad_repro.benchmark_adapters import (
        AlpacaEval2Adapter,
        AlpacaEvalAdapter,
        make_adapter,
    )

    a1 = make_adapter("alpaca_eval", cl_env="shopping", cl_train_size=50, cl_eval_size=20, seed=42)
    a2 = make_adapter("alpaca_eval_2", cl_env="shopping", cl_train_size=50, cl_eval_size=20, seed=42)
    assert isinstance(a1, AlpacaEvalAdapter)
    assert isinstance(a2, AlpacaEval2Adapter)
    assert a1.env_for_pool("test")["ALPACAEVAL_VARIANT"] == "alpaca_eval"
    assert a2.env_for_pool("test")["ALPACAEVAL_VARIANT"] == "alpaca_eval_2"
    assert a1.task_for_episode("test", 1) == "alpaca_eval:test"
    assert a2.task_for_episode("test", 1) == "alpaca_eval_2:test"


def test_benchmark_adapter_paired_keys():
    """Both adapters must surface the SAME instruction key for the
    same episode index, so the OOD comparison is apples-to-apples.
    """
    if not (V1_TEST_FILE.exists() and V2_TEST_FILE.exists()):
        pytest.skip("Splits not prepared.")
    from textgrad_repro.benchmark_adapters import AlpacaEval2Adapter, AlpacaEvalAdapter

    a1 = AlpacaEvalAdapter()
    a2 = AlpacaEval2Adapter()
    for ep in [1, 2, 7, 50]:
        k1 = a1.task_key_for_episode("test", ep)
        k2 = a2.task_key_for_episode("test", ep)
        # Strip the variant prefix and compare the trailing instruction id.
        tail1 = k1.split(":", 2)[-1]
        tail2 = k2.split(":", 2)[-1]
        assert tail1 == tail2, f"ep={ep}: {k1!r} vs {k2!r}"


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_registry_register_adds_both_variants():
    from environment.tasks.registry import TaskEnvironmentRegistry

    reg = TaskEnvironmentRegistry.__new__(TaskEnvironmentRegistry)
    reg._entries = {}
    reg._instances = {}
    reg._active_task = None
    register(reg)
    assert "alpaca_eval" in reg._entries
    assert "alpaca_eval_2" in reg._entries
    # Both runtime resolvers should accept either prefix.
    e1 = reg._entries["alpaca_eval"]
    e2 = reg._entries["alpaca_eval_2"]
    assert e1.runtime_resolver is resolve_alpaca_eval
    assert e2.runtime_resolver is resolve_alpaca_eval
