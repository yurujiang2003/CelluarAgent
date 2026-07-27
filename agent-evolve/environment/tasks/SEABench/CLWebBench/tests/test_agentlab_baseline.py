from __future__ import annotations

import os
from types import SimpleNamespace

import bgym
import pytest

from cwb.agentlab._bootstrap import ensure_agentlab_available
from cwb.agentlab.agents.minimal_agent import (
    TEST_MODEL_KEY,
    CWBMinimalGroundedAgentArgs,
    CWBRawBidSmokeAgentArgs,
    build_raw_bid_prompt,
    parse_code_block_action,
    resolve_chat_model_args,
    resolve_candidate_bid,
)
from cwb.agentlab.agents.ovoskill_agent import (
    CWBOvOSkillAgentArgs,
    _model_id_from_key,
    _resolve_cognitive_config,
    configure_openrouter_environment,
    parse_ovoskill_text_action,
)
from cwb.agentlab.benchmark import make_single_task_smoke_benchmark
from cwb.agentlab.benchmark import make_cwb_benchmark
from cwb.agentlab.run_corpdesk_no_sense_skill_sweep import discover_skill_snapshots
from cwb.agentlab.run_corpdesk_no_sense_evolve import _last_recorded_action
from cwb.agentlab.run_task_pack import select_pack_task_ids, shuffled_task_ids, slice_task_ids
from tests.task_audit import RAW_TASKS


_has_shopping_pack = any(task["task_id"].startswith("shop_iccl1_") for task in RAW_TASKS)


def test_make_single_task_smoke_benchmark_registers_before_construction(monkeypatch):
    import cwb.agentlab.benchmark as benchmark_module

    events = []

    def fake_register(server_url):
        events.append(("register", server_url))

    class FakeBenchmark:
        def __init__(self, *args, **kwargs):
            assert events == [("register", "http://example.test")]
            self.kwargs = kwargs

    monkeypatch.setattr(benchmark_module, "register_all", fake_register)
    monkeypatch.setattr(benchmark_module.bgym, "Benchmark", FakeBenchmark)

    benchmark = benchmark_module.make_single_task_smoke_benchmark(
        server_url="http://example.test",
        task_id="cwb.shop_iccl1_001",
        max_steps=7,
        headless=True,
    )

    assert isinstance(benchmark, FakeBenchmark)


def test_make_single_task_smoke_benchmark_shape():
    benchmark = make_single_task_smoke_benchmark(
        server_url="http://127.0.0.1:5000",
        task_id="cwb.shop_iccl1_001",
        max_steps=7,
        headless=True,
    )

    assert benchmark.name == "cwb_smoke"
    assert benchmark.backends == []
    assert benchmark.is_multi_tab is False
    assert benchmark.supports_parallel_seeds is True
    assert len(benchmark.env_args_list) == 1
    assert benchmark.env_args_list[0].task_name == "cwb.shop_iccl1_001"
    assert benchmark.env_args_list[0].task_seed == 0


def test_raw_prompt_includes_only_current_page_fields():
    prompt = build_raw_bid_prompt(
        obs={
            "goal_text": "Buy the reliable earbuds.",
            "url": "http://example.test/cart",
            "title": "Cart",
            "axtree_txt": "[12] button 'Checkout'",
            "pruned_html": "<button bid=\"12\">Checkout</button>",
            "last_action": "click('9')",
            "last_action_error": "",
        },
        history=[{"action": "click('9')", "errored": False, "error": "", "page_changed": True}],
        action_description="click('12')",
    )

    assert "Buy the reliable earbuds." in prompt
    assert "http://example.test/cart" in prompt
    assert "Cart" in prompt
    assert "[12] button 'Checkout'" in prompt
    assert "click('9')" in prompt
    assert "Current AXTree" in prompt
    assert "Current pruned HTML" in prompt


def test_raw_parser_rejects_missing_or_multiple_blocks():
    with pytest.raises(Exception):
        parse_code_block_action("click('12')")

    with pytest.raises(Exception):
        parse_code_block_action("```python\nclick('12')\n```\n```python\nclick('13')\n```")


def test_grounded_resolver_maps_unique_target():
    axtree = "[12] button 'Checkout Selected Items'\n[13] button 'Place Order'"
    assert resolve_candidate_bid(axtree, "Checkout Selected Items", "button") == "12"


def test_grounded_resolver_rejects_ambiguous_target():
    axtree = "[12] button 'Add to Cart'\n[13] button 'Add to Cart'"
    with pytest.raises(ValueError):
        resolve_candidate_bid(axtree, "Add to Cart", "button")


def test_custom_agent_args_work_with_make_study():
    ensure_agentlab_available()
    from agentlab.experiments.study import make_study

    benchmark = make_cwb_benchmark(
        server_url="http://127.0.0.1:5000",
        task_ids=["cwb.shop_iccl1_001"],
        max_steps=2,
        headless=True,
    )

    agent_args = CWBRawBidSmokeAgentArgs(model_key=TEST_MODEL_KEY)
    study = make_study(agent_args=agent_args, benchmark=benchmark, suffix="unit")

    assert len(study.exp_args_list) == 1
    assert study.exp_args_list[0].env_args.task_name == "cwb.shop_iccl1_001"
    assert study.exp_args_list[0].agent_args.agent_name.startswith("CWBRawBidSmokeAgentArgs")


def test_grounded_agent_args_use_same_platform_contract():
    agent_args = CWBMinimalGroundedAgentArgs(model_key=TEST_MODEL_KEY)
    assert agent_args.action_set_args.subsets == ("bid", "nav", "tab", "infeas", "custom")
    assert agent_args.action_set_args.multiaction is False
    assert agent_args.action_set_args.strict is False
    assert agent_args.action_set_args.retry_with_force is False
    assert agent_args.action_set_args.demo_mode == "off"


def test_ovoskill_agent_args_use_same_platform_contract():
    agent_args = CWBOvOSkillAgentArgs(
        model_key="openrouter/openai/gpt-5-mini",
        skills_dir="/tmp/evolved-skills",
    )
    assert agent_args.action_set_args.subsets == ("bid", "nav", "tab", "infeas", "custom")
    assert agent_args.action_set_args.multiaction is False
    assert agent_args.action_set_args.strict is False
    assert agent_args.action_set_args.retry_with_force is False
    assert agent_args.action_set_args.demo_mode == "off"
    assert agent_args.agent_name == "CWBOvOSkillAgentArgs-openai_gpt-5-mini"
    assert agent_args.skills_dir == "/tmp/evolved-skills"


def test_ovoskill_supports_swdv_leave_one_out_configs():
    no_value = _resolve_cognitive_config(
        "swdv_partial",
        "sense,world_model,decide",
    )
    assert no_value.mode == "swdv_partial"
    assert no_value.enabled_organs == ("sense", "world_model", "decide")
    assert no_value.use_soul is True
    assert no_value.use_cognitive_skills is True
    assert no_value.is_organ_enabled("value") is False

    no_swdv = _resolve_cognitive_config("no_swdv", "")
    assert no_swdv.mode == "no_swdv"
    assert no_swdv.enabled_organs == ()
    assert no_swdv.use_soul is False
    assert no_swdv.use_cognitive_skills is False


def test_ovoskill_openrouter_env_mapping(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    configure_openrouter_environment("openrouter/qwen/qwen3-8b")

    assert os.environ["OPENAI_API_KEY"] == "sk-or-test"
    assert os.environ["OPENAI_BASE_URL"] == "https://openrouter.ai/api/v1"
    assert os.environ["MODEL_ID"] == "qwen/qwen3-8b"
    assert _model_id_from_key("deepseek/deepseek-chat") == "deepseek/deepseek-chat"


def test_unknown_openrouter_key_is_supported_dynamically():
    model_args = resolve_chat_model_args("openrouter/google/gemini-3.1-pro-preview-customtools")
    assert model_args.model_name == "google/gemini-3.1-pro-preview-customtools"


def test_unknown_bare_provider_key_is_supported_as_openrouter_shorthand():
    model_args = resolve_chat_model_args("google/gemini-3.1-pro-preview-customtools")
    assert model_args.model_name == "google/gemini-3.1-pro-preview-customtools"


def test_select_pack_task_ids_finds_canonical_shopping_pack():
    if not _has_shopping_pack:
        with pytest.raises(ValueError):
            select_pack_task_ids("shop_iccl1_")
        return
    task_ids = select_pack_task_ids("shop_iccl1_")
    assert task_ids == sorted(task_ids)
    assert len(task_ids) == len(set(task_ids))
    assert all(task_id.startswith("shop_iccl1_") for task_id in task_ids)
    assert task_ids[0] == "shop_iccl1_001"


def test_select_pack_task_ids_supports_corpdesk_env():
    task_ids = select_pack_task_ids("corpdesk_v1_", env="corpdesk")

    assert len(task_ids) == 132
    assert task_ids[0] == "corpdesk_v1_001"
    assert task_ids[-1] == "corpdesk_v1_132"


def test_select_pack_task_ids_supports_large_shopping_iccl_pack():
    if not _has_shopping_pack:
        with pytest.raises(ValueError):
            select_pack_task_ids("shop_iccl1_")
        return
    task_ids = select_pack_task_ids("shop_iccl1_")

    assert len(task_ids) >= 100
    assert task_ids == sorted(task_ids)
    assert task_ids[0] == "shop_iccl1_001"


def test_shuffled_task_ids_is_reproducible():
    task_ids = ["shop_iccl1_001", "shop_iccl1_002", "shop_iccl1_003"]
    assert shuffled_task_ids(task_ids, 7) == shuffled_task_ids(task_ids, 7)
    assert shuffled_task_ids(task_ids, None) == task_ids


def test_slice_task_ids_uses_one_based_inclusive_bounds():
    task_ids = [f"corpdesk_v1_{index:03d}" for index in range(1, 133)]

    train = slice_task_ids(task_ids, 1, 100)
    test = slice_task_ids(task_ids, 101, 132)

    assert len(train) == 100
    assert train[0] == "corpdesk_v1_001"
    assert train[-1] == "corpdesk_v1_100"
    assert len(test) == 32
    assert test[0] == "corpdesk_v1_101"
    assert test[-1] == "corpdesk_v1_132"


def test_discover_skill_snapshots_skips_initial_by_default(tmp_path):
    initial = tmp_path / "0000_initial"
    after_cycle = tmp_path / "0005_after_cycle_005"
    empty = tmp_path / "0010_after_cycle_010"
    (initial / "cognitive" / "sense").mkdir(parents=True)
    (after_cycle / "learned").mkdir(parents=True)
    empty.mkdir()
    (initial / "cognitive" / "sense" / "SKILL.md").write_text("---\nname: sense\n---\nbody\n")
    (after_cycle / "learned" / "corpdesk.md").write_text("---\nname: corpdesk\n---\nbody\n")

    snapshots = discover_skill_snapshots(tmp_path, include_initial=False)

    assert snapshots == [after_cycle]
    assert discover_skill_snapshots(tmp_path, include_initial=True) == [initial, after_cycle]


def test_ovoskill_text_action_recovers_qwen_pseudo_tool_call():
    action, think = parse_ovoskill_text_action(
        ' "arguments": {"bid": "62", "think": "inspect request"}}'
    )
    assert action == "click('62')"
    assert think == "inspect request"


def test_ovoskill_text_action_prefers_explicit_wrapper_action():
    action, think = parse_ovoskill_text_action(
        """ "arguments": {"action": "fill('12', 'hello')", "think": "type"}}"""
    )
    assert action == "fill('12', 'hello')"
    assert think == "type"


def test_ovoskill_text_action_rejects_internal_skill_method():
    with pytest.raises(ValueError):
        parse_ovoskill_text_action(
            ' "arguments": {"action": "generate_hypotheses", "input": "task"}}'
        )


def test_ovoskill_text_action_accepts_plain_action_label():
    action, _ = parse_ovoskill_text_action("Reasoning here.\naction:\nclick('62')")
    assert action == "click('62')"


def test_last_recorded_action_skips_terminal_none():
    steps = [
        SimpleNamespace(action='report_infeasible("adapter failure")'),
        SimpleNamespace(action=None),
    ]
    assert _last_recorded_action(steps) == 'report_infeasible("adapter failure")'
