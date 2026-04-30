from __future__ import annotations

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
from cwb.agentlab.benchmark import make_single_task_smoke_benchmark
from cwb.agentlab.run_task_pack import select_pack_task_ids, shuffled_task_ids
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

    benchmark = bgym.Benchmark(
        name="cwb_unit",
        high_level_action_set_args=bgym.HighLevelActionSetArgs(
            subsets=("bid", "nav", "tab", "infeas", "submit"),
            multiaction=False,
            strict=False,
            retry_with_force=False,
            demo_mode="off",
        ),
        is_multi_tab=False,
        supports_parallel_seeds=True,
        env_args_list=[
            bgym.EnvArgs(
                task_name="cwb.shop_iccl1_001",
                task_seed=0,
                max_steps=2,
                headless=True,
            )
        ],
        backends=[],
    )

    agent_args = CWBRawBidSmokeAgentArgs(model_key=TEST_MODEL_KEY)
    study = make_study(agent_args=agent_args, benchmark=benchmark, suffix="unit")

    assert len(study.exp_args_list) == 1
    assert study.exp_args_list[0].env_args.task_name == "cwb.shop_iccl1_001"
    assert study.exp_args_list[0].agent_args.agent_name.startswith("CWBRawBidSmokeAgentArgs")


def test_grounded_agent_args_use_same_platform_contract():
    agent_args = CWBMinimalGroundedAgentArgs(model_key=TEST_MODEL_KEY)
    assert agent_args.action_set_args == bgym.HighLevelActionSetArgs(
        subsets=("bid", "nav", "tab", "infeas", "submit"),
        multiaction=False,
        strict=False,
        retry_with_force=False,
        demo_mode="off",
    )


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
