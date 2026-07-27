from __future__ import annotations

import sys

import cwb.agentlab.run_iccl_sweep as run_iccl_sweep
from cwb.agentlab.agents.iccl_agent import (
    TaskTranscriptRecord,
    TaskTranscriptStep,
    compact_contextual_observation,
    fit_history_to_prompt,
    parse_react_action_response,
    _build_memory_strategy,
    _model_uses_tool_calling,
)
from cwb.agentlab.agents.minimal_agent import TEST_MODEL_KEY
from cwb.agentlab.run_iccl_pack import parse_args as parse_iccl_pack_args
from cwb.agentlab.run_iccl_sweep import (
    _make_unique_sweep_root,
    _expand_run_configs,
    _run_one_config,
    _resolve_server_urls,
    parse_args as parse_iccl_sweep_args,
)
from cwb.agentlab.run_iso_validate import _build_port_series, _chunk_even, _filter_task_ids_by_range
from cwb.agentlab.agents.iccl_agent import CWBContextualGroundedAgentArgs
from cwb.agentlab.agents.memory import DifficultyGatedRAGMemory


class RecordingChatModel:
    def __init__(self, responses: list[str | None] | None = None):
        self.responses = responses or [
            "<think>\nUse the visible checkout button.\n</think>\n<action>\nclick('12')\n</action>"
        ]
        self.calls = 0
        self.recorded_prompts: list[str] = []

    def __call__(self, messages):
        prompt_text = repr(getattr(messages, "messages", messages))
        self.recorded_prompts.append(prompt_text)
        index = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return {"role": "assistant", "content": self.responses[index]}

    def get_stats(self):
        return {"n_api_calls": self.calls}


class _FakeCompletionMessage:
    def __init__(self, content: str, reasoning: str | None = None):
        self.content = content
        self.reasoning = reasoning


class _FakeCompletionChoice:
    def __init__(self, response):
        if isinstance(response, tuple):
            content, reasoning = response
        else:
            content, reasoning = response, None
        self.message = _FakeCompletionMessage(content, reasoning)


class _FakeCompletionResponse:
    def __init__(self, response):
        self.choices = [_FakeCompletionChoice(response)]


class _FakeCompletions:
    def __init__(self, responses: list[str | tuple[str, str]]):
        self.responses = responses
        self.calls = 0
        self.kwargs: list[dict] = []

    def create(self, **kwargs):
        self.kwargs.append(dict(kwargs))
        index = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return _FakeCompletionResponse(self.responses[index])


class _FakeOpenAIChat:
    def __init__(self, responses: list[str | tuple[str, str]]):
        self.client = type("Client", (), {})()
        self.client.chat = type("Chat", (), {})()
        self.client.chat.completions = _FakeCompletions(responses)


def _make_agent(*, history_policy: str = "full", history_k: int = 10, max_input_tokens: int = 7000):
    agent_args = CWBContextualGroundedAgentArgs(
        model_key=TEST_MODEL_KEY,
        history_policy=history_policy,
        history_k=history_k,
        prompt_token_margin=0,
    )
    agent = agent_args.make_agent()
    agent.chat = RecordingChatModel()
    agent.chat_model_args.max_input_tokens = max_input_tokens
    return agent


def _obs(goal_text: str = "Buy the reliable earbuds.") -> dict:
    return {
        "goal_text": goal_text,
        "url": "http://example.test/cart",
        "title": "Cart",
        "axtree_txt": "[12] button 'Checkout'\n[13] link 'Continue shopping'",
        "history_axtree_txt": "[12] button 'Checkout'\n[13] link 'Continue shopping'",
        "pruned_html": "<button bid=\"12\">Checkout</button>",
        "last_action": "click('9')",
        "last_action_error": "",
    }


def _history_step(step: int, fill: str = "checkout") -> TaskTranscriptStep:
    return TaskTranscriptStep(
        step=step,
        url=f"http://example.test/{fill}/{step}",
        title=f"{fill.title()} {step}",
        history_axtree_txt="\n".join(f"[{step}] line {idx} {fill}" for idx in range(1, 80)),
        reasoning=f"Reason about {fill} step {step}",
        action=f"click('{step}')",
    )


def _task_record(instruction: str, step_count: int) -> TaskTranscriptRecord:
    return TaskTranscriptRecord(
        instruction=instruction,
        steps=[_history_step(step=i, fill=instruction.lower().replace(" ", "-")) for i in range(1, step_count + 1)],
    )


def _count_text_tokens(text: str) -> int:
    return len((text or "").split())


def test_iso_policy_does_not_include_previous_task_transcript():
    agent = _make_agent(history_policy="iso")
    agent.task_history = [_task_record("Previous hidden task", 1)]
    agent.start_task("Buy the reliable earbuds.")

    _, agent_info = agent.get_action(_obs())
    prompt_text = agent_info.chat_messages.to_string()

    assert "Previous hidden task" not in prompt_text
    assert "## Previous Task" not in prompt_text


def test_iccl_agent_retries_when_assistant_content_is_none():
    agent = _make_agent(history_policy="iso")
    agent.chat = RecordingChatModel(
        responses=[
            None,
            "<think>\nUse the visible checkout button.\n</think>\n<action>\nclick('12')\n</action>",
        ]
    )
    agent.start_task("Buy the reliable earbuds.")

    action, agent_info = agent.get_action(_obs())

    assert action == "click('12')"
    assert agent_info.stats["n_retry"] == 1
    assert agent.chat.calls == 2


def test_react_parser_accepts_action_without_think_tag_for_qwen_style_output():
    agent = _make_agent(history_policy="iso")
    parsed = parse_react_action_response(
        "The Figma request link is visible, so I should open it.\n\n<action>click(\"12\")</action>",
        agent.action_set,
    )

    assert parsed["action"] == 'click("12")'
    assert "Figma request link" in parsed["reasoning"]


def test_react_parser_extracts_valid_action_call_without_xml_tags():
    agent = _make_agent(history_policy="iso")
    parsed = parse_react_action_response(
        'The visible target is the request link. ACTION: click("12")',
        agent.action_set,
    )

    assert parsed["action"] == 'click("12")'
    assert "visible target" in parsed["reasoning"]


def test_qwen35_a3b_uses_text_react_protocol_not_forced_tool_choice():
    agent = _make_agent(history_policy="iso")
    agent.chat_model_args.model_name = "qwen/qwen3.5-35b-a3b"
    agent._use_tool_calling = _model_uses_tool_calling(agent.chat_model_args.model_name)
    agent.chat = RecordingChatModel(
        responses=[
            "The checkout button is visible and should be clicked.\n\n<action>click('12')</action>"
        ]
    )
    agent.start_task("Buy the reliable earbuds.")

    action, agent_info = agent.get_action(_obs())

    assert not agent._use_tool_calling
    assert action == "click('12')"
    assert agent_info.stats["action_protocol"] == "text_react"
    assert agent.chat.calls == 1


def test_full_policy_keeps_raw_history_without_benchmark_leakage():
    agent = _make_agent(history_policy="full")
    agent.task_history = [
        TaskTranscriptRecord(
            instruction="Find a durable charging cable.",
            steps=[
                TaskTranscriptStep(
                    step=1,
                    url="http://example.test/search?q=cable",
                    title="Search",
                    history_axtree_txt="[8] link 'Cable'\n[9] button 'Add to Cart'",
                    reasoning="The cable listing is visible.",
                    action="click('8')",
                )
            ],
        )
    ]
    agent.start_task("Buy the reliable earbuds.")

    _, agent_info = agent.get_action(_obs())
    prompt_text = agent_info.chat_messages.to_string()

    assert "Find a durable charging cable." in prompt_text
    assert "The cable listing is visible." in prompt_text
    assert "cwb." not in prompt_text
    assert "shop_iccl1_" not in prompt_text
    assert "correct" not in prompt_text
    assert "reward" not in prompt_text
    assert "details" not in prompt_text
    assert "terminal" not in prompt_text


def test_difficulty_gated_rag_skips_history_for_easy_task():
    chat = _FakeOpenAIChat(["A"])
    memory = DifficultyGatedRAGMemory(
        chat=chat,
        model_name="test-model",
        strict=False,
        top_k=3,
    )
    memory.update(_task_record("Compare several charger coupons.", 2))

    rendering = memory.fit_for_prompt(
        current_instruction="Open the cart and click checkout.",
        prompt_token_counter=_count_text_tokens,
        prompt_input_limit=None,
    )

    assert rendering.text == "No prior tasks."
    assert rendering.requested_records == 0
    assert rendering.retained_records == 0
    assert rendering.metadata["gate_decision"] == "easy"
    assert rendering.metadata["gate_used_rag"] is False
    assert chat.client.chat.completions.calls == 1


def test_difficulty_gated_rag_retrieves_three_tasks_when_hard():
    chat = _FakeOpenAIChat(["B"])
    memory = DifficultyGatedRAGMemory(
        chat=chat,
        model_name="test-model",
        strict=False,
        top_k=3,
    )
    for idx in range(5):
        memory.update(_task_record(f"Past coupon basket task {idx}", 1))

    rendering = memory.fit_for_prompt(
        current_instruction="Find the cheapest compatible basket with coupons.",
        prompt_token_counter=_count_text_tokens,
        prompt_input_limit=None,
    )

    assert "## Relevant Past Tasks" in rendering.text
    assert rendering.requested_records == 3
    assert rendering.retained_records == 3
    assert rendering.metadata["gate_decision"] == "hard"
    assert rendering.metadata["gate_used_rag"] is True
    assert rendering.metadata["rag"]["top_k"] == 3


def test_difficulty_gated_rag_reuses_gate_decision_within_task():
    chat = _FakeOpenAIChat(["B"])
    memory = DifficultyGatedRAGMemory(
        chat=chat,
        model_name="test-model",
        strict=False,
        top_k=3,
    )
    memory.update(_task_record("Past after-sales task", 1))

    for _ in range(2):
        memory.fit_for_prompt(
            current_instruction="File the right after-sales request.",
            prompt_token_counter=_count_text_tokens,
            prompt_input_limit=None,
        )

    assert chat.client.chat.completions.calls == 1


def test_difficulty_gated_rag_uses_reasoning_when_gate_content_is_empty():
    chat = _FakeOpenAIChat([
        (
            "",
            "The rubric mentions A and B. This needs route comparison. Final decision: B.",
        )
    ])
    memory = DifficultyGatedRAGMemory(
        chat=chat,
        model_name="test-model",
        strict=False,
        top_k=3,
    )
    memory.update(_task_record("Past coupon task", 1))

    rendering = memory.fit_for_prompt(
        current_instruction="Choose the cheapest coupon basket.",
        prompt_token_counter=_count_text_tokens,
        prompt_input_limit=None,
    )

    assert rendering.metadata["gate_decision"] == "hard"
    assert rendering.metadata["gate"]["decision_source"] == "model"
    assert rendering.metadata["gate"]["raw_decision"] == "B"
    assert rendering.requested_records == 1


def test_difficulty_gated_rag_retries_unparsable_gate_response():
    chat = _FakeOpenAIChat(["", "A"])
    memory = DifficultyGatedRAGMemory(
        chat=chat,
        model_name="test-model",
        strict=False,
        top_k=3,
        gate_retries=1,
    )
    memory.update(_task_record("Past coupon task", 1))

    rendering = memory.fit_for_prompt(
        current_instruction="Open the order history.",
        prompt_token_counter=_count_text_tokens,
        prompt_input_limit=None,
    )

    assert rendering.text == "No prior tasks."
    assert rendering.metadata["gate_decision"] == "easy"
    assert rendering.metadata["gate"]["attempts"] == 2
    assert chat.client.chat.completions.calls == 2
    assert [
        call["max_tokens"]
        for call in chat.client.chat.completions.kwargs
    ] == [8, 16]


def test_difficulty_gated_rag_retry_doubles_large_gate_budget():
    chat = _FakeOpenAIChat(["", "B"])
    memory = DifficultyGatedRAGMemory(
        chat=chat,
        model_name="test-model",
        strict=False,
        top_k=3,
        gate_max_tokens=4000,
        gate_retries=1,
    )
    memory.update(_task_record("Past coupon task", 1))

    rendering = memory.fit_for_prompt(
        current_instruction="Compare order history before closing the assignment.",
        prompt_token_counter=_count_text_tokens,
        prompt_input_limit=None,
    )

    assert rendering.metadata["gate_decision"] == "hard"
    assert rendering.metadata["gate"]["gate_max_tokens"] == 8000
    assert [
        call["max_tokens"]
        for call in chat.client.chat.completions.kwargs
    ] == [4000, 8000]


def test_difficulty_gated_rag_still_accepts_legacy_easy_hard_labels():
    easy_chat = _FakeOpenAIChat(["EASY"])
    easy_memory = DifficultyGatedRAGMemory(
        chat=easy_chat,
        model_name="test-model",
        strict=False,
    )
    easy = easy_memory.fit_for_prompt(
        current_instruction="Open the current assignment.",
        prompt_token_counter=_count_text_tokens,
        prompt_input_limit=None,
    )

    hard_chat = _FakeOpenAIChat(["HARD"])
    hard_memory = DifficultyGatedRAGMemory(
        chat=hard_chat,
        model_name="test-model",
        strict=False,
    )
    hard_memory.update(_task_record("Past policy task", 1))
    hard = hard_memory.fit_for_prompt(
        current_instruction="Compare similar workflow routes.",
        prompt_token_counter=_count_text_tokens,
        prompt_input_limit=None,
    )

    assert easy.metadata["gate_decision"] == "easy"
    assert hard.metadata["gate_decision"] == "hard"


def test_build_memory_strategy_constructs_difficulty_gated_rag():
    memory = _build_memory_strategy(
        memory_strategy="difficulty_gated_rag",
        memory_options={"strict": False},
        chat=_FakeOpenAIChat(["A"]),
        model_name="test-model",
        history_policy="k",
        history_k=10,
    )

    assert isinstance(memory, DifficultyGatedRAGMemory)
    assert memory.top_k == 10


def test_build_memory_strategy_uses_default_three_for_zero_k_gated_rag():
    memory = _build_memory_strategy(
        memory_strategy="difficulty_gated_rag",
        memory_options={"strict": False},
        chat=_FakeOpenAIChat(["A"]),
        model_name="test-model",
        history_policy="k",
        history_k=0,
    )

    assert isinstance(memory, DifficultyGatedRAGMemory)
    assert memory.top_k == 3


def test_fit_history_to_prompt_drops_oldest_tasks_first():
    selection = fit_history_to_prompt(
        task_history=[
            _task_record("Task Alpha", 2),
            _task_record("Task Beta", 2),
        ],
        history_policy="full",
        history_k=10,
        system_prompt="System prompt",
        obs=_obs("Current task"),
        current_task_trace=[],
        prompt_input_limit=120,
    )

    assert selection.prompt_input_tokens <= 120
    assert selection.requested_tasks == 2
    assert selection.dropped_tasks >= 1
    assert len(selection.retained_records) <= 1
    if selection.retained_records:
        assert selection.retained_records[0].instruction == "Task Beta"


def test_fit_history_to_prompt_truncates_steps_when_one_task_is_too_large():
    selection = fit_history_to_prompt(
        task_history=[_task_record("Very Large Task", 4)],
        history_policy="full",
        history_k=10,
        system_prompt="System prompt",
        obs=_obs("Current task"),
        current_task_trace=[],
        prompt_input_limit=120,
    )

    assert selection.prompt_input_tokens <= 120
    assert selection.requested_tasks == 1
    assert selection.truncated_steps > 0 or not selection.retained_records


def test_compact_contextual_observation_uses_visible_axtree_and_limits_lines(monkeypatch):
    observed_kwargs = {}

    def fake_flatten_axtree_to_str(_axtree_object, **kwargs):
        observed_kwargs.update(kwargs)
        return "line-1\nline-2\nline-3"

    monkeypatch.setattr(
        "cwb.agentlab.agents.iccl_agent.flatten_axtree_to_str",
        fake_flatten_axtree_to_str,
    )

    processed = compact_contextual_observation(
        raw_obs={
            "goal_object": [{"type": "text", "text": "Buy the reliable earbuds."}],
            "open_pages_urls": ["http://example.test/cart"],
            "open_pages_titles": ["Cart"],
            "active_page_index": 0,
            "axtree_object": {"nodes": []},
            "extra_element_properties": {"12": {"visibility": True}},
            "axtree_txt": "fallback-axtree",
            "pruned_html": "<button bid=\"12\">Checkout</button>",
            "last_action": "click('9')",
            "last_action_error": "",
        },
        processed_obs=None,
        history_axtree_max_lines=2,
    )

    assert processed["history_axtree_txt"] == "line-1\nline-2"
    assert observed_kwargs["filter_visible_only"] is True
    assert observed_kwargs["remove_redundant_static_text"] is True


def test_pack_cli_uses_history_arguments(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prog",
            "--history-policy",
            "full",
            "--history-k",
            "7",
            "--history-axtree-max-lines",
            "55",
            "--reward-mode",
            "fractional",
        ],
    )
    args = parse_iccl_pack_args()

    assert args.history_policy == "full"
    assert args.history_k == 7
    assert args.history_axtree_max_lines == 55
    assert args.reward_mode == "fractional"
    assert not hasattr(args, "memory_mode")
    assert not hasattr(args, "task_memory_token_budget")


def test_sweep_cli_expands_iso_k_full_policies(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prog",
            "--history-policies",
            "iso,k,full",
            "--history-k-values",
            "3,10",
            "--start-id",
            "3",
            "--end-id",
            "8",
        ],
    )
    args = parse_iccl_sweep_args()
    configs = _expand_run_configs(["iso", "k", "full"], [3, 10])

    assert args.history_policies == "iso,k,full"
    assert args.history_k_values == "3,10"
    assert args.start_id == 3
    assert args.end_id == 8
    assert configs == [("iso", 0), ("k", 3), ("k", 10), ("full", 0)]


def test_sweep_cli_accepts_difficulty_gated_rag(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prog",
            "--memory-strategy",
            "difficulty_gated_rag",
            "--memory-options",
            '{"top_k": 3, "strict": false}',
        ],
    )
    args = parse_iccl_sweep_args()

    assert args.memory_strategy == "difficulty_gated_rag"
    assert args.memory_options == '{"top_k": 3, "strict": false}'


def test_parallel_sweep_requires_distinct_server_urls():
    try:
        _resolve_server_urls(
            server_url="http://127.0.0.1:5001",
            server_urls=[],
            n_configs=3,
            parallel=True,
        )
    except ValueError as exc:
        assert "distinct server URL per run config" in str(exc)
    else:
        raise AssertionError("Expected parallel sweep URL validation to fail.")


def test_parallel_sweep_accepts_one_server_per_config():
    urls = _resolve_server_urls(
        server_url="http://127.0.0.1:5001",
        server_urls=[
            "http://127.0.0.1:5001",
            "http://127.0.0.1:5002",
            "http://127.0.0.1:5003",
        ],
        n_configs=3,
        parallel=True,
    )

    assert urls == [
        "http://127.0.0.1:5001",
        "http://127.0.0.1:5002",
        "http://127.0.0.1:5003",
    ]


def test_make_unique_sweep_root_avoids_reusing_existing_directory(tmp_path):
    first = _make_unique_sweep_root(tmp_path, "corpdesk-iccl-sweep")
    second = _make_unique_sweep_root(tmp_path, "corpdesk-iccl-sweep")

    assert first.exists()
    assert second.exists()
    assert first != second


def test_run_one_config_drops_internal_sweep_metadata(monkeypatch):
    observed_kwargs = {}

    def fake_run_contextual_pack(**kwargs):
        observed_kwargs.update(kwargs)
        return {"summary": {}, "results": []}

    monkeypatch.setattr(
        "cwb.agentlab.run_iccl_sweep.run_contextual_pack",
        fake_run_contextual_pack,
    )

    _run_one_config(
        {
            "server_url": "http://127.0.0.1:5001",
            "env_name": "corpdesk",
            "pack_prefix": "corpdesk_v1_",
            "model_key": TEST_MODEL_KEY,
            "max_steps": 1,
            "headless": True,
            "shuffle_seed": 12,
            "exp_root": "/tmp",
            "history_policy": "iso",
            "history_k": 10,
            "history_axtree_max_lines": 80,
            "run_name": "unit",
            "run_dir": "/tmp/unit",
            "config_index": 3,
        }
    )

    assert "config_index" not in observed_kwargs


def test_iccl_sweep_main_passes_selected_task_subset_to_each_config(monkeypatch, tmp_path):
    observed_task_lists = []

    def fake_run_one_config(kwargs):
        task_ids = list(kwargs["task_ids_override"])
        observed_task_lists.append(task_ids)
        return {
            "summary": {
                "history_policy": kwargs["history_policy"],
                "history_k": kwargs["history_k"],
                "history_label": kwargs["history_policy"].upper(),
                "history_axtree_max_lines": kwargs["history_axtree_max_lines"],
                "reward_mode": kwargs["reward_mode"],
                "avg_reward": 0.0,
                "n_tasks": len(task_ids),
                "max_prompt_input_tokens_seen": 0,
                "run_dir": str(kwargs["run_dir"]),
            },
            "results": [
                {
                    "order": order,
                    "task_id": task_id,
                    "reward": 0.0,
                    "matched_points": None,
                    "total_points": None,
                    "actual_retained_tasks": 0,
                    "max_prompt_input_tokens_seen": 0,
                }
                for order, task_id in enumerate(task_ids, start=1)
            ],
        }

    monkeypatch.setattr(
        run_iccl_sweep,
        "select_pack_task_ids",
        lambda _pack_prefix, env="shopping": [
            f"shop_iccl1_{index:03d}" for index in range(1, 11)
        ],
    )
    monkeypatch.setattr(run_iccl_sweep, "_preflight_server_urls", lambda _urls: None)
    monkeypatch.setattr(run_iccl_sweep, "_run_one_config", fake_run_one_config)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prog",
            "--server-url",
            "http://127.0.0.1:5001",
            "--history-policies",
            "iso,full",
            "--start-id",
            "3",
            "--end-id",
            "5",
            "--shuffle-seed",
            "-1",
            "--exp-root",
            str(tmp_path),
            "--run-name",
            "unit-sweep",
            "--no-parallel",
        ],
    )

    assert run_iccl_sweep.main() == 0
    assert observed_task_lists == [
        ["shop_iccl1_003", "shop_iccl1_004", "shop_iccl1_005"],
        ["shop_iccl1_003", "shop_iccl1_004", "shop_iccl1_005"],
    ]


def test_iso_chunk_even_splits_60_tasks_into_6_equal_groups():
    tasks = [f"corpdesk_v1_{index:03d}" for index in range(1, 61)]
    chunks = _chunk_even(tasks, 6)

    assert len(chunks) == 6
    assert all(len(chunk) == 10 for chunk in chunks)
    assert chunks[0][0] == "corpdesk_v1_001"
    assert chunks[-1][-1] == "corpdesk_v1_060"


def test_iso_build_port_series_defaults_to_contiguous_ports():
    urls = _build_port_series("http://127.0.0.1:5000", 6)
    assert urls == [
        "http://127.0.0.1:5000",
        "http://127.0.0.1:5001",
        "http://127.0.0.1:5002",
        "http://127.0.0.1:5003",
        "http://127.0.0.1:5004",
        "http://127.0.0.1:5005",
    ]


def test_iso_range_filter_selects_only_expansion_tasks():
    tasks = [f"corpdesk_v1_{index:03d}" for index in range(1, 133)]

    filtered = _filter_task_ids_by_range(tasks, 61, 132)

    assert len(filtered) == 72
    assert filtered[0] == "corpdesk_v1_061"
    assert filtered[-1] == "corpdesk_v1_132"
