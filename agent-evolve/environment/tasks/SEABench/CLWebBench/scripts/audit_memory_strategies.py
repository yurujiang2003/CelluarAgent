"""Audit + token-breakdown for the three memory strategies.

Two questions answered with direct measurements (not result-reverse-engineering):

  Q1. Are the implementations standard?
      - For each strategy, render its memory block on a fixed scenario
        (4 mock prior tasks + 1 current) and dump the full text so we can
        eyeball it against the canonical paper format.
      - For rolling_summary, also display a real LLM-generated summary
        (one extra OPENROUTER call) so we see the actual output.

  Q2. Why is the prompt-token delta between strategies so small (~14%)?
      - Decompose the prompt into:
            system_prompt  +  memory_block  +  current_task_block
      - Count each component separately for the same scenario.
      - Show what fraction of the prompt comes from memory vs current.

Usage:
    OPENROUTER_API_KEY=... python3 scripts/audit_memory_strategies.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cwb.agentlab.agents.iccl_agent import (
    DEFAULT_HISTORY_AXTREE_MAX_LINES,
    TaskTranscriptRecord, TaskTranscriptStep,
    build_current_task_prompt, build_system_prompt,
    _count_prompt_tokens, _model_uses_tool_calling,
)
from cwb.agentlab.agents.memory import (
    RawHistoryMemory, RollingSummaryMemory, RAGMemory,
)


# --- Build a realistic CWB-flavored test scenario --------------------------

def _mk_step(i: int, axtree: str, action: str, reasoning: str = "") -> TaskTranscriptStep:
    return TaskTranscriptStep(
        step=i,
        url=f"http://127.0.0.1:5000/corpdesk/incidents/{100+i}",
        title=f"Incident #{100+i}",
        history_axtree_txt=axtree,
        reasoning=reasoning or f"I will progress step {i}.",
        action=action,
        last_action="",
        last_action_error="",
    )


def make_prior_tasks(n: int) -> list[TaskTranscriptRecord]:
    AXTREE_SAMPLE = (
        "[1] StaticText 'Incident details'\n"
        "[2] textbox 'Title'\n"
        "[3] combobox 'Priority' [P1, P2, P3, P4]\n"
        "[4] textbox 'Resolution notes'\n"
        "[5] button 'Submit'\n"
        "[6] link 'Related records'\n"
    )
    instructions = [
        "Set incident INC-1042 priority to P2 and assign to network-ops; add resolution code 'rerouted'.",
        "Approve change request CHG-882 with the service-owner approval chain; mark as scheduled.",
        "Create a duplicate incident link from INC-9001 to INC-9087 and set status to 'merged'.",
        "Add asset ASSET-5512 to incident INC-1100 and update record_status to 'investigating'.",
        "Mark CHG-901 as forbidden until the lead-time of 5 days passes; tag reason_code 'cab-deferred'.",
    ]
    records = []
    for i in range(n):
        instr = instructions[i % len(instructions)]
        records.append(TaskTranscriptRecord(
            instruction=instr,
            steps=[
                _mk_step(1, AXTREE_SAMPLE, "click('3')", "Open priority dropdown."),
                _mk_step(2, AXTREE_SAMPLE, "select_option('3', 'P2')", "Choose P2."),
                _mk_step(3, AXTREE_SAMPLE, "fill('4', 'rerouted via vendor B')", "Add resolution note."),
                _mk_step(4, AXTREE_SAMPLE, "click('5')", "Submit form."),
                _mk_step(5, AXTREE_SAMPLE, "submit('done')", "Hand back."),
            ],
        ))
    return records


def make_current_obs() -> dict:
    return {
        "url": "http://127.0.0.1:5000/corpdesk/incidents/200",
        "title": "Incident #200 — pending triage",
        "goal_text": (
            "Triage incident INC-1200: set priority to P1, assign to oncall-team, "
            "and link to parent INC-1180."
        ),
        "axtree_txt": (
            "[10] StaticText 'Incident #200 — pending triage'\n"
            "[11] combobox 'Priority' [P1, P2, P3, P4]\n"
            "[12] combobox 'Assignee team'\n"
            "[13] textbox 'Parent incident'\n"
            "[14] button 'Save'\n"
        ),
        "pruned_html": (
            "<form><select id='priority'><option>P1</option>...</select>"
            "<button id='save'>Save</button></form>"
        ),
        "last_action": "",
        "last_action_error": "",
    }


# --- Component-level token counter ------------------------------------------

def decompose_tokens(strategy, model_name: str) -> dict:
    """Render the agent's prompt for `strategy` on the test scenario; return
    per-component token counts. No LLM is called for raw_history or rag."""
    use_tool_calling = _model_uses_tool_calling(model_name)
    # Make the system prompt with a stub action description (matches
    # what the agent uses; details are irrelevant for token counting).
    system_text = build_system_prompt(
        action_description=(
            "click(bid: str)\nfill(bid: str, value: str)\n"
            "select_option(bid: str, value: str)\nsubmit(note: str)\n"
            "report_infeasible(reason: str)\nnoop()\n"
        ),
        use_tool_calling=use_tool_calling,
    )

    # Populate the strategy with prior tasks
    priors = make_prior_tasks(4)
    for rec in priors:
        strategy.update(rec)

    obs = make_current_obs()
    current_task_trace: list[TaskTranscriptStep] = []  # mid-task: nothing yet

    def make_user_prompt(history_text: str) -> str:
        return build_current_task_prompt(obs, current_task_trace, history_text)

    rendering = strategy.fit_for_prompt(
        current_instruction=obs["goal_text"],
        prompt_token_counter=lambda h: _count_prompt_tokens(system_text, make_user_prompt(h)),
        prompt_input_limit=None,
    )
    memory_text = rendering.text

    # Decompose
    n_total = _count_prompt_tokens(system_text, make_user_prompt(memory_text))
    n_no_memory = _count_prompt_tokens(system_text, make_user_prompt(""))
    n_system = _count_prompt_tokens(system_text, "")
    n_memory_only = _count_prompt_tokens("", memory_text)
    n_current_block_only = _count_prompt_tokens("", make_user_prompt(""))

    return {
        "strategy": strategy.name,
        "memory_text_preview": memory_text[:1200],
        "memory_text_len_chars": len(memory_text),
        "tokens_total": n_total,
        "tokens_system_alone": n_system,
        "tokens_memory_block_alone": n_memory_only,
        "tokens_current_task_block_alone": n_current_block_only,
        "tokens_prompt_with_empty_memory": n_no_memory,
        "tokens_memory_contribution_to_full_prompt": n_total - n_no_memory,
        "metadata": rendering.metadata,
    }


# --- Standardness audit -----------------------------------------------------

def audit_summary_with_real_llm(model_name: str, api_key: str) -> dict:
    """One real LLM call: dump the actual summary text the strategy produces."""
    # Build a minimal chat shim the strategy can call
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")

    class _Shim:
        pass

    shim = _Shim()
    shim.client = client
    strat = RollingSummaryMemory(chat=shim, model_name=model_name, summary_max_tokens=80)
    rec = make_prior_tasks(1)[0]
    summary_text = strat._summarize(rec)
    return {
        "strategy": "rolling_summary",
        "input_instruction": rec.instruction,
        "input_n_steps": len(rec.steps),
        "llm_summary_output": summary_text.strip(),
        "summary_char_len": len(summary_text.strip()),
    }


def audit_rag_retrieval() -> dict:
    """No LLM needed — embed prior + current and show retrieved order."""
    rag = RAGMemory(top_k=3)
    priors = make_prior_tasks(5)
    for rec in priors:
        rag.update(rec)
    cur = (
        "Triage incident INC-1200: set priority to P1, assign to oncall-team, "
        "and link to parent INC-1180."
    )
    retrieved = rag._retrieve(cur, k=3)
    return {
        "strategy": "rag",
        "embedder": type(rag._embedder).__name__,
        "current_query": cur,
        "n_indexed": len(rag._entries),
        "retrieved": [
            {"rank": i + 1, "similarity": round(e["similarity"], 4),
             "instruction": e["record"].instruction}
            for i, e in enumerate(retrieved)
        ],
    }


def main() -> int:
    model = "qwen/qwen3.5-35b-a3b"
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("Set OPENROUTER_API_KEY first.")
        return 1

    print("=" * 84)
    print(" Q1: Standardness audit")
    print("=" * 84)

    rag_audit = audit_rag_retrieval()
    print("\n--- RAG retrieval (5 priors, top-3 by cosine) ---")
    print(f"  embedder: {rag_audit['embedder']}")
    print(f"  query: {rag_audit['current_query']}")
    print(f"  n_indexed: {rag_audit['n_indexed']}")
    for r in rag_audit["retrieved"]:
        print(f"  [{r['rank']}] sim={r['similarity']:.3f}  {r['instruction']}")

    print("\n--- Rolling summary (real LLM call to Qwen) ---")
    try:
        sum_audit = audit_summary_with_real_llm(model, api_key)
        print(f"  input task instruction: {sum_audit['input_instruction']}")
        print(f"  input n_steps: {sum_audit['input_n_steps']}")
        print(f"  LLM output ({sum_audit['summary_char_len']} chars):")
        print(f"    {sum_audit['llm_summary_output']!r}")
    except Exception as exc:
        print(f"  audit failed: {exc}")

    print()
    print("=" * 84)
    print(" Q2: Per-component token decomposition (no LLM)")
    print("=" * 84)

    # For summary, we don't want to burn an LLM call per prior task to populate
    # the buffer. Instead, replace the strategy's _summarize with a stub so the
    # buffer fills with realistic-length placeholder summaries (~50 tokens each).
    class _NoLLMSummary(RollingSummaryMemory):
        def _summarize(self, record):
            return (
                "Resolved an incident: set priority and assignee, added "
                "resolution code, submitted the form. Lesson: priority + "
                "assignee + resolution code together."
            )

    strategies = [
        RawHistoryMemory(history_policy="k", history_k=15),
        _NoLLMSummary(chat=None, model_name=model, buffer_size=20),
        RAGMemory(top_k=3),
    ]

    rows = []
    for strat in strategies:
        info = decompose_tokens(strat, model_name=model)
        rows.append(info)

    print(f"\n{'strategy':<18} {'memory_alone':>14} {'system_alone':>14} "
          f"{'cur_block_alone':>17} {'with_empty_mem':>16} {'total':>9} "
          f"{'mem_contrib':>13}")
    print("-" * 84)
    for r in rows:
        print(f"{r['strategy']:<18} "
              f"{r['tokens_memory_block_alone']:>14} "
              f"{r['tokens_system_alone']:>14} "
              f"{r['tokens_current_task_block_alone']:>17} "
              f"{r['tokens_prompt_with_empty_memory']:>16} "
              f"{r['tokens_total']:>9} "
              f"{r['tokens_memory_contribution_to_full_prompt']:>13}")

    print("\nLegend:")
    print("  memory_alone    — tokens in just the memory block, no other context")
    print("  system_alone    — tokens in just the system prompt")
    print("  cur_block_alone — tokens in current-task block (instruction+AXTree+...)")
    print("  with_empty_mem  — full prompt counting tokens but with memory='' placeholder")
    print("  total           — full prompt with the strategy's actual memory rendering")
    print("  mem_contrib     — total − with_empty_mem  (true cost of adding the memory)")

    print("\n--- Memory block previews (truncated to 1200 chars) ---")
    for r in rows:
        print(f"\n[[ {r['strategy']} ({r['memory_text_len_chars']} chars) ]]")
        print(r["memory_text_preview"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
