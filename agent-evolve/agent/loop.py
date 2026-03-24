"""AgentLoop — core runtime that drives the single-agent + skill system."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from agent.skills import SkillLoader
from agent.value import normalize_reflection
from environment import EnvironmentRuntime

load_dotenv(override=True)

AGENT_DIR = Path(__file__).resolve().parent
MODEL = os.getenv("MODEL_ID", "gpt-4o")


# ---------------------------------------------------------------------------
# Episode trace
# ---------------------------------------------------------------------------

@dataclass
class EpisodeTrace:
    task: str
    messages: list = field(default_factory=list)
    skills_loaded: list[str] = field(default_factory=list)
    tool_calls_log: list[dict] = field(default_factory=list)
    final_response: str = ""
    reflection: dict | None = None

    def to_dict(self) -> dict:
        d = {
            "task": self.task,
            "skills_loaded": self.skills_loaded,
            "tool_calls_log": self.tool_calls_log,
            "final_response": self.final_response,
        }
        if self.reflection:
            d["reflection"] = self.reflection
        return d


# ---------------------------------------------------------------------------
# Reflection prompt (injected after task completion, not in any skill file)
# ---------------------------------------------------------------------------

_REFLECTION_PROMPT = """\
The episode is complete. Enter Value as a post-hoc reflector and attribution module.

You are NOT a runtime scorer and NOT the action decider. Your job is to compress this
episode into evolution-ready structured evidence.

Protocol (strict order):
1) Record outcome using external signals first (benchmark/verifier/tests/user feedback),
   then execution signals, and only then self-assessment.
2) Evaluate skill marginal effects using rating tiers (0/2/4/6/8/10).
3) Diagnose capability gap with explicit gap_type.
4) Provide one minimal counterfactual.
5) Mark uncertainty and reflection_quality.
6) Put SWDV attribution at the end.

Rules:
- Evidence first: every important conclusion should include concrete evidence.
- Objective-first: use relatively objective external/execution signals to justify all indicators.
- Do not overreach: if evidence is weak, use uncertain.
- A single episode should produce candidate conclusions, not hard mutation commands.
- Distinguish "misapplied_skill" from "missing_skill".
- Add `reasoning` under every major item and every SWDV phase.
- Skill rating level guide (must be evidence-grounded):
  - 0-blocking: skill use directly causes failure/regression or prevents task completion.
  - 2-harmful: strong negative side effects, clearly degrades trajectory though not sole blocker.
  - 4-weak: little or no measurable positive effect; mostly neutral or noisy.
  - 6-moderate: noticeable positive effect on at least one key step, but not decisive.
  - 8-strong: major positive contribution across multiple key steps.
  - 10-critical: decisive enabler; without it the successful path is unlikely.

Output ONLY a YAML block in this exact schema:

```yaml
outcome:
  success: <true|false>
  score: <0.0-1.0>
  source: <benchmark|verifier|execution|user_feedback|self_assessed>
  evidence: []

skills_loaded: []

skill_effects:
  ratings:
    - name: ""
      score: <0|2|4|6|8|10>
      level: <0-blocking|2-harmful|4-weak|6-moderate|8-strong|10-critical>
      evidence: []
      reasoning: ""
  reasoning: ""

capability_gap:
  description: ""
  phase: <sense|world_model|decide|value>
  gap_type: <missing_skill|misapplied_skill|insufficient_observation|uncertain>
  recurring_suspected: <true|false>
  confidence: <0.0-1.0>
  evidence: []
  reasoning: ""

counterfactual:
  minimal_change: ""
  target_phase: <sense|world_model|decide|value>
  expected_effect: ""
  confidence: <0.0-1.0>
  reasoning: ""

uncertainty:
  - item: ""
    reasoning: ""

reflection_quality:
  evidence_coverage: <0.0-1.0>
  attribution_stability: <0.0-1.0>
  likely_overreach: <true|false>
  reasoning: ""

swdv_attribution:
  sense:
    status: <strong|partial|weak|uncertain>
    evidence: []
    confidence: <0.0-1.0>
    reasoning: ""
  world_model:
    status: <strong|partial|weak|uncertain>
    evidence: []
    confidence: <0.0-1.0>
    reasoning: ""
  decide:
    status: <strong|partial|weak|uncertain>
    evidence: []
    confidence: <0.0-1.0>
    reasoning: ""
  value:
    status: <strong|partial|weak|uncertain>
    evidence: []
    confidence: <0.0-1.0>
    reasoning: ""
```"""

_VALUE_STEP_ORDER = [
    "skill_effects",
    "capability_gap",
    "counterfactual",
    "uncertainty",
    "reflection_quality",
    "swdv_attribution",
]

_VALUE_STEP_PROMPTS = {
    "skill_effects": """Output ONLY YAML for this item:

Rating guide:
- 0-blocking: directly causes failure/regression or blocks completion.
- 2-harmful: clear negative impact with strong side effects.
- 4-weak: mostly neutral/minor effect, no clear positive lift.
- 6-moderate: clear but limited positive contribution.
- 8-strong: major positive contribution across key steps.
- 10-critical: decisive enabler for success path.
- Always align score and level; cite concrete evidence.

skill_effects:
  ratings:
    - name: ""
      score: <0|2|4|6|8|10>
      level: <0-blocking|2-harmful|4-weak|6-moderate|8-strong|10-critical>
      evidence: []
      reasoning: ""
  reasoning: ""
""",
    "capability_gap": """Output ONLY YAML for this item:

capability_gap:
  description: ""
  phase: <sense|world_model|decide|value>
  gap_type: <missing_skill|misapplied_skill|insufficient_observation|uncertain>
  recurring_suspected: <true|false>
  confidence: <0.0-1.0>
  evidence: []
  reasoning: ""
""",
    "counterfactual": """Output ONLY YAML for this item:

counterfactual:
  minimal_change: ""
  target_phase: <sense|world_model|decide|value>
  expected_effect: ""
  confidence: <0.0-1.0>
  reasoning: ""
""",
    "uncertainty": """Output ONLY YAML for this item:

uncertainty:
  - item: ""
    reasoning: ""
""",
    "reflection_quality": """Output ONLY YAML for this item:

reflection_quality:
  evidence_coverage: <0.0-1.0>
  attribution_stability: <0.0-1.0>
  likely_overreach: <true|false>
  reasoning: ""
""",
    "swdv_attribution": """Output ONLY YAML for this item:

swdv_attribution:
  sense:
    status: <strong|partial|weak|uncertain>
    evidence: []
    confidence: <0.0-1.0>
    reasoning: ""
  world_model:
    status: <strong|partial|weak|uncertain>
    evidence: []
    confidence: <0.0-1.0>
    reasoning: ""
  decide:
    status: <strong|partial|weak|uncertain>
    evidence: []
    confidence: <0.0-1.0>
    reasoning: ""
  value:
    status: <strong|partial|weak|uncertain>
    evidence: []
    confidence: <0.0-1.0>
    reasoning: ""
""",
}


# ---------------------------------------------------------------------------
# AgentLoop
# ---------------------------------------------------------------------------

class AgentLoop:
    """Single-agent runtime with two-layer skill injection.

    Holds the LLM client, skill loader, and system prompt. Provides three
    high-level operations:

        run(task)      — execute one episode, return EpisodeTrace
        reflect(trace) — trigger the Value phase in the same context
        chat(history)  — one turn in an interactive REPL
    """

    def __init__(
        self,
        skill_loader: SkillLoader | None = None,
        environment_runtime: EnvironmentRuntime | None = None,
        reflection_dir: Path | None = None,
        extra_tools: list[dict] | None = None,
        max_turns: int = 50,
    ):
        self.loader = skill_loader or SkillLoader()
        self.environment_runtime = environment_runtime or EnvironmentRuntime()
        self.reflection_dir = reflection_dir
        self.tools = self.environment_runtime.tool_defs + (extra_tools or [])
        self.max_turns = max_turns
        self._client: OpenAI | None = None
        self._episode_counter = 0
        self.system_prompt = self._build_system_prompt()

    def reload(self):
        """Refresh skills and rebuild the system prompt."""
        self.loader.reload()
        self.system_prompt = self._build_system_prompt()

    # -- High-level API -------------------------------------------------------

    def run(self, task: str) -> EpisodeTrace:
        """Execute one episode and return the trace."""
        trace = EpisodeTrace(task=task)
        messages: list[dict] = [{"role": "user", "content": task}]
        trace.messages = messages
        self._loop(messages, trace)
        return trace

    def reflect(self, trace: EpisodeTrace, outcome: float | None = None) -> dict:
        """Trigger the agent's Value phase at the end of an episode.

        Appends a reflection prompt to the existing conversation so the agent
        reflects with full context.  No tools — pure text.
        Returns the parsed reflection dict (also stored on trace.reflection).
        """
        messages = trace.messages
        objective = self._build_objective_value_inputs(trace, outcome)
        seed = {
            "outcome": objective["outcome"],
            "skills_loaded": trace.skills_loaded,
        }

        reflection = dict(seed)
        for item in _VALUE_STEP_ORDER:
            step_prompt = (
                f"{_REFLECTION_PROMPT}\n\n"
                "You must generate reflection step by step. "
                "Objective items are pre-filled and immutable.\n\n"
                f"Objective inputs (JSON):\n{json.dumps(objective, ensure_ascii=False, indent=2)}\n\n"
                f"Generate ONLY `{item}` now.\n"
                "Use objective evidence first; avoid subjective scoring without evidence.\n\n"
                f"Current partial reflection (JSON):\n{json.dumps(reflection, ensure_ascii=False, indent=2)}\n\n"
                f"{_VALUE_STEP_PROMPTS[item]}"
            )
            messages.append({"role": "user", "content": step_prompt})
            response = self._get_client().chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": self.system_prompt}] + messages,
                max_tokens=2000,
            )
            raw = response.choices[0].message.content or ""
            messages.append({"role": "assistant", "content": raw})
            piece = _parse_reflection_yaml(raw)
            if item in piece:
                reflection[item] = piece[item]
            elif isinstance(piece, dict) and len(piece) == 1:
                # Allow model to return a one-key block with minor key mismatch.
                only_key = next(iter(piece))
                reflection[item] = piece[only_key]

        reflection = normalize_reflection(reflection, trace_skills_loaded=trace.skills_loaded)

        trace.reflection = reflection
        self._save_reflection(reflection)
        return reflection

    def _build_objective_value_inputs(self, trace: EpisodeTrace, outcome: float | None) -> dict:
        """Build objective evidence bundle for step-wise Value reflection."""
        tool_calls = trace.tool_calls_log
        tool_error_count = sum(
            1 for x in tool_calls if str(x.get("result_preview", "")).startswith("Error:")
        )
        max_turns_reached = (trace.final_response or "").strip() == "(max turns reached)"

        outcome_source = "execution"
        score = 0.0
        success = False
        evidence = [
            f"tool_call_count={len(tool_calls)}",
            f"tool_error_count={tool_error_count}",
            f"max_turns_reached={max_turns_reached}",
        ]

        if outcome is not None:
            score = float(outcome)
            success = score >= 0.5
            outcome_source = "benchmark"
            evidence.insert(0, f"external_outcome_signal={score:.4f}")
        else:
            if "success" in (trace.final_response or "").lower():
                score = 1.0
                success = True
            elif tool_error_count == 0 and not max_turns_reached:
                score = 0.6
                success = True
            else:
                score = 0.2
                success = False

        return {
            "outcome": {
                "success": success,
                "score": score,
                "source": outcome_source,
                "evidence": evidence,
            },
            "execution_snapshot": {
                "final_response_preview": (trace.final_response or "")[:200],
                "tool_call_count": len(tool_calls),
                "tool_error_count": tool_error_count,
                "max_turns_reached": max_turns_reached,
            },
        }

    def _save_reflection(self, reflection: dict):
        """Persist reflection to disk if reflection_dir is configured."""
        if self.reflection_dir is None:
            return
        self._episode_counter += 1
        reflection["episode_id"] = self._episode_counter
        self.reflection_dir.mkdir(parents=True, exist_ok=True)
        out = self.reflection_dir / f"episode_{self._episode_counter:03d}.json"
        out.write_text(json.dumps(reflection, indent=2, ensure_ascii=False))
        print(f"  Reflection saved → {out.name}")

    def chat(self, history: list[dict]) -> str:
        """Run one turn of interactive REPL (no trace tracking)."""
        return self._loop(history)

    # -- Internals ------------------------------------------------------------

    def _get_client(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(
                api_key=os.getenv("OPENAI_API_KEY"),
                base_url=os.getenv("OPENAI_BASE_URL"),
            )
        return self._client

    def _build_system_prompt(self) -> str:
        soul_path = AGENT_DIR / "soul.md"
        soul_text = soul_path.read_text() if soul_path.exists() else ""
        return f"{soul_text}\n\nAvailable skills:\n{self.loader.get_descriptions()}"

    def _dispatch(self, name: str, arguments: dict) -> str:
        if name == "load_skill":
            try:
                return self.loader.get_content(arguments["name"])
            except Exception as e:
                return f"Error: {e}"
        return self.environment_runtime.dispatch(name, arguments)

    def _loop(
        self,
        messages: list[dict],
        trace: EpisodeTrace | None = None,
    ) -> str:
        """Core loop: call LLM, execute tools, repeat until done."""
        for _ in range(self.max_turns):
            response = self._get_client().chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": self.system_prompt}] + messages,
                tools=self.tools,
                max_tokens=8000,
            )
            choice = response.choices[0]
            msg = choice.message

            msg_dict: dict = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                msg_dict["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in msg.tool_calls
                ]
            messages.append(msg_dict)

            if choice.finish_reason != "tool_calls":
                if trace:
                    trace.final_response = msg.content or ""
                return msg.content or ""

            for tc in msg.tool_calls:
                fn_name = tc.function.name
                try:
                    fn_args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    fn_args = {}

                result = self._dispatch(fn_name, fn_args)
                print(f"  > {fn_name}: {str(result)[:200]}")

                if trace:
                    trace.tool_calls_log.append({
                        "tool": fn_name, "args": fn_args,
                        "result_preview": str(result)[:500],
                    })
                    if fn_name == "load_skill" and not result.startswith("Error"):
                        trace.skills_loaded.append(fn_args.get("name", ""))

                messages.append({"role": "tool", "tool_call_id": tc.id, "content": str(result)})

        return "(max turns reached)"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_reflection_yaml(raw: str) -> dict:
    yaml_match = re.search(r"```(?:yaml)?\s*\n(.*?)```", raw, re.DOTALL)
    yaml_text = yaml_match.group(1).strip() if yaml_match else raw.strip()
    try:
        import yaml
        parsed = yaml.safe_load(yaml_text)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    return {"raw_reflection": yaml_text}
