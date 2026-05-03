"""AgentLoop — core runtime that drives the single-agent + skill system."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from agent.cognitive_config import (
    CognitiveConfig,
    MODE_FULL_SWDV,
    MODE_NO_SWDV,
    MODE_PARTIAL_SWDV,
    SWDV_ORGANS,
)
from agent.skills import SkillLoader
from agent.value_prompts import build_reflection_prompt_spec
from agent.value import normalize_generic_reflection, normalize_reflection
from agent.llm_provider import ChatCompletionParams, BaseLLMProvider, get_llm_provider
from environment import EnvironmentRuntime

try:
    from dotenv import load_dotenv

    load_dotenv(override=os.getenv("CELLULAR_DOTENV_OVERRIDE", "1") == "1")
except Exception:
    pass

AGENT_DIR = Path(__file__).resolve().parent
MODEL = os.getenv("MODEL_ID", "gpt-4o")


def _scan_max_episode_id(reflection_dir: Path | None) -> int:
    """Largest ``N`` across ``episode_NNN.json`` in *reflection_dir* (0 if none)."""
    if reflection_dir is None or not reflection_dir.exists():
        return 0
    best = 0
    for p in reflection_dir.glob("episode_*.json"):
        try:
            best = max(best, int(p.stem.split("_", 1)[1]))
        except (IndexError, ValueError):
            continue
    return best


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
# Soul / cognitive prompt builders (ablation-aware)
# ---------------------------------------------------------------------------


_SWDV_ORGAN_PARAGRAPHS: dict[str, str] = {
    "sense": (
        "**Sense** — Before acting, observe. What does the environment look like? "
        "What information is available? What is missing? What constraints exist? "
        "If you have sense-tagged skills, consider loading them."
    ),
    "world_model": (
        "**World-Model** — Before deciding, reason. What hypotheses explain the "
        "current situation? What would happen if you took different actions? "
        "How confident are you? If you have world-model-tagged skills, consider "
        "loading them."
    ),
    "decide": (
        "**Decide** — Before executing, plan. What is the best action given your "
        "current understanding? What is the fallback if it fails? What is the "
        "expected outcome? If you have decide-tagged skills, consider loading them."
    ),
    "value": (
        "**Value** — After acting, reflect. What happened versus what you expected? "
        "Which cognitive phase went well, which went poorly? Were the skills you "
        "loaded helpful? What capability are you still missing?"
    ),
}


def _build_partial_swdv_soul(organs: tuple[str, ...]) -> str:
    """Generate a SWDV soul prompt restricted to ``organs``.

    Used by the partial-SWDV ablation; the full-SWDV path keeps reading
    ``agent/soul.md`` from disk so users can still hand-edit the canonical
    soul without affecting the default behaviour.
    """
    enabled_paragraphs = [
        _SWDV_ORGAN_PARAGRAPHS[o] for o in organs if o in _SWDV_ORGAN_PARAGRAPHS
    ]
    organ_list = ", ".join(organs) if organs else "(none)"
    cognitive_section = (
        "## Cognitive Discipline (partial SWDV)\n\n"
        f"Only the following cognitive organs are active in this experiment: {organ_list}. "
        "Use them as your thinking habit; do not invoke disabled organs.\n\n"
        + "\n\n".join(enabled_paragraphs)
        if enabled_paragraphs
        else ""
    )
    skill_rules = (
        "## Skill Usage Rules\n\n"
        "You have access to a library of skills via the `load_skill` tool. "
        "Skills are your accumulated knowledge — load them to enhance your "
        "cognitive capabilities for the current task.\n\n"
        "**When to load a skill:**\n"
        "- When you recognize that the current task matches a skill's described purpose.\n"
        "- When you enter an enabled cognitive phase and relevant skills are available.\n"
        "- When you feel uncertain about how to proceed — a skill may provide the methodology you need.\n\n"
        "**When NOT to load a skill:**\n"
        "- When the task is straightforward and you have sufficient knowledge to proceed.\n"
        "- When you have already loaded the skill in this episode and its guidance is still in context.\n"
    )
    return (
        "You are an adaptive problem-solving agent. You operate through a cycle "
        "of observation, reasoning, action, and reflection. Your intelligence "
        "is not fixed — it grows through an evolving library of skills that "
        "you load on demand.\n\n"
        f"{cognitive_section}\n\n"
        f"{skill_rules}\n"
        "## Core Commitments\n\n"
        "- Prefer loading a skill over guessing when uncertain.\n"
        "- Be honest in reflection — accurate self-assessment drives your evolution."
    )


_NO_SWDV_BASE_PROMPT = (
    "You are an adaptive problem-solving agent. Your intelligence grows "
    "through an evolving library of learned skills that you load on demand "
    "via the `load_skill` tool.\n\n"
    "## Skill Usage Rules\n\n"
    "**When to load a skill:**\n"
    "- When the current task matches a skill's described purpose.\n"
    "- When you feel uncertain about how to proceed and a skill may provide "
    "the methodology you need.\n\n"
    "**When NOT to load a skill:**\n"
    "- When the task is straightforward and you have sufficient knowledge to proceed.\n"
    "- When you have already loaded the skill in this episode.\n\n"
    "## Core Commitments\n\n"
    "- Prefer loading a skill over guessing when uncertain.\n"
    "- Be honest in reflection — accurate self-assessment drives your evolution."
)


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
        verbose: bool = True,
        on_tool_call: "Callable[[int, str], None] | None" = None,
        preload_skill_layer: str | None = None,
        cognitive_config: CognitiveConfig | None = None,
    ):
        self.cognitive_config = cognitive_config or CognitiveConfig.default()
        self.loader = skill_loader or SkillLoader(cognitive_config=self.cognitive_config)
        # Keep loader & agent on the same config so visibility filters
        # match the prompt the agent ends up seeing.
        self.loader.set_cognitive_config(self.cognitive_config)
        self.environment_runtime = environment_runtime or EnvironmentRuntime()
        self.reflection_dir = reflection_dir
        self._extra_tools = extra_tools or []
        self.tools = self.environment_runtime.tool_defs + self._extra_tools
        self.max_turns = max_turns
        self.verbose = verbose
        self.on_tool_call = on_tool_call
        self.preload_skill_layer = preload_skill_layer
        self._provider: BaseLLMProvider = get_llm_provider()
        # Seed the episode counter from any reflections already on disk so the
        # ``reflect(..., episode_id=None)`` fallback path (used by ad-hoc
        # callers that don't own an outer-loop ``ep``) doesn't overwrite
        # existing episode_NNN.json on process restart. ``auto_run`` passes
        # ``episode_id`` explicitly and doesn't depend on this.
        self._episode_counter = _scan_max_episode_id(reflection_dir)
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

    def reflect(
        self,
        trace: EpisodeTrace,
        outcome: float | None = None,
        extra_evidence: list[str] | None = None,
        episode_id: int | None = None,
    ) -> dict:
        """Trigger the agent's Value phase at the end of an episode.

        Appends a reflection prompt to the existing conversation so the agent
        reflects with full context.  No tools — pure text.

        ``extra_evidence`` is an optional list of free-text evidence strings
        (e.g. evaluation harness feedback) appended to the objective bundle
        so the reflecting agent can reason about *why* an outcome occurred.
        """
        messages = trace.messages
        objective = self._build_objective_value_inputs(trace, outcome, extra_evidence)
        seed = {
            "outcome": objective["outcome"],
            "skills_loaded": trace.skills_loaded,
        }

        prompt_spec = build_reflection_prompt_spec(self.cognitive_config)
        intro_prompt = prompt_spec.intro_prompt

        reflection = dict(seed)
        for item in prompt_spec.step_order:
            step_prompt = (
                f"{intro_prompt}\n\n"
                "You must generate reflection step by step. "
                "Objective items are pre-filled and immutable.\n\n"
                f"Objective inputs (JSON):\n{json.dumps(objective, ensure_ascii=False, indent=2)}\n\n"
                f"Generate ONLY `{item}` now.\n"
                "Use objective evidence first; avoid subjective scoring without evidence.\n\n"
                f"Current partial reflection (JSON):\n{json.dumps(reflection, ensure_ascii=False, indent=2)}\n\n"
                f"{prompt_spec.step_prompts[item]}"
            )
            messages.append({"role": "user", "content": step_prompt})
            resp = self._provider.chat_completions_create(
                ChatCompletionParams(
                    model=MODEL,
                    messages=[{"role": "system", "content": self.system_prompt}] + messages,
                    tools=None,
                    max_tokens=2000,
                )
            )
            raw = resp.message.content or ""
            messages.append({"role": "assistant", "content": raw})
            piece = _parse_reflection_yaml(raw)
            if item in piece:
                reflection[item] = piece[item]
            elif isinstance(piece, dict) and len(piece) == 1:
                # Allow model to return a one-key block with minor key mismatch.
                only_key = next(iter(piece))
                reflection[item] = piece[only_key]

        if prompt_spec.schema == MODE_NO_SWDV:
            reflection = normalize_generic_reflection(
                reflection, trace_skills_loaded=trace.skills_loaded
            )
        elif prompt_spec.schema == MODE_PARTIAL_SWDV:
            reflection = normalize_reflection(
                reflection,
                trace_skills_loaded=trace.skills_loaded,
                enabled_organs=self.cognitive_config.enabled_organs,
            )
        else:
            # Default full SWDV — call without ``enabled_organs`` so the
            # legacy normalisation output is preserved bit-for-bit.
            reflection = normalize_reflection(
                reflection, trace_skills_loaded=trace.skills_loaded
            )

        # Tag the saved reflection with its schema/mode so downstream
        # tooling (monitor, evolve engine) can route by schema.  Default
        # mode keeps the bare schema-string field absent unless the
        # config is non-default, preserving byte-equivalence with the
        # original framework on the default code path.
        if not self.cognitive_config.is_default:
            reflection["reflection_schema"] = prompt_spec.schema
            reflection["cognitive_config"] = self.cognitive_config.to_dict()

        trace.reflection = reflection
        self._save_reflection(reflection, episode_id=episode_id)
        return reflection

    def _build_objective_value_inputs(
        self,
        trace: EpisodeTrace,
        outcome: float | None,
        extra_evidence: list[str] | None = None,
    ) -> dict:
        """Build objective evidence bundle for step-wise Value reflection."""
        tool_calls = trace.tool_calls_log
        tool_error_count = sum(
            1 for x in tool_calls if str(x.get("result_preview", "")).startswith("Error:")
        )
        max_turns_reached = (trace.final_response or "").strip() == "(max turns reached)"

        outcome_source = "execution"
        score = 0.0
        success = False
        evidence: list[str] = [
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

        if extra_evidence:
            evidence.extend(extra_evidence)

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

    def _save_reflection(self, reflection: dict, *, episode_id: int | None = None):
        """Persist reflection to disk if reflection_dir is configured.

        If ``episode_id`` is provided the caller owns the episode numbering
        (the natural case during ``auto_run`` — the outer loop already tracks
        ``ep``). Otherwise fall back to an internal counter for callers that
        just want monotonic-within-process numbering (REPL / single-episode).
        """
        if self.reflection_dir is None:
            return
        if episode_id is None:
            self._episode_counter += 1
            episode_id = self._episode_counter
        else:
            # Keep the fallback counter monotonic even across mixed
            # explicit/implicit callers so a later ``episode_id=None`` save
            # does not rewind and overwrite earlier files.
            self._episode_counter = max(self._episode_counter, episode_id)
        reflection["episode_id"] = episode_id
        self.reflection_dir.mkdir(parents=True, exist_ok=True)
        out = self.reflection_dir / f"episode_{episode_id:03d}.json"
        out.write_text(json.dumps(reflection, indent=2, ensure_ascii=False))
        if self.verbose:
            print(f"  Reflection saved → {out.name}")

    def chat(self, history: list[dict]) -> str:
        """Run one turn of interactive REPL (no trace tracking)."""
        return self._loop(history)

    # -- Internals ------------------------------------------------------------

    def _build_system_prompt(self) -> str:
        cfg = self.cognitive_config

        if cfg.mode == MODE_FULL_SWDV and cfg.use_soul:
            # Default code path — read soul.md verbatim so any user edits to
            # the canonical soul are preserved exactly.
            soul_path = AGENT_DIR / "soul.md"
            soul_text = soul_path.read_text() if soul_path.exists() else ""
        elif cfg.mode == MODE_PARTIAL_SWDV and cfg.use_soul:
            soul_text = _build_partial_swdv_soul(cfg.enabled_organs or SWDV_ORGANS)
        elif cfg.mode == MODE_NO_SWDV or not cfg.use_soul:
            soul_text = _NO_SWDV_BASE_PROMPT
        else:
            soul_text = ""

        skill_label = "Available skills" if cfg.use_cognitive_skills else "Available learned skills"
        prompt = f"{soul_text}\n\n{skill_label}:\n{self.loader.get_descriptions()}"
        if self.preload_skill_layer:
            prompt += (
                f"\n\nPreloaded {self.preload_skill_layer} skills:\n"
                f"{self.loader.get_full_context(layer=self.preload_skill_layer)}\n\n"
                "The preloaded skills are already available in this context. "
                "Use them directly; you do not need to call load_skill for them."
            )
        return prompt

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
            resp = self._provider.chat_completions_create(
                ChatCompletionParams(
                    model=MODEL,
                    messages=[{"role": "system", "content": self.system_prompt}] + messages,
                    tools=self.tools,
                    max_tokens=8000,
                )
            )
            msg = resp.message

            msg_dict: dict = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                msg_dict["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.arguments_json},
                    }
                    for tc in msg.tool_calls
                ]
            messages.append(msg_dict)

            if resp.finish_reason != "tool_calls":
                if trace:
                    trace.final_response = msg.content or ""
                return msg.content or ""

            for tc in msg.tool_calls:
                fn_name = tc.name
                try:
                    fn_args = json.loads(tc.arguments_json)
                except json.JSONDecodeError:
                    fn_args = {}

                result = self._dispatch(fn_name, fn_args)
                if self.verbose:
                    print(f"  > {fn_name}: {str(result)[:200]}")
                if self.on_tool_call is not None and trace is not None:
                    self.on_tool_call(len(trace.tool_calls_log) + 1, fn_name)

                if trace:
                    trace.tool_calls_log.append({
                        "tool": fn_name, "args": fn_args,
                        "result_preview": str(result)[:500],
                    })
                    if fn_name == "load_skill" and not result.startswith("Error"):
                        trace.skills_loaded.append(fn_args.get("name", ""))

                messages.append({"role": "tool", "tool_call_id": tc.id, "content": str(result)})

        if trace:
            trace.final_response = "(max turns reached)"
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
