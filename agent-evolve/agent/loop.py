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
from agent.tool_library import TOOL_DEFS
from agent.tools import run_bash, run_read, run_write, run_edit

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
The episode is now complete. Enter your Value phase.

Review the full conversation above — everything you observed, reasoned, decided, \
and executed — and produce a structured reflection.

For each SWDV dimension, assess what went well and what went poorly:
- **Sense**: Did you perceive the environment accurately? Did you miss information?
- **World-Model**: Were your hypotheses correct? Did you update when evidence changed?
- **Decide**: Were your action choices effective? Did fallback plans work?
- **Value**: Was your previous reflection (if any) accurate?

Also assess which skills you loaded, which helped, and what capability gap remains.

Output ONLY a YAML block in this exact format (no other text):

```yaml
outcome: <0.0-1.0>
outcome_source: <external | execution | self_assessed>

swdv_attribution:
  sense: "<what went well/poorly in observation>"
  world_model: "<what went well/poorly in reasoning>"
  decide: "<what went well/poorly in action selection>"
  value: <null or assessment of previous reflection accuracy>

skills_loaded: [<list of skill names loaded>]
skills_helpful: [<subset that contributed positively>]
skills_unhelpful: [<subset that did not help or hurt>]

capability_gap: "<specific missing ability, or null>"
capability_gap_phase: <sense | world_model | decide | value | null>
```"""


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
        reflection_dir: Path | None = None,
        extra_tools: list[dict] | None = None,
        max_turns: int = 50,
    ):
        self.loader = skill_loader or SkillLoader()
        self.reflection_dir = reflection_dir
        self.tools = TOOL_DEFS + (extra_tools or [])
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
        prompt = _REFLECTION_PROMPT
        if outcome is not None:
            prompt += f"\n\nExternal outcome signal: {outcome}"

        messages.append({"role": "user", "content": prompt})

        response = self._get_client().chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": self.system_prompt}] + messages,
            max_tokens=2000,
        )
        raw = response.choices[0].message.content or ""
        messages.append({"role": "assistant", "content": raw})

        reflection = _parse_reflection_yaml(raw)
        if outcome is not None and "outcome" not in reflection:
            reflection["outcome"] = outcome
        reflection.setdefault("skills_loaded", trace.skills_loaded)

        trace.reflection = reflection
        self._save_reflection(reflection)
        return reflection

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
        handlers = {
            "load_skill": lambda **kw: self.loader.get_content(kw["name"]),
            "bash":       lambda **kw: run_bash(kw["command"]),
            "read_file":  lambda **kw: run_read(kw["path"], kw.get("limit")),
            "write_file": lambda **kw: run_write(kw["path"], kw["content"]),
            "edit_file":  lambda **kw: run_edit(kw["path"], kw["old_text"], kw["new_text"]),
        }
        handler = handlers.get(name)
        if not handler:
            return f"Error: Unknown tool '{name}'"
        try:
            return handler(**arguments)
        except Exception as e:
            return f"Error: {e}"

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
