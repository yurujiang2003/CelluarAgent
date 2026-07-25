"""EvolveEngine — Propose / Apply / Test cycle over the skill library.

Reads agent-produced reflection JSON files from a configured directory,
proposes skill mutations, applies them, and tests whether they help.
"""
from __future__ import annotations

import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from agent.cognitive_config import (
    CognitiveConfig,
    MODE_FULL_SWDV,
    MODE_NO_SWDV,
    MODE_PARTIAL_SWDV,
    SWDV_ORGANS,
)
from agent.skills import SkillLoader
from agent.llm_provider import ChatCompletionParams, BaseLLMProvider, get_llm_provider

load_dotenv(override=os.getenv("CELLULAR_DOTENV_OVERRIDE", "1") == "1")

MODEL = os.getenv("MODEL_ID", "gpt-4o")
EVOLVE_K = int(os.getenv("EVOLVE_K", "5"))

# Opt-in debug toggle for the propose() step. Default: OFF (no extra output,
# no extra files). Enable by setting EVOLVE_DEBUG_PROPOSAL=1 (or true/yes/on)
# to persist the raw LLM proposal output under
# ``<evolution_log.parent>/proposals_raw/<ts>_<status>.txt`` and print a
# head/tail preview on parse failures. Useful for diagnosing recurring
# "Invalid JSON in proposal." / "Could not parse proposal JSON." regressions.
_DEBUG_PROPOSAL_TRUTHY = {"1", "true", "yes", "on"}


def _is_debug_proposal_enabled() -> bool:
    return os.getenv("EVOLVE_DEBUG_PROPOSAL", "").strip().lower() in _DEBUG_PROPOSAL_TRUTHY


# ---------------------------------------------------------------------------
# Proposal prompt builders (ablation-aware)
# ---------------------------------------------------------------------------


def _full_swdv_propose_system() -> str:
    """Default-mode system prompt — kept verbatim with the original engine."""
    return (
        "You are the evolution engine of a self-evolving agent.\n"
        "Analyze recent reflections and propose exactly ONE change to the "
        "learned skill library.\n\n"
        "Rules:\n"
        "- Only change learned skills, not cognitive skills.\n"
        "- Actions: create | modify | delete | none.\n"
        "- Each skill needs a SWDV phase tag.\n"
        "- For create/modify, provide the FULL SKILL.md content.\n"
        "- Treat reflections as evidence objects, not narrative notes.\n"
        "- Use uncertainty/reflection_quality/confidence as reliability signals.\n"
        "- Consume the full schema fields directly from JSON input.\n"
        '- If no change is needed respond with: {"action": "none"}\n\n'
        "SKILL.md format (MUST follow exactly):\n"
        "  The YAML frontmatter between --- delimiters MUST contain ONLY these fields:\n"
        "    name: <short-kebab-case-name>\n"
        "    description: <ONE sentence, max 120 chars — this is shown in the agent's system prompt>\n"
        "    phase: <sense|world_model|decide|value>\n"
        "  Do NOT put checklist, heuristics, examples, or any other fields in frontmatter.\n"
        "  ALL actionable content (methodology, checklists, heuristics, examples) goes in\n"
        "  the markdown body AFTER the closing ---. The agent loads the body via load_skill;\n"
        "  frontmatter fields other than name/description/phase are never seen by the agent.\n"
        "  Keep the body concise: aim for 40-80 lines of focused, actionable guidance.\n"
    )


def _partial_swdv_propose_system(organs: tuple[str, ...]) -> str:
    enum = "|".join(organs) if organs else "value"
    organ_list = ", ".join(organs) or "(none)"
    return (
        "You are the evolution engine of a self-evolving agent.\n"
        "Analyze recent reflections and propose exactly ONE change to the "
        "learned skill library.\n\n"
        "Ablation note (partial SWDV): only the following cognitive organs are "
        f"enabled in this experiment: {organ_list}. You may only create/modify "
        "skills for these phases. Do NOT propose skills for disabled phases.\n\n"
        "Rules:\n"
        "- Only change learned skills, not cognitive skills.\n"
        "- Actions: create | modify | delete | none.\n"
        f"- Each skill needs a phase tag from this restricted enum: {enum}.\n"
        "- For create/modify, provide the FULL SKILL.md content.\n"
        "- Treat reflections as evidence objects, not narrative notes.\n"
        "- Use uncertainty/reflection_quality/confidence as reliability signals.\n"
        "- If reflections attribute gaps to a disabled phase, treat them as unavailable mechanisms.\n"
        '- If no change is needed respond with: {"action": "none"}\n\n'
        "SKILL.md format (MUST follow exactly):\n"
        "  YAML frontmatter between --- delimiters MUST contain ONLY:\n"
        "    name: <short-kebab-case-name>\n"
        "    description: <ONE sentence, max 120 chars>\n"
        f"    phase: <{enum}>\n"
        "  All actionable content goes in the markdown body after the closing ---.\n"
        "  Keep the body concise (40-80 lines).\n"
    )


def _no_swdv_propose_system() -> str:
    return (
        "You are the evolution engine of a self-evolving agent.\n"
        "Analyze recent reflections and propose exactly ONE change to the "
        "learned skill library.\n\n"
        "Ablation note (no SWDV): this experiment removes the SWDV cognitive "
        "framework. Reflections do NOT contain swdv_attribution / capability_gap "
        "/ counterfactual; they contain failure_analysis and "
        "improvement_hypothesis instead. Skills carry no phase tag.\n\n"
        "Rules:\n"
        "- Only change learned skills.\n"
        "- Actions: create | modify | delete | none.\n"
        "- Skills do NOT need a phase tag.\n"
        "- For create/modify, provide the FULL SKILL.md content.\n"
        "- Use uncertainty/reflection_quality/confidence as reliability signals.\n"
        "- Use failure_analysis + improvement_hypothesis from each reflection as primary evidence.\n"
        '- If no change is needed respond with: {"action": "none"}\n\n'
        "SKILL.md format (MUST follow exactly):\n"
        "  YAML frontmatter between --- delimiters MUST contain ONLY:\n"
        "    name: <short-kebab-case-name>\n"
        "    description: <ONE sentence, max 120 chars>\n"
        "  Do NOT include a phase field.\n"
        "  All actionable content goes in the markdown body after the closing ---.\n"
        "  Keep the body concise (40-80 lines).\n"
    )


def _propose_user_prompt(structured_context: dict, config: CognitiveConfig) -> str:
    json_payload = json.dumps(structured_context, ensure_ascii=False, indent=2)
    if config.mode == MODE_NO_SWDV:
        proposal_schema = (
            '{"action":"create|modify|delete|none",'
            '"skill_name":"...","reason":"...","content":"..."}'
        )
        schema_note = (
            "Reflections in this run use the no-SWDV schema "
            "(failure_analysis + improvement_hypothesis)."
        )
    elif config.mode == MODE_PARTIAL_SWDV:
        organs = "|".join(config.enabled_organs) if config.enabled_organs else "value"
        proposal_schema = (
            '{"action":"create|modify|delete|none",'
            f'"skill_name":"...","phase":"{organs}","reason":"...","content":"..."}}'
        )
        schema_note = (
            "Reflections in this run use the partial-SWDV schema; "
            f"swdv_attribution only contains the enabled organs ({organs})."
        )
    else:
        proposal_schema = (
            '{"action":"create|modify|delete|none",'
            '"skill_name":"...","phase":"...","reason":"...","content":"..."}'
        )
        schema_note = "Reflections in this run use the full SWDV schema."

    return (
        "Full reflection schema payload (JSON):\n"
        f"{json_payload}\n\n"
        f"{schema_note}\n"
        "Do not ignore any schema section unless it is empty.\n"
        "Propose exactly ONE change as a JSON object:\n"
        f"{proposal_schema}\n"
        "Output ONLY the JSON."
    )


_PHASE_FRONTMATTER_RE = re.compile(r"^phase\s*:\s*(.+)$", re.MULTILINE)


def _strip_phase_from_frontmatter(content: str) -> str:
    """Drop any ``phase: ...`` line from the YAML frontmatter.

    Used by the no-SWDV ablation: even if the model emits a phase line by
    accident, we want learned skills to look phase-less on disk.
    """
    match = re.match(r"^---\n(.*?)\n---\n(.*)", content, re.DOTALL)
    if not match:
        return content
    front = match.group(1)
    body = match.group(2)
    front_no_phase = "\n".join(
        line for line in front.splitlines() if not line.strip().lower().startswith("phase:")
    )
    return f"---\n{front_no_phase}\n---\n{body}"


def _coerce_phase_in_frontmatter(content: str, allowed: tuple[str, ...]) -> str:
    """Force the ``phase`` line into ``allowed`` (used by partial SWDV).

    If the frontmatter lacks a ``phase`` line we leave it alone — the
    evolve engine will surface it via :meth:`EvolveEngine.apply`.
    """
    if not allowed:
        return content
    match = re.match(r"^---\n(.*?)\n---\n(.*)", content, re.DOTALL)
    if not match:
        return content
    front = match.group(1)
    body = match.group(2)

    new_lines: list[str] = []
    for line in front.splitlines():
        m = re.match(r"^(phase\s*:\s*)(.+)$", line)
        if not m:
            new_lines.append(line)
            continue
        current = m.group(2).strip().strip('"').strip("'").lower()
        if current in allowed:
            new_lines.append(line)
        else:
            new_lines.append(f"phase: {allowed[0]}")
    return f"---\n" + "\n".join(new_lines) + f"\n---\n{body}"


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class EvolveEngine:
    """Reads reflections, proposes skill mutations, applies and tests them.

    All file paths are injected at init — the engine owns no storage locations.
    """

    def __init__(
        self,
        skill_loader: SkillLoader,
        reflection_dir: Path,
        evolution_log: Path,
        k: int | None = None,
        cognitive_config: CognitiveConfig | None = None,
    ):
        self.loader = skill_loader
        self.reflection_dir = reflection_dir
        self.evolution_log = evolution_log
        self.k = k or EVOLVE_K
        self.cognitive_config = cognitive_config or CognitiveConfig.default()
        self._provider: BaseLLMProvider = get_llm_provider()

    # -- LLM helper -----------------------------------------------------------

    def _llm(self, system: str, user: str) -> str:
        resp = self._provider.chat_completions_create(
            ChatCompletionParams(
                model=MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                tools=None,
                max_tokens=4000,
            )
        )
        return resp.message.content or ""

    # =========================================================================
    # Propose
    # =========================================================================

    def propose(self, reflections: list[dict] | None = None) -> dict | None:
        """Analyze recent reflections and propose exactly ONE skill change."""
        refs = reflections or self._load_recent_reflections()
        if not refs:
            print("  No reflections available — skipping proposal.")
            return None

        structured_context = self._build_proposal_context(refs)

        cfg = self.cognitive_config
        if cfg.mode == MODE_NO_SWDV:
            system = _no_swdv_propose_system()
        elif cfg.mode == MODE_PARTIAL_SWDV:
            system = _partial_swdv_propose_system(cfg.enabled_organs or SWDV_ORGANS)
        else:
            system = _full_swdv_propose_system()
        user = _propose_user_prompt(structured_context, cfg)

        raw = self._llm(system, user)
        proposal, reason = self._parse_proposal_with_reason(raw)
        if _is_debug_proposal_enabled():
            self._save_raw_proposal(raw, status=reason)
        return proposal

    # =========================================================================
    # Apply / Revert
    # =========================================================================

    def apply(self, proposal: dict) -> dict | None:
        """Apply a proposal. Returns backup dict for revert, or None on failure."""
        action = proposal.get("action")
        name = proposal.get("skill_name", "")
        content = proposal.get("content", "")
        backup: dict = {
            "action": action,
            "skill_name": name,
            "skill_md_path": None,
            "old_content": None,
        }

        cfg = self.cognitive_config

        # Safety: the SWDV cognitive scaffold is FIXED. The propose prompt
        # forbids editing cognitive skills, but a misbehaving proposal can
        # still target one by name (e.g. "value"), which ``_resolve_skill_path``
        # would happily map to ``skills/cognitive/value/SKILL.md``. Refuse any
        # modify/delete that resolves to a non-learned skill so the scaffold
        # stays frozen — a core invariant of the framework.
        if action in ("modify", "delete"):
            registered = self.loader.skills.get(name)
            if registered is not None and registered.get("layer") != "learned":
                print(
                    f"  Refusing to {action} non-learned skill {name!r} "
                    f"(layer={registered.get('layer')}); cognitive scaffold is frozen."
                )
                self._log(proposal, f"skipped_non_learned_{action}")
                return None

        if action in ("create", "modify"):
            if cfg.mode == MODE_NO_SWDV:
                content = _strip_phase_from_frontmatter(content)
            elif cfg.mode == MODE_PARTIAL_SWDV and cfg.enabled_organs:
                content = _coerce_phase_in_frontmatter(content, cfg.enabled_organs)

        if action == "create":
            # ``create`` keeps the legacy behaviour: the top-level
            # ``skill_name`` field doubles as the directory name. The loader
            # may later re-key this skill under the frontmatter ``name:`` if
            # the two disagree — ``modify``/``delete`` below handle that.
            skill_dir = self.loader.skills_dir / "learned" / name
            skill_dir.mkdir(parents=True, exist_ok=True)
            path = skill_dir / "SKILL.md"
            path.write_text(content)
            backup["skill_md_path"] = str(path)
            print(f"  Created skill: {name}")

        elif action == "modify":
            path = self._resolve_skill_path(name)
            if path is None or not path.exists():
                print(f"  Skill '{name}' not found for modification.")
                return None
            backup["skill_md_path"] = str(path)
            backup["old_content"] = path.read_text()
            path.write_text(content)
            print(f"  Modified skill: {name}")

        elif action == "delete":
            path = self._resolve_skill_path(name)
            if path is None or not path.exists():
                print(f"  Skill '{name}' not found for deletion.")
                return None
            backup["skill_md_path"] = str(path)
            backup["old_content"] = path.read_text()
            shutil.rmtree(path.parent)
            print(f"  Deleted skill: {name}")
        else:
            return None

        self._log(proposal, "applied")
        self.loader.reload()
        return backup

    def revert(self, proposal: dict, backup: dict, evaluation: dict | None = None):
        """Undo a previously applied proposal."""
        action = backup["action"]
        name = backup["skill_name"]

        # Prefer the exact path recorded at apply-time. Legacy backups
        # (written before the skill_md_path fix) fall back to the naive
        # guess so in-flight cycles still roll back cleanly.
        path_str = backup.get("skill_md_path")
        if path_str:
            path = Path(path_str)
        else:
            path = self.loader.skills_dir / "learned" / name / "SKILL.md"

        if action == "create" and path.parent.exists():
            shutil.rmtree(path.parent)
        elif action in ("modify", "delete") and backup.get("old_content") is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(backup["old_content"])

        self._log(proposal, "reverted", evaluation=evaluation)
        self.loader.reload()
        print(f"  Reverted: {action} '{name}'")

    def _resolve_skill_path(self, name: str) -> Path | None:
        """Locate the SKILL.md file for a skill named ``name``.

        The loader registers each skill under the frontmatter ``name:``
        value (falling back to the directory name). That key can differ
        from the original ``skill_name`` the proposer used at create time
        — e.g. Qwen sometimes emits ``enforce_word_count_increment`` in
        the top-level JSON but ``name: enforce-word-count-increment`` in
        the embedded SKILL.md frontmatter. After reload() the loader sees
        the hyphenated version; the next proposal correctly references it
        as ``enforce-word-count-increment``, so we must follow the
        loader's recorded path rather than re-deriving ``learned/<name>/``.

        Returns the loader's registered path when available, otherwise
        the naive ``learned/<name>/SKILL.md`` guess (preserving legacy
        behaviour for skills created outside this flow or before the
        loader has reloaded).
        """
        registered = self.loader.skills.get(name)
        if registered is not None:
            path_str = registered.get("path")
            if path_str:
                return Path(path_str)
        return self.loader.skills_dir / "learned" / name / "SKILL.md"

    # =========================================================================
    # Test
    # =========================================================================

    def test(
        self,
        proposal: dict,
        backup: dict,
        validation_tasks: list[str] | None = None,
        baseline_scores: list[float] | None = None,
        score_fn=None,
    ) -> str:
        """Returns 'kept' | 'reverted' | 'probation'."""
        if not validation_tasks:
            print("  No validation tasks — proposal enters probation.")
            self._log(proposal, "probation", evaluation={"mode": "probation"})
            return "probation"

        from agent.loop import AgentLoop
        agent = AgentLoop(
            skill_loader=self.loader,
            cognitive_config=self.cognitive_config,
        )

        if score_fn is None:
            def score_fn(trace):
                return 1.0 if "success" in trace.final_response.lower() else 0.0

        per_task = []
        new_scores: list[float] = []
        for task in validation_tasks:
            trace = agent.run(task)
            score = float(score_fn(trace))
            new_scores.append(score)

            tool_error_count = sum(
                1
                for x in trace.tool_calls_log
                if str(x.get("result_preview", "")).startswith("Error:")
            )
            per_task.append(
                {
                    "task": task,
                    "success": bool(score >= 1.0),
                    "tool_call_count": len(trace.tool_calls_log),
                    "tool_error_count": tool_error_count,
                    "final_response_preview": (trace.final_response or "")[:200],
                    "max_turns_reached": (trace.final_response or "").strip() == "(max turns reached)",
                }
            )

        new_avg = sum(new_scores) / len(new_scores)
        baseline_avg = sum(baseline_scores) / len(baseline_scores) if baseline_scores else 0.0

        print(f"  Test — baseline: {baseline_avg:.3f}, new: {new_avg:.3f}")

        evaluation = {
            "mode": "validation",
            "benchmark_accuracy": new_avg,
            "baseline_avg": baseline_avg if baseline_scores else None,
            "num_tasks": len(validation_tasks),
            "per_task": per_task,
            "metrics_guardrail_summary": {
                "max_tool_error_count": max((x["tool_error_count"] for x in per_task), default=0),
                "max_turns_reached_count": sum(1 for x in per_task if x["max_turns_reached"]),
            },
        }

        if new_avg > baseline_avg:
            self._log(
                proposal,
                f"kept ({baseline_avg:.3f}→{new_avg:.3f})",
                evaluation=evaluation,
            )
            print(f"  KEPT (+{new_avg - baseline_avg:.3f})")
            return "kept"

        self.revert(proposal, backup, evaluation=evaluation)
        return "reverted"

    # =========================================================================
    # Full cycle
    # =========================================================================

    def cycle(self, **test_kwargs) -> dict:
        """Run one Propose → Apply → Test cycle."""
        proposal = self.propose()
        if proposal is None:
            return {"proposal": None, "result": "no_proposal"}

        backup = self.apply(proposal)
        if backup is None:
            return {"proposal": proposal, "result": "apply_failed"}

        result = self.test(proposal, backup, **test_kwargs)
        return {"proposal": proposal, "result": result}

    # =========================================================================
    # Private helpers
    # =========================================================================

    def _load_recent_reflections(self) -> list[dict]:
        self.reflection_dir.mkdir(parents=True, exist_ok=True)
        files = sorted(self.reflection_dir.glob("episode_*.json"))
        recent = files[-self.k:] if len(files) >= self.k else files
        out = []
        for f in recent:
            try:
                out.append(json.loads(f.read_text()))
            except Exception:
                continue
        return out

    @staticmethod
    def _format_reflections(refs: list[dict]) -> str:
        parts = []
        for r in refs:
            attr = r.get("swdv_attribution", {})
            outcome = r.get("outcome", {})
            if isinstance(outcome, dict):
                outcome_score = outcome.get("score", "?")
                outcome_success = outcome.get("success", "?")
                outcome_source = outcome.get("source", "?")
            else:
                outcome_score = outcome
                outcome_success = "?"
                outcome_source = r.get("outcome_source", "?")

            def _phase_line(phase: str) -> str:
                phase_data = attr.get(phase, {})
                if isinstance(phase_data, dict):
                    status = phase_data.get("status", "n/a")
                    evidence = phase_data.get("evidence", [])
                    first_evidence = evidence[0] if isinstance(evidence, list) and evidence else "n/a"
                    return f"{status} | {first_evidence}"
                return str(phase_data)

            skill_effects = r.get("skill_effects", {})
            if isinstance(skill_effects, dict):
                ratings = skill_effects.get("ratings", [])
                helpful = r.get("skills_helpful", [])
                unhelpful = r.get("skills_unhelpful", [])
                misused = r.get("skill_misused", [])
                skill_reasoning = skill_effects.get("reasoning", "")
            else:
                ratings = []
                helpful = r.get("skills_helpful", [])
                unhelpful = r.get("skills_unhelpful", [])
                misused = []
                skill_reasoning = ""

            gap = r.get("capability_gap")
            if isinstance(gap, dict):
                gap_desc = gap.get("description", "")
                gap_type = gap.get("gap_type", "uncertain")
                gap_phase = gap.get("phase", "value")
                gap_conf = gap.get("confidence", 0.0)
                gap_reasoning = gap.get("reasoning", "")
                gap_text = f"{gap_desc} ({gap_type}, phase={gap_phase}, conf={gap_conf}) | {gap_reasoning}"
            else:
                gap_text = str(gap)

            parts.append(
                f"Episode {r.get('episode_id','?')} "
                f"(success={outcome_success}, score={outcome_score}, source={outcome_source}):\n"
                f"  S: {_phase_line('sense')}\n"
                f"  W: {_phase_line('world_model')}\n"
                f"  D: {_phase_line('decide')}\n"
                f"  V: {_phase_line('value')}\n"
                f"  helpful: {helpful}\n"
                f"  unhelpful: {unhelpful}\n"
                f"  misused: {misused}\n"
                f"  ratings: {ratings}\n"
                f"  skill_reasoning: {skill_reasoning}\n"
                f"  gap: {gap_text}"
            )
        return "\n\n".join(parts)

    def _format_inventory(self) -> str:
        lines = []
        for name, s in self.loader.skills.items():
            phase = s["meta"].get("phase", "?")
            desc = s["meta"].get("description", "")[:80]
            lines.append(f"  - {name} [{s['layer']}, {phase}]: {desc}")
        return "\n".join(lines) or "(empty)"

    def _build_proposal_context(self, refs: list[dict]) -> dict:
        """Build structured full-context payload for propose stage."""
        inventory = []
        for name, s in self.loader.skills.items():
            inventory.append(
                {
                    "name": name,
                    "layer": s.get("layer"),
                    "phase": s.get("meta", {}).get("phase"),
                    "description": s.get("meta", {}).get("description", ""),
                    "path": s.get("path", ""),
                }
            )

        # Keep all normalized fields and add a light episode-level index.
        reflections_structured = []
        for r in refs:
            reflections_structured.append(
                {
                    "episode_id": r.get("episode_id"),
                    "task_type": r.get("task_type"),
                    "task_summary": r.get("task_summary"),
                    "reflection": r,  # full object, including all nested items/reasoning/evidence
                }
            )

        cfg = self.cognitive_config
        if cfg.mode == MODE_NO_SWDV:
            schema_version = "value-reflection-no-swdv-v1"
        elif cfg.mode == MODE_PARTIAL_SWDV:
            schema_version = "value-reflection-partial-swdv-v1"
        else:
            schema_version = "value-reflection-v2-structured"

        payload: dict = {
            "schema_version": schema_version,
            "episodes_count": len(refs),
            "reflections": reflections_structured,
            "skills_inventory": inventory,
        }
        if not cfg.is_default:
            payload["cognitive_config"] = cfg.to_dict()
        return payload

    @staticmethod
    def _parse_proposal(raw: str) -> dict | None:
        """Backwards-compatible wrapper — returns only the parsed proposal."""
        proposal, _reason = EvolveEngine._parse_proposal_with_reason(raw)
        return proposal

    @staticmethod
    def _parse_proposal_with_reason(raw: str) -> tuple[dict | None, str]:
        """Parse the raw LLM proposal and report which branch it landed in.

        Reason codes (aligned with the printed messages):
          - "no_braces"    : output has no ``{...}`` span at all.
          - "invalid_json" : span exists but ``json.loads`` failed.
          - "action_none"  : valid JSON with ``action == "none"`` — the
                             engine legitimately voted for no change.
          - "ok"           : valid proposal, returned for apply/test.
        """
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            print("  Could not parse proposal JSON.")
            return None, "no_braces"
        try:
            proposal = json.loads(m.group())
        except json.JSONDecodeError:
            print("  Invalid JSON in proposal.")
            return None, "invalid_json"
        if proposal.get("action") == "none":
            print("  Evolution engine: no change warranted.")
            return None, "action_none"
        print(f"  Proposal: {proposal.get('action')} '{proposal.get('skill_name')}' "
              f"[{proposal.get('phase')}] — {proposal.get('reason','')[:100]}")
        return proposal, "ok"

    def _save_raw_proposal(self, raw: str, *, status: str) -> None:
        """Persist the raw LLM proposal output (opt-in via EVOLVE_DEBUG_PROPOSAL).

        Called only from ``propose()`` and only when the debug switch is on;
        in the default configuration this function is never invoked and
        leaves no artifacts on disk.
        """
        dest_dir = self.evolution_log.parent / "proposals_raw"
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:  # pragma: no cover — disk errors
            print(f"  [debug] failed to create {dest_dir}: {exc}")
            return

        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        path = dest_dir / f"{ts}_{status}.txt"
        header = (
            f"# evolution proposal raw LLM output\n"
            f"# timestamp: {datetime.now().isoformat()}\n"
            f"# status: {status}\n"
            f"# raw_length: {len(raw)}\n"
            f"# ----- RAW BELOW -----\n"
        )
        try:
            path.write_text(header + raw, encoding="utf-8")
        except Exception as exc:  # pragma: no cover — disk errors
            print(f"  [debug] failed to save raw proposal: {exc}")
            return

        print(f"  [debug] raw proposal saved to {path}")
        if status in ("invalid_json", "no_braces"):
            head = raw[:400].replace("\n", "\\n")
            print(f"  [debug] raw head (≤400ch): {head}")
            if len(raw) > 400:
                tail = raw[-400:].replace("\n", "\\n")
                print(f"  [debug] raw tail (≤400ch): {tail}")

    def _log(self, proposal: dict, status: str, evaluation: dict | None = None):
        self.evolution_log.parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        entry = (
            f"\n---\n"
            f"timestamp: {ts}\n"
            f"action: {proposal.get('action','?')}\n"
            f"skill_name: {proposal.get('skill_name','?')}\n"
            f"phase: {proposal.get('phase','?')}\n"
            f"status: {status}\n"
            f"reason: {proposal.get('reason','n/a')}\n"
        )

        if evaluation is not None:
            entry += f"evaluation: {json.dumps(evaluation, ensure_ascii=False)}\n"
        else:
            entry += "evaluation: null\n"

        entry += "---\n"
        with open(self.evolution_log, "a") as f:
            f.write(entry)
