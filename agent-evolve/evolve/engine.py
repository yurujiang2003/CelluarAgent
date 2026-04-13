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

from agent.skills import SkillLoader, PROJECT_ROOT
from agent.llm_provider import ChatCompletionParams, BaseLLMProvider, get_llm_provider

load_dotenv(override=True)

MODEL = os.getenv("MODEL_ID", "gpt-4o")
EVOLVE_K = int(os.getenv("EVOLVE_K", "5"))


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
    ):
        self.loader = skill_loader
        self.reflection_dir = reflection_dir
        self.evolution_log = evolution_log
        self.k = k or EVOLVE_K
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

        system = (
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
        user = (
            "Full reflection schema payload (JSON):\n"
            f"{json.dumps(structured_context, ensure_ascii=False, indent=2)}\n\n"
            "Do not ignore any schema section unless it is empty.\n"
            "Propose exactly ONE change as a JSON object:\n"
            '{"action":"create|modify|delete|none",'
            '"skill_name":"...","phase":"...","reason":"...","content":"..."}\n'
            "Output ONLY the JSON."
        )

        raw = self._llm(system, user)
        return self._parse_proposal(raw)

    # =========================================================================
    # Apply / Revert
    # =========================================================================

    def apply(self, proposal: dict) -> dict | None:
        """Apply a proposal. Returns backup dict for revert, or None on failure."""
        action = proposal.get("action")
        name = proposal.get("skill_name", "")
        content = proposal.get("content", "")
        skill_dir = PROJECT_ROOT / "skills" / "learned" / name
        backup = {"action": action, "skill_name": name, "old_content": None}

        if action == "create":
            skill_dir.mkdir(parents=True, exist_ok=True)
            (skill_dir / "SKILL.md").write_text(content)
            print(f"  Created skill: {name}")

        elif action == "modify":
            path = skill_dir / "SKILL.md"
            if not path.exists():
                print(f"  Skill '{name}' not found for modification.")
                return None
            backup["old_content"] = path.read_text()
            path.write_text(content)
            print(f"  Modified skill: {name}")

        elif action == "delete":
            path = skill_dir / "SKILL.md"
            if not path.exists():
                print(f"  Skill '{name}' not found for deletion.")
                return None
            backup["old_content"] = path.read_text()
            shutil.rmtree(skill_dir)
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
        skill_dir = PROJECT_ROOT / "skills" / "learned" / name

        if action == "create" and skill_dir.exists():
            shutil.rmtree(skill_dir)
        elif action in ("modify", "delete") and backup["old_content"] is not None:
            skill_dir.mkdir(parents=True, exist_ok=True)
            (skill_dir / "SKILL.md").write_text(backup["old_content"])

        self._log(proposal, "reverted", evaluation=evaluation)
        self.loader.reload()
        print(f"  Reverted: {action} '{name}'")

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
        agent = AgentLoop(skill_loader=self.loader)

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

        return {
            "schema_version": "value-reflection-v2-structured",
            "episodes_count": len(refs),
            "reflections": reflections_structured,
            "skills_inventory": inventory,
        }

    @staticmethod
    def _parse_proposal(raw: str) -> dict | None:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            print("  Could not parse proposal JSON.")
            return None
        try:
            proposal = json.loads(m.group())
        except json.JSONDecodeError:
            print("  Invalid JSON in proposal.")
            return None
        if proposal.get("action") == "none":
            print("  Evolution engine: no change warranted.")
            return None
        print(f"  Proposal: {proposal.get('action')} '{proposal.get('skill_name')}' "
              f"[{proposal.get('phase')}] — {proposal.get('reason','')[:100]}")
        return proposal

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
