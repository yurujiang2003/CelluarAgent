#!/usr/bin/env python3
"""Tests for the cognitive ablation framework.

Two invariants drive every test:

1. ``CognitiveConfig.default()`` reproduces the original framework
   behaviour bit-for-bit (same prompts, same reflection schema, same
   evolve proposal text, same skill visibility).
2. The two ablation modes (``no_swdv`` and ``swdv_partial``) only
   affect the four documented surfaces — agent prompt, reflection
   schema, evolve proposal prompt, and skill visibility — without
   leaking into any other layer.

The tests do NOT call any real LLM.  They probe the building blocks
directly (prompt builders, normalisers, loader filters, engine apply
logic) and patch ``get_llm_provider`` for the few end-to-end checks
where a complete reflection pipeline is needed.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("MODEL_ID", "mock-model")
os.environ.setdefault("LLM_PROVIDER", "openai")
os.environ.setdefault("OPENAI_API_KEY", "sk-test-fake")

from agent.cognitive_config import (  # noqa: E402  (sys.path tweaked above)
    ALLOWED_MODES,
    MODE_FULL_SWDV,
    MODE_NO_SWDV,
    MODE_PARTIAL_SWDV,
    SWDV_ORGANS,
    CognitiveConfig,
)
from agent.skills import SkillLoader  # noqa: E402
from agent.value import (  # noqa: E402
    normalize_generic_reflection,
    normalize_reflection,
)
from agent.value_prompts import (  # noqa: E402
    REFLECTION_PROMPT,
    VALUE_STEP_ORDER,
    VALUE_STEP_PROMPTS,
    build_reflection_prompt_spec,
)
from evolve.engine import (  # noqa: E402
    EvolveEngine,
    _coerce_phase_in_frontmatter,
    _full_swdv_propose_system,
    _no_swdv_propose_system,
    _partial_swdv_propose_system,
    _strip_phase_from_frontmatter,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_skill(skills_root: Path, layer: str, name: str, *, phase: str | None,
                 description: str = "test skill") -> Path:
    skill_dir = skills_root / layer / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    front_lines = [f"name: {name}", f"description: {description}"]
    if phase:
        front_lines.append(f"phase: {phase}")
    body = "Body for {} skill {}.".format(layer, name)
    text = "---\n" + "\n".join(front_lines) + "\n---\n" + body + "\n"
    skill_path = skill_dir / "SKILL.md"
    skill_path.write_text(text)
    return skill_path


def _make_skills_dir(tmp: Path) -> Path:
    """Create a fixture skills tree exercising every layer / phase combo."""
    root = tmp / "skills"
    _write_skill(root, "learned", "sense-skill", phase="sense")
    _write_skill(root, "learned", "world-model-skill", phase="world_model")
    _write_skill(root, "learned", "decide-skill", phase="decide")
    _write_skill(root, "learned", "value-skill", phase="value")
    _write_skill(root, "learned", "untagged-skill", phase=None)
    return root


def _make_skills_dir_with_cognitive(tmp: Path) -> Path:
    """Fixture that mirrors the real repo: 4 cognitive skills + learned ones.

    Uses the hyphenated ``world-model`` folder/phase exactly as shipped so
    the organ-normalisation path is exercised.
    """
    root = tmp / "skills"
    _write_skill(root, "learned", "sense-skill", phase="sense")
    _write_skill(root, "learned", "value-skill", phase="value")
    _write_skill(root, "cognitive", "sense", phase="sense")
    _write_skill(root, "cognitive", "world-model", phase="world-model")
    _write_skill(root, "cognitive", "decide", phase="decide")
    _write_skill(root, "cognitive", "value", phase="value")
    return root


# ---------------------------------------------------------------------------
# CognitiveConfig basics
# ---------------------------------------------------------------------------


def test_default_config_is_full_swdv():
    cfg = CognitiveConfig.default()
    assert cfg.mode == MODE_FULL_SWDV
    assert cfg.enabled_organs == SWDV_ORGANS
    assert cfg.use_soul and cfg.use_cognitive_skills
    assert cfg.use_swdv_reflection and cfg.use_skill_phase_tags
    assert cfg.is_default
    print("  PASS test_default_config_is_full_swdv")


def test_no_swdv_config_strips_everything():
    cfg = CognitiveConfig.no_swdv()
    assert cfg.mode == MODE_NO_SWDV
    assert cfg.enabled_organs == ()
    assert not cfg.use_soul and not cfg.use_cognitive_skills
    assert not cfg.use_swdv_reflection and not cfg.use_skill_phase_tags
    print("  PASS test_no_swdv_config_strips_everything")


def test_partial_config_normalises_organs():
    cfg = CognitiveConfig.swdv_partial(["DECIDE", "sense", "unknown"])
    assert cfg.mode == MODE_PARTIAL_SWDV
    # canonical ordering and lowercase, unknown organ dropped
    assert cfg.enabled_organs == ("sense", "decide")
    assert cfg.use_soul and cfg.use_skill_phase_tags
    print("  PASS test_partial_config_normalises_organs")


def test_partial_config_rejects_empty_selection():
    try:
        CognitiveConfig.swdv_partial([])
    except ValueError:
        print("  PASS test_partial_config_rejects_empty_selection")
        return
    raise AssertionError("CognitiveConfig.swdv_partial([]) should raise ValueError")


def test_round_trip_through_to_dict():
    for cfg in (CognitiveConfig.default(),
                CognitiveConfig.no_swdv(),
                CognitiveConfig.swdv_partial(["sense", "decide"])):
        restored = CognitiveConfig.from_dict(cfg.to_dict())
        assert restored == cfg, f"Round-trip mismatch for {cfg.mode}"
    print("  PASS test_round_trip_through_to_dict")


# ---------------------------------------------------------------------------
# SkillLoader filtering
# ---------------------------------------------------------------------------


def test_loader_default_shows_every_learned_skill():
    with tempfile.TemporaryDirectory() as tmp:
        skills_dir = _make_skills_dir(Path(tmp))
        loader = SkillLoader(skills_dir=skills_dir)
        # Default config — same skills as before the ablation refactor.
        assert set(loader.visible_skills().keys()) == {
            "sense-skill", "world-model-skill",
            "decide-skill", "value-skill", "untagged-skill",
        }
        desc = loader.get_descriptions()
        assert "sense-skill" in desc and "value-skill" in desc
        # ``load_skill`` returns the body for visible skills.
        body = loader.get_content("sense-skill")
        assert "Body for learned skill sense-skill" in body
    print("  PASS test_loader_default_shows_every_learned_skill")


def test_loader_partial_organs_hides_disabled_phases():
    with tempfile.TemporaryDirectory() as tmp:
        skills_dir = _make_skills_dir(Path(tmp))
        cfg = CognitiveConfig.swdv_partial(["sense", "decide"])
        loader = SkillLoader(skills_dir=skills_dir, cognitive_config=cfg)
        visible = loader.visible_skills()
        assert set(visible.keys()) == {"sense-skill", "decide-skill", "untagged-skill"}
        desc = loader.get_descriptions()
        assert "sense-skill" in desc
        assert "decide-skill" in desc
        assert "world-model-skill" not in desc
        assert "value-skill" not in desc
        # Disabled-phase skills are unreachable through ``load_skill``.
        result = loader.get_content("value-skill")
        assert result.startswith("Error: Unknown skill")
    print("  PASS test_loader_partial_organs_hides_disabled_phases")


def test_loader_no_swdv_keeps_untagged_skills_and_strips_phase_filter():
    with tempfile.TemporaryDirectory() as tmp:
        skills_dir = _make_skills_dir(Path(tmp))
        cfg = CognitiveConfig.no_swdv()
        loader = SkillLoader(skills_dir=skills_dir, cognitive_config=cfg)
        # Phase tags are ignored — every learned skill is visible regardless.
        assert set(loader.visible_skills().keys()) == {
            "sense-skill", "world-model-skill",
            "decide-skill", "value-skill", "untagged-skill",
        }
    print("  PASS test_loader_no_swdv_keeps_untagged_skills_and_strips_phase_filter")


def test_loader_default_shows_all_cognitive_skills():
    """Default full-SWDV keeps every cognitive skill visible (unchanged)."""
    with tempfile.TemporaryDirectory() as tmp:
        skills_dir = _make_skills_dir_with_cognitive(Path(tmp))
        loader = SkillLoader(skills_dir=skills_dir, cognitive_config=CognitiveConfig.default())
        visible = set(loader.visible_skills().keys())
        assert {"sense", "world-model", "decide", "value"} <= visible
        assert {"sense-skill", "value-skill"} <= visible
    print("  PASS test_loader_default_shows_all_cognitive_skills")


def test_loader_partial_hides_disabled_cognitive_skill():
    """Component leave-out must hide the *dropped* organ's cognitive skill.

    Regression guard for the bug where a ``no_value`` run still exposed
    ``skills/cognitive/value`` to ``load_skill``.
    """
    with tempfile.TemporaryDirectory() as tmp:
        skills_dir = _make_skills_dir_with_cognitive(Path(tmp))
        cfg = CognitiveConfig.swdv_partial(["sense", "world_model", "decide"])  # no_value
        loader = SkillLoader(skills_dir=skills_dir, cognitive_config=cfg)
        visible = set(loader.visible_skills().keys())
        # Dropped organ hidden on BOTH the cognitive and learned surfaces.
        assert "value" not in visible          # cognitive value skill hidden
        assert "value-skill" not in visible     # learned value skill hidden
        # Enabled organs' cognitive skills stay (incl. hyphenated world-model).
        assert {"sense", "world-model", "decide"} <= visible
        # And the disabled cognitive skill is unreachable via load_skill.
        assert loader.get_content("value").startswith("Error: Unknown skill")
    print("  PASS test_loader_partial_hides_disabled_cognitive_skill")


def test_loader_no_swdv_hides_all_cognitive_skills():
    """no_swdv drops every cognitive skill but keeps learned ones."""
    with tempfile.TemporaryDirectory() as tmp:
        skills_dir = _make_skills_dir_with_cognitive(Path(tmp))
        loader = SkillLoader(skills_dir=skills_dir, cognitive_config=CognitiveConfig.no_swdv())
        visible = set(loader.visible_skills().keys())
        assert not ({"sense", "world-model", "decide", "value"} & visible)
        assert {"sense-skill", "value-skill"} <= visible
    print("  PASS test_loader_no_swdv_hides_all_cognitive_skills")


# ---------------------------------------------------------------------------
# Reflection prompt / value normalisation invariants
# ---------------------------------------------------------------------------


def test_default_reflection_prompts_match_legacy_constants():
    spec = build_reflection_prompt_spec(CognitiveConfig.default())
    assert spec.schema == MODE_FULL_SWDV
    assert spec.intro_prompt == REFLECTION_PROMPT
    assert list(spec.step_order) == VALUE_STEP_ORDER
    assert spec.step_prompts == VALUE_STEP_PROMPTS
    print("  PASS test_default_reflection_prompts_match_legacy_constants")


def test_partial_reflection_prompts_only_mention_enabled_organs():
    cfg = CognitiveConfig.swdv_partial(["sense", "decide"])
    spec = build_reflection_prompt_spec(cfg)
    assert spec.schema == MODE_PARTIAL_SWDV
    intro = spec.intro_prompt
    assert "sense" in intro and "decide" in intro
    assert "world_model" not in intro
    assert "value" not in re.sub(r"capability_gap|target_phase|swdv|attribution", "", intro)
    swdv_step = spec.step_prompts["swdv_attribution"]
    assert "world_model:" not in swdv_step
    assert "value:" not in swdv_step
    print("  PASS test_partial_reflection_prompts_only_mention_enabled_organs")


def test_no_swdv_reflection_prompts_use_generic_schema():
    cfg = CognitiveConfig.no_swdv()
    spec = build_reflection_prompt_spec(cfg)
    assert spec.schema == MODE_NO_SWDV
    assert "swdv_attribution" not in spec.intro_prompt
    assert "capability_gap" not in spec.intro_prompt
    assert "failure_analysis" in spec.intro_prompt
    assert "improvement_hypothesis" in spec.intro_prompt
    assert set(spec.step_order) == {
        "skill_effects", "failure_analysis", "improvement_hypothesis",
        "uncertainty", "reflection_quality",
    }
    print("  PASS test_no_swdv_reflection_prompts_use_generic_schema")


def test_normalize_default_matches_legacy_output():
    sample_raw = {
        "outcome": {"success": True, "score": 0.8, "source": "benchmark", "evidence": []},
        "skills_loaded": ["foo"],
        "skill_effects": {"ratings": [], "reasoning": "ok"},
        "capability_gap": {"description": "", "phase": "value", "gap_type": "uncertain",
                           "recurring_suspected": False, "confidence": 0.0,
                           "evidence": [], "reasoning": ""},
        "counterfactual": {"minimal_change": "", "target_phase": "value",
                           "expected_effect": "", "confidence": 0.0, "reasoning": ""},
        "uncertainty": [], "reflection_quality": {},
        "swdv_attribution": {p: {"status": "uncertain", "evidence": [],
                                  "confidence": 0.0, "reasoning": ""}
                             for p in SWDV_ORGANS},
    }
    out = normalize_reflection(dict(sample_raw), trace_skills_loaded=["foo"])
    # Default behaviour: every organ is present in swdv_attribution.
    assert set(out["swdv_attribution"].keys()) == set(SWDV_ORGANS)
    assert out["capability_gap"]["phase"] == "value"
    assert "reflection_schema" not in out  # default mode does not annotate
    print("  PASS test_normalize_default_matches_legacy_output")


def test_normalize_partial_organs_filters_swdv_block():
    raw = {
        "swdv_attribution": {p: {"status": "weak", "evidence": [], "confidence": 0.5,
                                  "reasoning": ""} for p in SWDV_ORGANS},
        "capability_gap": {"phase": "world_model"},
        "counterfactual": {"target_phase": "value"},
    }
    out = normalize_reflection(raw, enabled_organs=("sense", "decide"))
    assert set(out["swdv_attribution"].keys()) == {"sense", "decide"}
    # Disabled phases must be clamped into the enabled set.
    assert out["capability_gap"]["phase"] in {"sense", "decide"}
    assert out["counterfactual"]["target_phase"] in {"sense", "decide"}
    print("  PASS test_normalize_partial_organs_filters_swdv_block")


def test_normalize_generic_drops_swdv_fields():
    raw = {
        "outcome": {"success": False, "score": 0.0, "source": "benchmark"},
        "skill_effects": {"ratings": []},
        "failure_analysis": {"description": "max turns reached",
                              "evidence": ["max_turns_reached=True"],
                              "reasoning": "agent looped on the same tool"},
        "improvement_hypothesis": {"proposed_behavior_change": "add a planner",
                                    "expected_effect": "fewer dead-end loops",
                                    "confidence": 0.6,
                                    "reasoning": "evidence supports this"},
    }
    out = normalize_generic_reflection(raw, trace_skills_loaded=["foo"])
    assert "swdv_attribution" not in out
    assert "capability_gap" not in out
    assert "counterfactual" not in out
    assert out["failure_analysis"]["description"] == "max turns reached"
    assert out["improvement_hypothesis"]["proposed_behavior_change"] == "add a planner"
    assert out["improvement_hypothesis"]["confidence"] == 0.6
    print("  PASS test_normalize_generic_drops_swdv_fields")


# ---------------------------------------------------------------------------
# Evolve engine prompt + apply path
# ---------------------------------------------------------------------------


def test_evolve_default_propose_system_is_legacy_text():
    text = _full_swdv_propose_system()
    assert "Each skill needs a SWDV phase tag." in text
    assert "phase: <sense|world_model|decide|value>" in text
    print("  PASS test_evolve_default_propose_system_is_legacy_text")


def test_evolve_partial_propose_system_uses_restricted_enum():
    text = _partial_swdv_propose_system(("sense", "decide"))
    assert "sense|decide" in text
    assert "world_model" not in text
    assert "do not propose skills for disabled phases" in text.lower()
    print("  PASS test_evolve_partial_propose_system_uses_restricted_enum")


def test_evolve_no_swdv_propose_system_drops_phase_requirement():
    text = _no_swdv_propose_system()
    assert "do NOT include a phase field" in text.lower() or "do not include a phase field" in text.lower()
    assert "failure_analysis" in text and "improvement_hypothesis" in text
    assert "phase: <sense|world_model|decide|value>" not in text
    print("  PASS test_evolve_no_swdv_propose_system_drops_phase_requirement")


def test_strip_phase_helper_removes_phase_line():
    content = "---\nname: foo\ndescription: bar\nphase: decide\n---\nbody\n"
    cleaned = _strip_phase_from_frontmatter(content)
    assert "phase:" not in cleaned
    assert "name: foo" in cleaned and "body" in cleaned
    print("  PASS test_strip_phase_helper_removes_phase_line")


def test_coerce_phase_helper_clamps_to_allowed_set():
    content = "---\nname: foo\ndescription: bar\nphase: world_model\n---\nbody\n"
    coerced = _coerce_phase_in_frontmatter(content, ("sense", "decide"))
    assert "phase: sense" in coerced
    print("  PASS test_coerce_phase_helper_clamps_to_allowed_set")


def test_evolve_apply_strips_phase_under_no_swdv():
    """End-to-end check: a no_swdv evolve cycle must write a phase-free SKILL.md."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        skills_dir = tmp_path / "skills"
        skills_dir.mkdir()

        cfg = CognitiveConfig.no_swdv()
        loader = SkillLoader(skills_dir=skills_dir, cognitive_config=cfg)
        engine = EvolveEngine(
            skill_loader=loader,
            reflection_dir=tmp_path / "reflections",
            evolution_log=tmp_path / "evolution_log.md",
            k=1,
            cognitive_config=cfg,
        )

        proposal = {
            "action": "create",
            "skill_name": "test-skill",
            "reason": "smoke test",
            "content": "---\nname: test-skill\ndescription: smoke\nphase: decide\n---\nbody\n",
        }
        backup = engine.apply(proposal)
        assert backup is not None
        skill_md = (skills_dir / "learned" / "test-skill" / "SKILL.md").read_text()
        assert "phase:" not in skill_md
        assert "name: test-skill" in skill_md and "body" in skill_md
    print("  PASS test_evolve_apply_strips_phase_under_no_swdv")


def test_evolve_apply_refuses_cognitive_modify_and_delete():
    """The FIXED SWDV cognitive scaffold must never be edited by evolution.

    Regression guard: a proposal that names a cognitive skill (e.g. "value")
    must be refused by ``apply`` so ``skills/cognitive/...`` stays frozen.
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "skills"
        _write_skill(root, "cognitive", "value", phase="value", description="frozen")
        (root / "learned").mkdir(parents=True, exist_ok=True)
        loader = SkillLoader(skills_dir=root, cognitive_config=CognitiveConfig.default())
        engine = EvolveEngine(
            skill_loader=loader,
            reflection_dir=Path(tmp) / "reflections",
            evolution_log=Path(tmp) / "evolution_log.md",
            k=1,
            cognitive_config=CognitiveConfig.default(),
        )
        frozen = (root / "cognitive" / "value" / "SKILL.md").read_text()
        assert engine.apply({"action": "modify", "skill_name": "value",
                             "content": "---\nname: value\n---\nHACKED\n"}) is None
        assert engine.apply({"action": "delete", "skill_name": "value"}) is None
        assert (root / "cognitive" / "value" / "SKILL.md").exists()
        assert (root / "cognitive" / "value" / "SKILL.md").read_text() == frozen
    print("  PASS test_evolve_apply_refuses_cognitive_modify_and_delete")


def test_evolve_apply_coerces_phase_under_partial_swdv():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        skills_dir = tmp_path / "skills"
        skills_dir.mkdir()

        cfg = CognitiveConfig.swdv_partial(["sense", "decide"])
        loader = SkillLoader(skills_dir=skills_dir, cognitive_config=cfg)
        engine = EvolveEngine(
            skill_loader=loader,
            reflection_dir=tmp_path / "reflections",
            evolution_log=tmp_path / "evolution_log.md",
            k=1,
            cognitive_config=cfg,
        )

        proposal = {
            "action": "create",
            "skill_name": "world-skill",
            "reason": "smoke test",
            "content": "---\nname: world-skill\ndescription: smoke\nphase: world_model\n---\nbody\n",
        }
        backup = engine.apply(proposal)
        assert backup is not None
        skill_md = (skills_dir / "learned" / "world-skill" / "SKILL.md").read_text()
        # Disallowed phase coerced into the first allowed organ.
        assert "phase: sense" in skill_md
        assert "phase: world_model" not in skill_md
    print("  PASS test_evolve_apply_coerces_phase_under_partial_swdv")


# ---------------------------------------------------------------------------
# AgentLoop prompt assembly
# ---------------------------------------------------------------------------


class _StubEnvironmentRuntime:
    """Minimal EnvironmentRuntime stand-in.

    The real ``environment.EnvironmentRuntime`` instantiates the global task
    registry which transitively imports every benchmark adapter; we don't
    need (and don't want) that surface area for prompt-assembly tests, so
    we hand AgentLoop a stub exposing only ``tool_defs`` and ``dispatch``.
    """

    tool_defs: list = []

    def dispatch(self, name: str, arguments: dict) -> str:  # pragma: no cover
        return f"Error: stub environment cannot run tool {name!r}"


def _make_loop(cognitive_config: CognitiveConfig | None, skills_dir: Path | None):
    """Construct an AgentLoop without spinning up the real LLM provider."""
    from agent.loop import AgentLoop

    class _NullProvider:
        def chat_completions_create(self, params):  # pragma: no cover - never called
            raise AssertionError("LLM should not be invoked in prompt-assembly tests")

    with patch("agent.loop.get_llm_provider", lambda: _NullProvider()):
        loader = (
            SkillLoader(skills_dir=skills_dir, cognitive_config=cognitive_config)
            if skills_dir else None
        )
        return AgentLoop(
            skill_loader=loader,
            cognitive_config=cognitive_config,
            environment_runtime=_StubEnvironmentRuntime(),
        )


def test_agent_default_system_prompt_includes_full_soul():
    soul_path = Path(__file__).resolve().parent.parent / "agent" / "soul.md"
    expected_soul = soul_path.read_text() if soul_path.exists() else ""
    with tempfile.TemporaryDirectory() as tmp:
        skills_dir = _make_skills_dir(Path(tmp))
        agent = _make_loop(CognitiveConfig.default(), skills_dir)
        prompt = agent.system_prompt
        assert prompt.startswith(expected_soul.split("\n")[0])
        assert "Cognitive Discipline: SWDV" in prompt
        assert "Available skills:" in prompt
        # Default mode keeps "Available skills:" label, not the no-cognitive variant.
        assert "Available learned skills:" not in prompt
    print("  PASS test_agent_default_system_prompt_includes_full_soul")


def test_agent_no_swdv_prompt_drops_soul_and_swdv_language():
    with tempfile.TemporaryDirectory() as tmp:
        skills_dir = _make_skills_dir(Path(tmp))
        agent = _make_loop(CognitiveConfig.no_swdv(), skills_dir)
        prompt = agent.system_prompt
        assert "SWDV" not in prompt
        assert "Sense" not in prompt and "Decide" not in prompt
        assert "Available learned skills:" in prompt
    print("  PASS test_agent_no_swdv_prompt_drops_soul_and_swdv_language")


def test_agent_partial_swdv_prompt_only_lists_enabled_organs():
    with tempfile.TemporaryDirectory() as tmp:
        skills_dir = _make_skills_dir(Path(tmp))
        cfg = CognitiveConfig.swdv_partial(["sense", "decide"])
        agent = _make_loop(cfg, skills_dir)
        prompt = agent.system_prompt
        assert "Cognitive Discipline (partial SWDV)" in prompt
        assert "**Sense**" in prompt and "**Decide**" in prompt
        assert "**World-Model**" not in prompt
        assert "**Value**" not in prompt
        # Disabled-phase skill not listed.
        assert "world-model-skill" not in prompt
    print("  PASS test_agent_partial_swdv_prompt_only_lists_enabled_organs")


# ---------------------------------------------------------------------------
# End-to-end reflection (mock provider) — confirms config drives the schema
# ---------------------------------------------------------------------------


class _ReflectionStubProvider:
    """Returns a one-key YAML block that exactly matches the requested step.

    We extract the step key by scanning the user prompt for the
    ``Generate ONLY `<key>`` instruction injected by AgentLoop.reflect.
    """

    def chat_completions_create(self, params):
        from agent.llm_provider import ChatCompletionResponse  # noqa: F401  (sanity import)

        # Each reflection step is appended as the LAST user message — the
        # original task message lives at the head of the conversation and
        # would otherwise mask the step instruction.
        user_msgs = [m["content"] for m in params.messages if m["role"] == "user"]
        user_msg = user_msgs[-1] if user_msgs else ""
        m = re.search(r"Generate ONLY `([^`]+)`", user_msg)
        key = m.group(1) if m else "unknown"
        body = self._yaml_for(key)

        class _Msg:
            content = body
            tool_calls = None

        class _Resp:
            message = _Msg()
            finish_reason = "stop"

        return _Resp()

    def _yaml_for(self, key: str) -> str:
        # Minimal valid YAML for each schema key the framework asks for.
        templates = {
            "skill_effects": "skill_effects:\n  ratings: []\n  reasoning: \"none\"\n",
            "capability_gap": (
                "capability_gap:\n  description: \"none\"\n  phase: sense\n"
                "  gap_type: uncertain\n  recurring_suspected: false\n"
                "  confidence: 0.0\n  evidence: []\n  reasoning: \"\"\n"
            ),
            "counterfactual": (
                "counterfactual:\n  minimal_change: \"\"\n  target_phase: sense\n"
                "  expected_effect: \"\"\n  confidence: 0.0\n  reasoning: \"\"\n"
            ),
            "uncertainty": "uncertainty: []\n",
            "reflection_quality": (
                "reflection_quality:\n  evidence_coverage: 0.0\n"
                "  attribution_stability: 0.0\n  likely_overreach: false\n"
                "  reasoning: \"\"\n"
            ),
            "swdv_attribution": (
                "swdv_attribution:\n"
                "  sense:\n    status: uncertain\n    evidence: []\n"
                "    confidence: 0.0\n    reasoning: \"\"\n"
                "  decide:\n    status: uncertain\n    evidence: []\n"
                "    confidence: 0.0\n    reasoning: \"\"\n"
            ),
            "failure_analysis": (
                "failure_analysis:\n  description: \"task crashed\"\n"
                "  evidence: [\"tool_error_count=2\"]\n  reasoning: \"see evidence\"\n"
            ),
            "improvement_hypothesis": (
                "improvement_hypothesis:\n  proposed_behavior_change: \"add helper skill\"\n"
                "  expected_effect: \"fewer errors\"\n  confidence: 0.5\n"
                "  reasoning: \"evidence supports this\"\n"
            ),
        }
        return "```yaml\n" + templates.get(key, "raw_reflection: {}") + "```"


def _run_reflection(cognitive_config: CognitiveConfig, skills_dir: Path) -> dict:
    """Drive AgentLoop.reflect with a stub provider and return the saved reflection."""
    from agent.loop import AgentLoop, EpisodeTrace

    with patch("agent.loop.get_llm_provider", lambda: _ReflectionStubProvider()):
        loader = SkillLoader(skills_dir=skills_dir, cognitive_config=cognitive_config)
        agent = AgentLoop(
            skill_loader=loader,
            cognitive_config=cognitive_config,
            environment_runtime=_StubEnvironmentRuntime(),
        )

        trace = EpisodeTrace(task="dummy")
        trace.messages = [{"role": "user", "content": "dummy"}]
        trace.skills_loaded = []
        trace.tool_calls_log = []
        trace.final_response = "done"
        return agent.reflect(trace, outcome=0.0, episode_id=1)


def test_end_to_end_default_reflection_uses_swdv_schema():
    with tempfile.TemporaryDirectory() as tmp:
        skills_dir = _make_skills_dir(Path(tmp))
        ref = _run_reflection(CognitiveConfig.default(), skills_dir)
        assert "swdv_attribution" in ref
        assert set(ref["swdv_attribution"].keys()) == set(SWDV_ORGANS)
        assert "capability_gap" in ref and "counterfactual" in ref
        # Default config does not annotate the reflection JSON.
        assert "reflection_schema" not in ref
        assert "cognitive_config" not in ref
    print("  PASS test_end_to_end_default_reflection_uses_swdv_schema")


def test_end_to_end_partial_reflection_filters_organs():
    with tempfile.TemporaryDirectory() as tmp:
        skills_dir = _make_skills_dir(Path(tmp))
        cfg = CognitiveConfig.swdv_partial(["sense", "decide"])
        ref = _run_reflection(cfg, skills_dir)
        assert set(ref["swdv_attribution"].keys()) == {"sense", "decide"}
        assert ref["capability_gap"]["phase"] in {"sense", "decide"}
        assert ref["counterfactual"]["target_phase"] in {"sense", "decide"}
        assert ref["reflection_schema"] == MODE_PARTIAL_SWDV
        assert ref["cognitive_config"]["enabled_organs"] == ["sense", "decide"]
    print("  PASS test_end_to_end_partial_reflection_filters_organs")


def test_end_to_end_no_swdv_reflection_uses_generic_schema():
    with tempfile.TemporaryDirectory() as tmp:
        skills_dir = _make_skills_dir(Path(tmp))
        cfg = CognitiveConfig.no_swdv()
        ref = _run_reflection(cfg, skills_dir)
        assert "swdv_attribution" not in ref
        assert "capability_gap" not in ref
        assert "counterfactual" not in ref
        assert ref["failure_analysis"]["description"] == "task crashed"
        assert ref["improvement_hypothesis"]["proposed_behavior_change"] == "add helper skill"
        assert ref["reflection_schema"] == MODE_NO_SWDV
    print("  PASS test_end_to_end_no_swdv_reflection_uses_generic_schema")


# ---------------------------------------------------------------------------

ALL_TESTS = [
    test_default_config_is_full_swdv,
    test_no_swdv_config_strips_everything,
    test_partial_config_normalises_organs,
    test_partial_config_rejects_empty_selection,
    test_round_trip_through_to_dict,
    test_loader_default_shows_every_learned_skill,
    test_loader_partial_organs_hides_disabled_phases,
    test_loader_no_swdv_keeps_untagged_skills_and_strips_phase_filter,
    test_loader_default_shows_all_cognitive_skills,
    test_loader_partial_hides_disabled_cognitive_skill,
    test_loader_no_swdv_hides_all_cognitive_skills,
    test_default_reflection_prompts_match_legacy_constants,
    test_partial_reflection_prompts_only_mention_enabled_organs,
    test_no_swdv_reflection_prompts_use_generic_schema,
    test_normalize_default_matches_legacy_output,
    test_normalize_partial_organs_filters_swdv_block,
    test_normalize_generic_drops_swdv_fields,
    test_evolve_default_propose_system_is_legacy_text,
    test_evolve_partial_propose_system_uses_restricted_enum,
    test_evolve_no_swdv_propose_system_drops_phase_requirement,
    test_strip_phase_helper_removes_phase_line,
    test_coerce_phase_helper_clamps_to_allowed_set,
    test_evolve_apply_strips_phase_under_no_swdv,
    test_evolve_apply_refuses_cognitive_modify_and_delete,
    test_evolve_apply_coerces_phase_under_partial_swdv,
    test_agent_default_system_prompt_includes_full_soul,
    test_agent_no_swdv_prompt_drops_soul_and_swdv_language,
    test_agent_partial_swdv_prompt_only_lists_enabled_organs,
    test_end_to_end_default_reflection_uses_swdv_schema,
    test_end_to_end_partial_reflection_filters_organs,
    test_end_to_end_no_swdv_reflection_uses_generic_schema,
]


def main() -> int:
    print("Running cognitive ablation tests ...\n")
    failures = []
    for fn in ALL_TESTS:
        try:
            fn()
        except Exception as exc:  # pragma: no cover - reported below
            failures.append((fn.__name__, exc))
            print(f"  FAIL {fn.__name__}: {exc}")
    print("")
    if failures:
        print(f"{len(failures)} / {len(ALL_TESTS)} tests failed.")
        for name, exc in failures:
            print(f"  - {name}: {exc}")
        return 1
    print(f"All {len(ALL_TESTS)} ablation tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
