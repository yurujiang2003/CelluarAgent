from __future__ import annotations

from pathlib import Path

import pytest

from cwb.agentlab.run_corpdesk_ablation_evolve import (
    ABLATIONS,
    _recorded_episode_ids,
    _recorded_evolution_episodes,
    resolve_ablation,
)


AGENT_EVOLVE_ROOT = Path(__file__).resolve().parents[5]


@pytest.mark.parametrize(
    ("ablation", "mode", "organs"),
    [
        ("swdv", "swdv", ("sense", "world_model", "decide", "value")),
        ("no_sense", "swdv_partial", ("world_model", "decide", "value")),
        ("no_world_model", "swdv_partial", ("sense", "decide", "value")),
        ("no_decide", "swdv_partial", ("sense", "world_model", "value")),
        ("no_value", "swdv_partial", ("sense", "world_model", "decide")),
        ("no_swdv", "no_swdv", ()),
    ],
)
def test_resolve_ablation(ablation: str, mode: str, organs: tuple[str, ...]) -> None:
    resolved_mode, resolved_organs, config = resolve_ablation(ablation, AGENT_EVOLVE_ROOT)

    assert resolved_mode == mode
    assert resolved_organs == organs
    assert config.mode == mode
    assert config.enabled_organs == organs


def test_no_swdv_disables_the_complete_cognitive_layer() -> None:
    _, _, config = resolve_ablation("no_swdv", AGENT_EVOLVE_ROOT)

    assert not config.use_soul
    assert not config.use_cognitive_skills
    assert not config.use_swdv_reflection
    assert not config.use_skill_phase_tags


def test_public_ablation_matrix_is_complete() -> None:
    assert ABLATIONS == (
        "swdv",
        "no_sense",
        "no_world_model",
        "no_decide",
        "no_value",
        "no_swdv",
    )


def test_resume_discovers_recorded_episodes(tmp_path: Path) -> None:
    episodes = tmp_path / "episodes"
    episodes.mkdir()
    (episodes / "episode_001.json").write_text("{}")
    (episodes / "episode_005.json").write_text("{}")
    (episodes / "README.txt").write_text("ignored")

    assert _recorded_episode_ids(tmp_path) == {1, 5}


def test_resume_discovers_evolution_boundaries(tmp_path: Path) -> None:
    cycles = tmp_path / "evolve_cycles"
    cycles.mkdir()
    (cycles / "cycle_001.json").write_text('{"after_episode": 5}')
    (cycles / "cycle_002.json").write_text('{"after_episode": 10}')

    assert _recorded_evolution_episodes(tmp_path) == {5, 10}
