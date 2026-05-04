#!/usr/bin/env python3
"""Regression tests for ``main._LiveDashboard`` rendering at high parallelism.

Pre-fix bug: when ``parallel_episodes`` exceeded roughly
``terminal_rows - 3``, ``_render()`` wrote more lines than the visible
terminal could hold, the terminal scrolled during the write, and the
next render's ``\\033[{N}F`` cursor-up was clamped to the visible top
(CPL cannot climb into scrollback). Each refresh then burned a few
lines into scrollback instead of overwriting in place — the user-
reported "a new row appears every update" symptom.

The fix clamps the dashboard to ``terminal_rows - 3`` lines and, when
workers exceed the clamp, replaces the separator with a
``… N more ep(s) hidden`` summary so the ep count is still honest.

These tests verify the clamp + summary behaviour without spawning any
real subprocesses or touching a live terminal. They patch
``shutil.get_terminal_size`` and force ``sys.stdout.isatty`` to return
True so the ANSI path runs.
"""
from __future__ import annotations

import io
import os
import re
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("MODEL_ID", "mock-model")
os.environ.setdefault("LLM_PROVIDER", "openai")
os.environ.setdefault("OPENAI_API_KEY", "sk-test-fake")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _AnsiTty(io.StringIO):
    """StringIO that reports itself as a tty so the ANSI path runs."""

    def isatty(self) -> bool:  # type: ignore[override]
        return True


def _render_with_term(episodes, term_rows, *, updates=None):
    """Build a dashboard, apply ``updates``, return captured stdout bytes.

    ``updates`` is a list of ``(ep, turn, tool, phase)`` tuples applied
    in order via ``update()``, which triggers a render each time.
    """
    from main import _LiveDashboard

    fake_stdout = _AnsiTty()
    with patch.object(sys, "stdout", fake_stdout), \
         patch("main.shutil.get_terminal_size",
               return_value=os.terminal_size((120, term_rows))):
        dash = _LiveDashboard(episodes)
        assert dash._use_ansi, "ANSI path must run under patched isatty()"
        for u in (updates or []):
            dash.update(*u)
    return fake_stdout.getvalue()


def _content_lines_per_render(captured: str) -> list[int]:
    """Count content lines written between consecutive ANSI cursor moves.

    Each render begins with either nothing (first render) or
    ``\\033[{N}F\\033[J``. Between those markers (or between the last
    marker and end of output) we count ``\\n`` characters — that's how
    far the cursor advanced, which must never exceed the clamp.
    """
    # Split on the cursor-up-and-erase prefix used at the start of every
    # render after the first.
    chunks = re.split(r"\x1b\[\d+F\x1b\[J", captured)
    return [c.count("\n") for c in chunks if c]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_render_clamps_to_terminal_height_at_high_parallelism():
    """25 workers on a 24-row terminal must not write > ~21 lines/render."""
    episodes = list(range(1, 26))
    captured = _render_with_term(
        episodes,
        term_rows=24,
        updates=[(e, 1, "env_reset", "tool") for e in episodes[:5]],
    )
    for n in _content_lines_per_render(captured):
        # Clamp is ``term_rows - 3`` = 21. Each render writes at most
        # that many ``\n`` characters (one per content line plus the
        # trailing newline). Allow exactly 21 as the ceiling.
        assert n <= 21, f"render wrote {n} lines, exceeds clamp on 24-row tty"


def test_render_shows_hidden_summary_when_clamped():
    """When eps > clamp, last line names the hidden count."""
    episodes = list(range(1, 31))  # 30 workers
    captured = _render_with_term(
        episodes,
        term_rows=20,  # clamp = 17, max_eps_visible = 16
        updates=[(1, 1, "env_reset", "tool")],
    )
    assert "more ep(s) hidden" in captured, (
        "summary line must declare hidden count when dashboard is clamped"
    )
    # Hidden count == 30 - 16 == 14.
    assert re.search(r"…\s*14\s*more ep", captured) is not None


def test_render_uses_original_separator_when_it_fits():
    """Small parallelism on a big terminal preserves the old separator."""
    episodes = list(range(1, 6))  # 5 workers
    captured = _render_with_term(
        episodes,
        term_rows=60,
        updates=[(1, 1, "env_reset", "tool")],
    )
    assert "─" * 50 in captured, "old separator must still be used when all eps fit"
    assert "more ep(s) hidden" not in captured


def test_render_emits_erase_to_end_of_line():
    """Each row must end with EL (\\033[K) so stale tails don't linger."""
    episodes = [1, 2, 3]
    captured = _render_with_term(
        episodes,
        term_rows=40,
        updates=[(1, 1, "env_reset", "tool")],
    )
    # Every content line (ep row + summary) should be followed by \x1b[K.
    # At least as many EL sequences as content rows per render.
    assert captured.count("\x1b[K") >= len(episodes) + 1


def test_render_uses_ed_after_cursor_up_for_shrink_safety():
    """After the first render, subsequent renders must include \\033[J
    so a dashboard that shrinks (e.g. terminal resize) doesn't leave
    stale rows at the bottom."""
    episodes = [1, 2, 3]
    captured = _render_with_term(
        episodes,
        term_rows=40,
        updates=[
            (1, 1, "env_reset", "tool"),
            (2, 1, "env_observe", "tool"),
        ],
    )
    # First render has no cursor-up; subsequent renders must have the
    # combined cursor-up + ED sequence.
    assert re.search(r"\x1b\[\d+F\x1b\[J", captured) is not None


def test_render_noop_when_stdout_is_not_tty():
    """Non-ANSI path must stay a no-op (unchanged contract)."""
    from main import _LiveDashboard

    fake_stdout = io.StringIO()  # NOT a tty
    with patch.object(sys, "stdout", fake_stdout):
        dash = _LiveDashboard([1, 2, 3])
        assert dash._use_ansi is False
        dash.update(1, 1, "env_reset", "tool")
    assert fake_stdout.getvalue() == "", "non-tty must produce no output"


def test_finalize_resets_lines_printed():
    """finalize() still zeros _lines_printed (unchanged contract)."""
    from main import _LiveDashboard

    fake_stdout = _AnsiTty()
    with patch.object(sys, "stdout", fake_stdout), \
         patch("main.shutil.get_terminal_size",
               return_value=os.terminal_size((120, 40))):
        dash = _LiveDashboard([1, 2])
        dash.update(1, 1, "env_reset", "tool")
        assert dash._lines_printed > 0
        dash.finalize()
    assert dash._lines_printed == 0
