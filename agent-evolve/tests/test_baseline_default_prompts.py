#!/usr/bin/env python3
"""Regression: every benchmark in each baseline's --benchmark choices must
also be a key in that baseline's DEFAULT_PROMPTS / OBJECTIVES / BACKGROUNDS
dicts.

History: when IFBench was added to the project the benchmark name was
appended to the argparse ``choices=[...]`` lists in the four prompt-loop
baselines (reflexion / evoprompt / textgrad / gepa) but the matching
``DEFAULT_PROMPTS`` (and ``OBJECTIVES`` / ``BACKGROUNDS`` for GEPA)
dicts were not updated. The first IFBench-against-baseline launch
crashed inside ``load_initial_prompt`` with::

    KeyError: 'ifbench'

This test pins the contract so any future benchmark addition either
ships a prompt entry or trips the test loudly.

Tests are parsing-only — they import each baseline runner module without
running ``main()`` and inspect the argparse parser via the same
``parse_args`` factory each runner uses. No LLM, no network.
"""
from __future__ import annotations

import importlib
import os
import sys
from argparse import Action, ArgumentParser
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Modules that ``parse_args`` and ``DEFAULT_PROMPTS`` come from. Every
# entry below is a runner that builds its system prompt from a
# ``DEFAULT_PROMPTS[args.benchmark]`` lookup. Add new ones here when a
# new prompt-loop baseline is introduced.
PROMPT_RUNNERS = [
    "reflexion_repro.run_reflexion_benchmark",
    "evoprompt_repro.run_evoprompt_benchmark",
    "textgrad_repro.run_textgrad_benchmark",
    "gepa_repro.run_gepa_benchmark",
]

# GEPA ALSO requires per-benchmark OBJECTIVES and BACKGROUNDS strings;
# both are looked up via the same ``args.benchmark`` key.
GEPA_EXTRA_DICTS = ("OBJECTIVES", "BACKGROUNDS")


# Avoid hitting any provider during import-time .env parsing: these
# baselines load `.env` for `MODEL_ID` but neither needs a real key
# at parse-time. Keep the env clean so import never tries to call a
# provider constructor.
os.environ.setdefault("MODEL_ID", "mock-model")
os.environ.setdefault("LLM_PROVIDER", "openai")
os.environ.setdefault("OPENAI_API_KEY", "sk-test-fake")


def _benchmark_choices(parser: ArgumentParser) -> set[str]:
    """Return the choices declared for the ``--benchmark`` argument."""
    for action in parser._actions:  # noqa: SLF001 — argparse public API gap
        if not isinstance(action, Action):
            continue
        if "--benchmark" in action.option_strings:
            return set(action.choices or [])
    raise AssertionError("runner has no --benchmark argument")


def _import_runner(dotted: str):
    return importlib.import_module(dotted)


@pytest.mark.parametrize("module_name", PROMPT_RUNNERS)
def test_default_prompts_covers_every_benchmark_choice(module_name, monkeypatch):
    """Every value in ``--benchmark`` choices must have a DEFAULT_PROMPTS entry.

    Catches the regression where a benchmark is added to ``choices=[...]``
    but not to ``DEFAULT_PROMPTS`` — the runner only fails at runtime
    inside ``load_initial_prompt`` with a misleading ``KeyError``.
    """
    runner = _import_runner(module_name)

    # parse_args() reads sys.argv; sub it out so building the parser is
    # safe even though parse_args won't be called.
    monkeypatch.setattr(sys, "argv", [module_name])
    # Some runners use parser construction with side effects; reach the
    # ``ArgumentParser`` via a parse_args call on a sentinel benchmark.
    # We bypass parsing entirely by reflecting on the module's
    # `parse_args` source: build the parser in-place by calling the
    # function and intercepting at the parser level.
    parser_holder: dict = {}
    real_parse_known_args = ArgumentParser.parse_known_args

    def _capture(self, *args, **kwargs):
        parser_holder["parser"] = self
        # Return a non-namespace value to short-circuit the rest of
        # parse_args — it will raise but we have what we need.
        raise _BreakOut

    class _BreakOut(Exception):
        pass

    monkeypatch.setattr(ArgumentParser, "parse_known_args", _capture)
    try:
        try:
            runner.parse_args()
        except _BreakOut:
            pass
    finally:
        monkeypatch.setattr(ArgumentParser, "parse_known_args", real_parse_known_args)

    parser = parser_holder.get("parser")
    assert parser is not None, f"{module_name}: could not capture argparse parser"

    choices = _benchmark_choices(parser)
    assert choices, f"{module_name}: --benchmark has no choices"

    default_prompts = getattr(runner, "DEFAULT_PROMPTS", None)
    assert isinstance(default_prompts, dict), (
        f"{module_name}: DEFAULT_PROMPTS missing or not a dict"
    )

    missing = sorted(choices - set(default_prompts))
    assert not missing, (
        f"{module_name}: --benchmark choices {missing!r} have no entry in "
        f"DEFAULT_PROMPTS. Add a one-sentence default prompt for each."
    )


def test_gepa_objectives_and_backgrounds_cover_every_benchmark_choice(monkeypatch):
    """GEPA ALSO looks up OBJECTIVES[args.benchmark] and BACKGROUNDS[args.benchmark]."""
    runner = _import_runner("gepa_repro.run_gepa_benchmark")
    monkeypatch.setattr(sys, "argv", ["gepa_repro.run_gepa_benchmark"])

    parser_holder: dict = {}
    real_parse_known_args = ArgumentParser.parse_known_args

    class _BreakOut(Exception):
        pass

    def _capture(self, *args, **kwargs):
        parser_holder["parser"] = self
        raise _BreakOut

    monkeypatch.setattr(ArgumentParser, "parse_known_args", _capture)
    try:
        try:
            runner.parse_args()
        except _BreakOut:
            pass
    finally:
        monkeypatch.setattr(ArgumentParser, "parse_known_args", real_parse_known_args)

    parser = parser_holder["parser"]
    choices = _benchmark_choices(parser)

    for dict_name in GEPA_EXTRA_DICTS:
        d = getattr(runner, dict_name, None)
        assert isinstance(d, dict), f"GEPA: {dict_name} missing or not a dict"
        missing = sorted(choices - set(d))
        assert not missing, (
            f"GEPA: --benchmark choices {missing!r} have no entry in {dict_name}. "
            f"Add a one-sentence string for each."
        )
