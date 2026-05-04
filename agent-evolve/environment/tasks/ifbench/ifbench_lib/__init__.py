"""Vendored Allen AI IFBench verifier code.

This is a slightly-modified copy of the upstream ``IFBench`` repository
(https://github.com/allenai/IFBench, Apache-2.0). Only the imports were
changed from absolute to relative so the modules load as a package; all
verification logic is untouched so scoring remains bit-identical to the
official harness.

Modules:
    - ``instructions``           — 58 OOD constraint checker classes
    - ``instructions_registry``  — instruction-id → class mapping
    - ``instructions_util``      — shared NLTK / tokenisation helpers
    - ``evaluation_lib``         — strict / loose accuracy evaluators

To re-sync with upstream after the next release:
    1. Copy the four modules from upstream's repo root.
    2. Replace each ``import instructions[…]`` with ``from . import …``.
    3. Re-run the package tests to make sure nothing regressed.
"""

from . import evaluation_lib, instructions, instructions_registry, instructions_util

__all__ = [
    "evaluation_lib",
    "instructions",
    "instructions_registry",
    "instructions_util",
]
