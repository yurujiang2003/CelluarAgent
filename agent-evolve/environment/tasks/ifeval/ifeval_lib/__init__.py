"""Vendored Google IFEval verifier code.

This is a minimally-modified copy of the upstream
``google-research/google-research`` ``instruction_following_eval``
package (Apache-2.0). Only the imports were changed from absolute to
relative so the modules load as a sub-package, plus a small NLTK
resource cache helper was added (mirroring the IFBench wrapper) so
subprocess workers can run offline once the cache is warmed.

All verification logic is untouched, so scoring stays bit-identical to
the official ``evaluation_main.py`` harness.

Modules:
    - ``instructions``           — 25 IFEval constraint checker classes
    - ``instructions_registry``  — instruction-id → class mapping +
                                   conflict matrix
    - ``instructions_util``      — shared NLTK / tokenisation helpers
    - ``evaluation_lib``         — strict / loose accuracy evaluators

To re-sync with upstream after a future release:
    1. Copy the four modules from
       ``google-research/google-research/instruction_following_eval``.
    2. Replace each
       ``from instruction_following_eval import …`` with
       ``from . import …``.
    3. Re-add the ``_NLTK_DATA_DIR`` block + ``download_nltk_resources``
       helper at the top of ``instructions_util.py`` (see git diff).
    4. Re-run the package tests to make sure nothing regressed.
"""

from . import evaluation_lib, instructions, instructions_registry, instructions_util

__all__ = [
    "evaluation_lib",
    "instructions",
    "instructions_registry",
    "instructions_util",
]
