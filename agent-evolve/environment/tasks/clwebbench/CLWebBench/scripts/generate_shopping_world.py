"""Top-level shopping world generator wrapper.

The shopping benchmark now uses the declarative authoring compiler in
``scripts/build_shopping_world_v2.py``.  The runtime artifacts are unchanged:
the compiler still writes the same JSON/YAML files consumed by the site and
evaluator.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

STAGE_TO_SCRIPTS = {
    "catalog": [
        "scripts/build_shopping_world_v2.py",
    ],
    "tasks": [
        "scripts/build_shopping_world_v2.py",
    ],
}


def _run(script_rel: str) -> None:
    script_path = ROOT / script_rel
    subprocess.run([sys.executable, str(script_path)], cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["catalog", "tasks", "all"],
        default="all",
    )
    args = parser.parse_args()

    # The v2 compiler emits catalog + tasks atomically so cross-file audits
    # run on one coherent world.  Keep the old stage flag for CLI stability.
    script = STAGE_TO_SCRIPTS["catalog"][0]
    print(f"[shopping-world] running {script}")
    _run(script)


if __name__ == "__main__":
    main()
