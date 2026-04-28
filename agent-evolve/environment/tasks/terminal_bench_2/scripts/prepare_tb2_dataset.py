#!/usr/bin/env python3
"""Prepare the terminal-bench-2 dataset locally.

Fetches the upstream ``laude-institute/terminal-bench-2`` repo (no
``registry.json`` — every top-level directory containing ``task.toml`` is a
task), copies each accepted task dir into this package's ``artifacts/tasks/``,
and writes JSONL + manifest under ``data/``.

Cross-distribution protocol (CelluarAgent project default):
    TB-2 is used as the held-out *test pool* — all 88 accepted tasks go
    into ``test_instances.jsonl`` and ``train_instances.jsonl`` is empty.
    TB-1 (sister benchmark, ``terminal_bench/``) is the *train pool*.
    Default ``--test-split -1`` (sentinel = all-to-test) produces this layout.

For paper-original TB-2-internal split pass ``--test-split 30``. TB-2 is
harder than TB-1 (SOTA ~82%, median ~42%), so a 30-of-88 held-out set is
statistically meaningful.

Usage (from project root):
    python agent-evolve/environment/tasks/terminal_bench_2/scripts/prepare_tb2_dataset.py
    python ...prepare_tb2_dataset.py --test-split -1 --seed 42

The resulting ``data/test_instances.jsonl`` is picked up automatically by
``run_terminal_bench_2.sh`` via the ``TB2_LOCAL_DATASET`` env var with
``TB2_SPLIT=test``.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import shutil
import subprocess
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MODULE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_UPSTREAM_REPO = "https://github.com/laude-institute/terminal-bench-2.git"
DEFAULT_BRANCH = "main"

# --- skip rules (mirror TB-1 ../terminal_bench/scripts/prepare_tb_dataset.py) -
INTERACTIVE_TAGS = {"interactive", "tmux", "repl"}
PRIVILEGED_TAGS = {"kernel", "qemu", "kvm", "virtualization", "privileged"}


# ----------------------------------------------------------------------------
# Git
# ----------------------------------------------------------------------------

def ensure_upstream(upstream_dir: Path, *, repo: str, branch: str) -> str:
    """Clone (or fetch) the upstream repo. Returns HEAD sha.

    Distinguishes three states for ``upstream_dir``:
    - missing → fresh shallow clone
    - exists + is a git repo → fetch+checkout, fall back to local HEAD on fetch failure
    - exists + NOT a git repo → fail loudly with remediation hint
    """
    if not upstream_dir.exists():
        upstream_dir.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Cloning %s (branch %s) → %s", repo, branch, upstream_dir)
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", branch, repo, str(upstream_dir)],
            check=True,
        )
    else:
        if not (upstream_dir / ".git").exists():
            raise RuntimeError(
                f"{upstream_dir} exists but is not a git repository. "
                f"Remove it and re-run, or pass --upstream-dir to a clean path."
            )
        logger.info("Fetching %s (branch %s)", repo, branch)
        try:
            subprocess.run(
                ["git", "-C", str(upstream_dir), "fetch", "--depth", "1", "origin", branch],
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            logger.warning(
                "git fetch failed (%s); falling back to local HEAD — "
                "dataset may be stale.", exc,
            )
        else:
            # Only attempt checkout if the fetch succeeded; a checkout failure
            # after a successful fetch implies local repo corruption and should
            # surface, not be masked as "stale".
            subprocess.run(
                ["git", "-C", str(upstream_dir), "checkout", "FETCH_HEAD"],
                check=True,
            )

    sha = subprocess.run(
        ["git", "-C", str(upstream_dir), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return sha


# ----------------------------------------------------------------------------
# Task discovery & parsing
# ----------------------------------------------------------------------------

def discover_task_ids(upstream_dir: Path) -> list[str]:
    """Every top-level dir containing ``task.toml`` is a task."""
    ids: list[str] = []
    for child in sorted(upstream_dir.iterdir()):
        if not child.is_dir():
            continue
        if child.name.startswith("."):
            continue
        if (child / "task.toml").is_file():
            ids.append(child.name)
    return ids


def parse_task_toml(task_dir: Path) -> dict[str, Any]:
    with (task_dir / "task.toml").open("rb") as f:
        return tomllib.load(f) or {}


# Top-level table sections we read from task.toml.
_TOML_TABLES = ("metadata", "environment", "verifier", "agent")


def _validate_section_types(toml_data: dict[str, Any]) -> str | None:
    """Return a human-readable detail string if any expected table section is
    present-but-not-a-table, else None.

    Tables that are absent from task.toml are fine (treated as empty). Only
    *present-but-wrong-type* sections are reported as schema errors so that
    malformed entries (e.g., ``metadata = []``) are quarantined into the
    skipped list instead of silently coerced and admitted.
    """
    bad: list[str] = []
    for section in _TOML_TABLES:
        if section in toml_data and not isinstance(toml_data[section], dict):
            bad.append(f"{section}: {type(toml_data[section]).__name__}")
    return ", ".join(bad) if bad else None


def _coerce_tag_list(value: Any) -> list[str]:
    """Coerce metadata.tags into a list[str]; tolerate scalar/non-list inputs.

    A malformed ``tags = "interactive"`` would otherwise turn ``set(meta["tags"])``
    into a set of *characters* and silently mis-classify skip reasons.
    """
    if isinstance(value, list):
        return [str(v) for v in value]
    if value is None:
        return []
    # Anything else (scalar string, dict, etc.) we treat as a single tag.
    return [str(value)]


def read_instruction(task_dir: Path, task_id: str) -> str:
    """Read instruction.md; tolerate missing/empty/non-UTF-8."""
    p = task_dir / "instruction.md"
    if not p.is_file():
        logger.warning("[%s] instruction.md missing", task_id)
        return ""
    try:
        text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        logger.warning("[%s] instruction.md not UTF-8 — re-reading with errors='replace'", task_id)
        text = p.read_text(encoding="utf-8", errors="replace")
    text = text.rstrip()
    if not text:
        logger.warning("[%s] instruction.md is empty", task_id)
    return text


def classify_skip(tag_list: list[str]) -> str | None:
    tags = set(tag_list)
    if tags & PRIVILEGED_TAGS:
        return "requires_privileged"
    if tags & INTERACTIVE_TAGS:
        return "interactive_tmux"
    return None


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def prepare(
    *,
    branch: str,
    repo: str,
    upstream_dir: Path,
    tasks_out: Path,
    data_out: Path,
    test_split: int,
    seed: int,
) -> None:
    data_out.mkdir(parents=True, exist_ok=True)
    tasks_out.mkdir(parents=True, exist_ok=True)

    sha = ensure_upstream(upstream_dir, repo=repo, branch=branch)
    ids = discover_task_ids(upstream_dir)
    if not ids:
        raise RuntimeError(f"No task.toml-bearing directories found under {upstream_dir}")
    logger.info("Discovered %d candidate tasks under %s", len(ids), upstream_dir)

    accepted: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for tid in ids:
        src = upstream_dir / tid
        if not src.is_dir():
            skipped.append({"task_id": tid, "reason": "missing_on_branch"})
            continue

        try:
            toml_data = parse_task_toml(src)
        except Exception as exc:
            skipped.append({
                "task_id": tid,
                "reason": "task_toml_parse_error",
                "detail": str(exc),
            })
            continue

        if not isinstance(toml_data, dict):
            skipped.append({
                "task_id": tid,
                "reason": "task_toml_schema_error",
                "detail": f"top-level is {type(toml_data).__name__}, expected table",
            })
            continue

        bad = _validate_section_types(toml_data)
        if bad:
            skipped.append({
                "task_id": tid,
                "reason": "task_toml_schema_error",
                "detail": bad,
            })
            continue

        meta = toml_data.get("metadata") or {}
        env_section = toml_data.get("environment") or {}
        verifier_section = toml_data.get("verifier") or {}
        agent_section = toml_data.get("agent") or {}
        tag_list = _coerce_tag_list(meta.get("tags"))

        # Skip-by-tags first (cheap).
        reason = classify_skip(tag_list)
        if reason:
            skipped.append({"task_id": tid, "reason": reason})
            continue

        if not (src / "environment" / "Dockerfile").is_file():
            skipped.append({"task_id": tid, "reason": "missing_dockerfile"})
            continue

        if not (src / "tests" / "test.sh").is_file() or not (src / "tests" / "test_outputs.py").is_file():
            skipped.append({"task_id": tid, "reason": "missing_tests"})
            continue

        docker_image = env_section.get("docker_image")
        if not docker_image:
            skipped.append({"task_id": tid, "reason": "missing_docker_image"})
            continue

        instruction = read_instruction(src, tid)

        dst = tasks_out / tid
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)

        # env.py::_resolve_task_dir handles both relative (joined onto
        # MODULE_DIR) and absolute paths. Prefer relative when dst lives under
        # MODULE_DIR; otherwise store absolute so a custom --tasks-out outside
        # the module still works.
        try:
            task_dir_str = str(dst.relative_to(MODULE_DIR))
        except ValueError:
            task_dir_str = str(dst.resolve())

        accepted.append({
            "task_id": tid,
            "task_dir": task_dir_str,
            "instruction": instruction,
            "difficulty": str(meta.get("difficulty", "")),
            "category": str(meta.get("category", "")),
            "tags": tag_list,
            "docker_image": str(docker_image),
            "build_timeout_sec": float(env_section.get("build_timeout_sec", 600.0)),
            "verifier_timeout_sec": float(verifier_section.get("timeout_sec", 900.0)),
            "agent_timeout_sec": float(agent_section.get("timeout_sec", 900.0)),
            "cpus": int(env_section.get("cpus", 1)),
            "memory": str(env_section.get("memory", "2G")),
            "storage": str(env_section.get("storage", "10G")),
            "skip_reason": None,
        })

    # Sentinel: -1 means all-to-test (cross-distribution mode where TB-2 is
    # held-out eval pool and TB-1 is train pool — see module docstring).
    if test_split < 0:
        test_split = len(accepted)
    # Seeded shuffle → disjoint split. Mirrors TB-1 prepare exactly.
    test_split = max(0, min(test_split, len(accepted)))
    rng = random.Random(seed)
    order = list(range(len(accepted)))
    rng.shuffle(order)
    train_idx = order[: len(accepted) - test_split]
    test_idx = order[len(accepted) - test_split:]
    train = [accepted[i] for i in train_idx]
    test = [accepted[i] for i in test_idx]

    _write_jsonl(data_out / "train_instances.jsonl", train)
    _write_jsonl(data_out / "test_instances.jsonl", test)

    train_ids = [row["task_id"] for row in train]
    test_ids = [row["task_id"] for row in test]
    overlap = set(train_ids) & set(test_ids)
    if overlap:
        raise RuntimeError(f"train/test overlap detected (bug): {sorted(overlap)}")

    manifest = {
        "subset": "terminal-bench-2",
        "upstream_repo": repo,
        "upstream_branch": branch,
        "upstream_commit": sha,
        "count_accepted": len(accepted),
        "count_skipped": len(skipped),
        "split": {
            "seed": seed,
            "scheme": "seeded_shuffle_disjoint",
            "train_size": len(train),
            "test_size": len(test),
            "same_pool_disjoint": True,
            "train_ids": train_ids,
            "test_ids": test_ids,
        },
        "skipped": skipped,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (data_out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    logger.info(
        "done — accepted=%d (train=%d test=%d) skipped=%d seed=%d → %s",
        len(accepted), len(train), len(test), len(skipped), seed, data_out,
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=DEFAULT_UPSTREAM_REPO)
    parser.add_argument("--branch", default=DEFAULT_BRANCH)
    parser.add_argument("--upstream-dir", default=str(MODULE_DIR / "artifacts" / "upstream"))
    parser.add_argument("--tasks-out", default=str(MODULE_DIR / "artifacts" / "tasks"))
    parser.add_argument("--data-out", default=str(MODULE_DIR / "data"))
    parser.add_argument(
        "--test-split", type=int, default=-1,
        help=("Number of tasks reserved for held-out test split. Default -1 "
              "(sentinel) puts ALL tasks into TEST pool — this matches the "
              "cross-distribution protocol (TB-2 = held-out test pool, paired "
              "with TB-1 as train pool). For paper-original TB-2-internal split, "
              "pass a positive integer (e.g. 30; TB-2 SOTA ~82%%, median ~42%%, "
              "so 30-of-88 held-out is statistically meaningful)."),
    )
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for the train/test shuffle (default 42).")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    prepare(
        branch=args.branch,
        repo=args.repo,
        upstream_dir=Path(args.upstream_dir),
        tasks_out=Path(args.tasks_out),
        data_out=Path(args.data_out),
        test_split=args.test_split,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
