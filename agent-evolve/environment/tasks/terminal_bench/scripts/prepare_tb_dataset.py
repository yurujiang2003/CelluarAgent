#!/usr/bin/env python3
"""Prepare the terminal-bench-core v0.1.1 dataset locally.

Fetches the upstream ``dataset/terminal-bench-core/v0.1.x`` branch, parses
``registry.json`` for the 80-task ``terminal-bench-core@0.1.1`` subset, copies
each task dir into this package's ``artifacts/tasks/``, and writes a JSONL
manifest to ``data/``.

Usage (from project root):
    python agent-evolve/environment/tasks/terminal_bench/scripts/prepare_tb_dataset.py
    python ...prepare_tb_dataset.py --version 0.1.1 --test-split 0

The resulting ``data/train_instances.jsonl`` is picked up automatically by
``run_terminal_bench.sh`` via the ``TB_LOCAL_DATASET`` env var.

Cross-distribution protocol (CelluarAgent project default):
    TB-1 is used as the *train pool* — all 77 tasks go into
    ``train_instances.jsonl`` and ``test_instances.jsonl`` is empty.
    TB-2 (sister benchmark, ``terminal_bench_2/``) is the held-out *test pool*.
    Default ``--test-split 0`` produces this layout. For paper-original
    TB-1-internal split pass ``--test-split 20``.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

MODULE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_UPSTREAM_REPO = "https://github.com/laude-institute/terminal-bench.git"

# --- skip rules (see design §7) ---------------------------------------------
INTERACTIVE_TAGS = {"interactive", "tmux", "repl"}
PRIVILEGED_TAGS = {"kernel", "qemu", "kvm", "virtualization", "privileged"}
PRIVILEGED_COMPOSE_HINTS = ("privileged: true", "/dev/kvm", "SYS_ADMIN")

# Known same-shell tasks (flagged, not skipped by default).
SAME_SHELL_TASK_IDS = {"jupyter-notebook-server", "simple-sheets-put"}


# ----------------------------------------------------------------------------
# Git
# ----------------------------------------------------------------------------

def ensure_upstream(upstream_dir: Path, *, repo: str, branch: str) -> str:
    """Clone (or fetch) the upstream dataset branch. Returns HEAD sha."""
    if not upstream_dir.exists():
        upstream_dir.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Cloning %s (branch %s) → %s", repo, branch, upstream_dir)
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", branch, repo, str(upstream_dir)],
            check=True,
        )
    else:
        logger.info("Fetching %s (branch %s)", repo, branch)
        subprocess.run(
            ["git", "-C", str(upstream_dir), "fetch", "--depth", "1", "origin", branch],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(upstream_dir), "checkout", "FETCH_HEAD"],
            check=True,
        )

    sha = subprocess.run(
        ["git", "-C", str(upstream_dir), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return sha


def locate_registry(upstream_dir: Path) -> Path:
    """Pull ``registry.json`` fresh from ``origin/main`` every call.

    registry.json lives on main; the dataset branches don't carry it. We write
    a copy into ``upstream_dir/registry.json`` so downstream can read it as a
    regular file, but we never trust an on-disk copy from a previous run —
    task_id_subset for a pinned version is stable, but if upstream ever bumps
    anything (new version, renamed task) a cached copy would silently serve
    stale data. Fetch + git-show is tiny and effectively free.
    """
    logger.info("Fetching registry.json fresh from origin/main")
    subprocess.run(
        ["git", "-C", str(upstream_dir), "fetch", "--depth", "1", "origin", "main"],
        check=True,
    )
    # After a shallow fetch of a single branch, the canonical ref is FETCH_HEAD
    # (origin/main is not created when the initial clone targeted a different branch).
    result = subprocess.run(
        ["git", "-C", str(upstream_dir), "show", "FETCH_HEAD:registry.json"],
        capture_output=True, text=True, check=True,
    )
    out = upstream_dir / "registry.json"
    out.write_text(result.stdout)
    return out


def find_subset(registry_path: Path, *, name: str, version: str) -> dict[str, Any]:
    entries = json.loads(registry_path.read_text())
    for e in entries:
        if e.get("name") == name and e.get("version") == version:
            return e
    raise ValueError(
        f"No entry with name={name!r} version={version!r} in {registry_path}; "
        f"available versions: {[e.get('version') for e in entries if e.get('name') == name]}"
    )


# ----------------------------------------------------------------------------
# Task parsing
# ----------------------------------------------------------------------------

def parse_task_yaml(task_dir: Path) -> dict[str, Any]:
    yaml_path = task_dir / "task.yaml"
    with yaml_path.open() as f:
        return yaml.safe_load(f) or {}


def classify_skip(task_id: str, meta: dict[str, Any], compose_text: str) -> str | None:
    tags = set(meta.get("tags") or [])
    if tags & PRIVILEGED_TAGS:
        return "requires_privileged"
    if any(hint in compose_text for hint in PRIVILEGED_COMPOSE_HINTS):
        return "requires_privileged"
    if tags & INTERACTIVE_TAGS:
        return "interactive_tmux"
    if task_id.startswith("play-zork"):
        return "interactive_tmux"
    # Same-shell tests require persistent agent-side shell state, which our
    # stateless `docker compose exec` cannot provide. Skip in Phase-1; revisit
    # when a persistent-session model lands.
    if bool(meta.get("run_tests_in_same_shell")):
        return "same_shell_required"
    return None


def detect_services(compose_text: str) -> list[str]:
    services: list[str] = []
    try:
        data = yaml.safe_load(compose_text) or {}
        services = sorted((data.get("services") or {}).keys())
    except Exception:
        pass
    return services or ["client"]


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def prepare(
    *,
    version: str,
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
    registry_path = locate_registry(upstream_dir)
    subset = find_subset(registry_path, name="terminal-bench-core", version=version)

    ids: list[str] = subset.get("task_id_subset") or []
    if not ids:
        raise RuntimeError(f"subset {version} has no task_id_subset")
    logger.info("subset=%s version=%s tasks=%d", subset.get("name"), version, len(ids))

    # Dataset branch has tasks under ``dataset_path`` (./dataset for v0.1.x, ./tasks on main).
    dataset_path = subset.get("dataset_path", "./tasks").lstrip("./").rstrip("/")
    src_tasks_root = upstream_dir / dataset_path
    if not src_tasks_root.is_dir():
        raise FileNotFoundError(f"dataset_path {src_tasks_root} missing on branch {branch}")

    accepted: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for tid in ids:
        src = src_tasks_root / tid
        if not src.is_dir():
            skipped.append({"task_id": tid, "reason": "missing_on_branch"})
            continue

        try:
            meta = parse_task_yaml(src)
        except Exception as exc:
            skipped.append({"task_id": tid, "reason": f"task_yaml_parse_error:{exc}"})
            continue

        compose_path = src / "docker-compose.yaml"
        compose_text = compose_path.read_text() if compose_path.exists() else ""
        if not compose_text:
            skipped.append({"task_id": tid, "reason": "missing_docker_compose"})
            continue

        reason = classify_skip(tid, meta, compose_text)
        if reason and not os.getenv("TB_ALLOW_SKIPPED"):
            skipped.append({"task_id": tid, "reason": reason})
            continue

        dst = tasks_out / tid
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)

        services = detect_services(compose_text)
        accepted.append({
            "task_id": tid,
            "task_dir": str(dst.relative_to(MODULE_DIR)),
            "instruction": meta.get("instruction", ""),
            "difficulty": meta.get("difficulty", ""),
            "category": meta.get("category", ""),
            "tags": list(meta.get("tags") or []),
            "parser_name": meta.get("parser_name", "pytest"),
            "max_agent_timeout_sec": float(meta.get("max_agent_timeout_sec", 900.0)),
            "max_test_timeout_sec": float(meta.get("max_test_timeout_sec", 180.0)),
            "run_tests_in_same_shell": bool(meta.get("run_tests_in_same_shell", False)),
            "services": services,
            "same_shell_flag": tid in SAME_SHELL_TASK_IDS or bool(meta.get("run_tests_in_same_shell")),
            "skip_reason": None,
        })

    # Seeded shuffle → disjoint split. Matches swebench prepare convention
    # (prepare_swebench_dataset.py): reproducible, auditable, no overlap.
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
    # Assert-level safety net: sets MUST be disjoint by construction.
    overlap = set(train_ids) & set(test_ids)
    if overlap:
        raise RuntimeError(f"train/test overlap detected (bug): {sorted(overlap)}")

    manifest = {
        "subset": f"core-v{version}",
        "upstream_repo": repo,
        "upstream_branch": branch,
        "upstream_commit": sha,
        "registry_dataset_path": dataset_path,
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
    parser.add_argument("--version", default="0.1.1")
    parser.add_argument("--branch", default="dataset/terminal-bench-core/v0.1.x")
    parser.add_argument("--repo", default=DEFAULT_UPSTREAM_REPO)
    parser.add_argument("--upstream-dir", default=str(MODULE_DIR / "artifacts" / "upstream"))
    parser.add_argument("--tasks-out", default=str(MODULE_DIR / "artifacts" / "tasks"))
    parser.add_argument("--data-out", default=str(MODULE_DIR / "data"))
    parser.add_argument("--test-split", type=int, default=0,
                        help="Number of tasks reserved for held-out test split. "
                             "Default 0 means ALL tasks go into train pool — this matches "
                             "the cross-distribution protocol (TB-1 = train pool, paired "
                             "with TB-2 as held-out test pool). For paper-original "
                             "TB-1-internal split, pass a positive integer (e.g. 20).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for the train/test shuffle (default 42).")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    prepare(
        version=args.version,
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
