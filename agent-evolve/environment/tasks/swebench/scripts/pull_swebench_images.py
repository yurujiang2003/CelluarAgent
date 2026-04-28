#!/usr/bin/env python3
"""Pre-pull all Docker images required by a local SWE-Bench training dataset.

Reads ``train_instances.jsonl`` and optionally ``test_instances.jsonl``
(produced by prepare_swebench_dataset.py),
derives the Docker image name for each instance, and pulls them with
progress tracking, resume support, and optional parallelism.

Optionally pre-builds the evaluation harness images via
``swebench.harness.prepare_images`` (``--prepare-eval-images``).

Usage:
    python agent-evolve/environment/tasks/swebench/scripts/pull_swebench_images.py \\
        --dataset-path agent-evolve/environment/tasks/swebench/data/

    # Resume after interruption (reads pull_progress.json):
    python agent-evolve/environment/tasks/swebench/scripts/pull_swebench_images.py \\
        --dataset-path agent-evolve/environment/tasks/swebench/data/

    # Parallel pulls + evaluation images:
    python agent-evolve/environment/tasks/swebench/scripts/pull_swebench_images.py \\
        --dataset-path agent-evolve/environment/tasks/swebench/data/ \\
        --workers 4 --prepare-eval-images
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
# Parent of scripts/ is the swebench task package root.
SWEBENCH_TASK_DIR = SCRIPT_DIR.parent
DEFAULT_DATA_DIR = SWEBENCH_TASK_DIR / "data"

DOCKER_EXECUTABLE = os.getenv("SWEBENCH_DOCKER_EXECUTABLE", "docker")


def _docker_preflight() -> None:
    """Exit with a clear message if the Docker daemon is unreachable or forbidden."""
    try:
        r = subprocess.run(
            [DOCKER_EXECUTABLE, "info"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except FileNotFoundError:
        print(
            f"ERROR: '{DOCKER_EXECUTABLE}' not found. Install Docker and ensure it is on PATH,\n"
            "or set SWEBENCH_DOCKER_EXECUTABLE to the full path of the docker CLI.",
            file=sys.stderr,
        )
        sys.exit(1)
    except subprocess.TimeoutExpired:
        print("ERROR: docker info timed out. Is the Docker daemon running?", file=sys.stderr)
        sys.exit(1)

    if r.returncode == 0:
        return

    err = ((r.stderr or "") + (r.stdout or "")).lower()
    if "permission denied" in err or "connect" in err and "docker.sock" in err:
        print(
            "ERROR: Cannot access the Docker daemon (permission denied on /var/run/docker.sock).\n\n"
            "Fix (pick one):\n"
            "  1) Add your user to the docker group, then log out and back in:\n"
            "       sudo usermod -aG docker \"$USER\"\n"
            "       newgrp docker   # or reboot / re-login\n"
            "  2) Or run this script with sudo (not recommended for daily use).\n\n"
            "Verify:  docker info",
            file=sys.stderr,
        )
    else:
        tail = (r.stderr or r.stdout or "(no output)")[-800:]
        print(f"ERROR: docker info failed (exit {r.returncode}):\n{tail}", file=sys.stderr)
    sys.exit(1)


# ---------------------------------------------------------------------------
# Image name derivation (mirrors docker_utils.get_swebench_docker_image_name)
# ---------------------------------------------------------------------------

def get_image_name(instance: dict[str, Any]) -> str:
    image_name = instance.get("image_name") or instance.get("docker_image")
    if image_name is None:
        iid = instance["instance_id"]
        id_docker_compatible = iid.replace("__", "_1776_")
        image_name = f"docker.io/swebench/sweb.eval.x86_64.{id_docker_compatible}:latest".lower()
    return image_name


def image_exists_locally(image: str) -> bool:
    r = subprocess.run(
        [DOCKER_EXECUTABLE, "image", "inspect", image],
        capture_output=True, text=True, timeout=60, check=False,
    )
    return r.returncode == 0


# ---------------------------------------------------------------------------
# Progress tracking
# ---------------------------------------------------------------------------

class PullProgress:
    """Persists pull status per image so interrupted runs can resume."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, str] = {}
        if path.exists():
            try:
                self.data = json.loads(path.read_text())
            except Exception:
                self.data = {}

    def status(self, image: str) -> str:
        return self.data.get(image, "pending")

    def set(self, image: str, status: str) -> None:
        self.data[image] = status
        self._save()

    def _save(self) -> None:
        self.path.write_text(json.dumps(self.data, indent=2))

    def verify_done_images(self) -> int:
        """Re-check images marked 'done'; reset to 'pending' if missing locally."""
        reset_count = 0
        for image, status in list(self.data.items()):
            if status != "done":
                continue
            if not image_exists_locally(image):
                self.data[image] = "pending"
                reset_count += 1
        if reset_count:
            self._save()
        return reset_count

    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for s in self.data.values():
            counts[s] = counts.get(s, 0) + 1
        return counts


# ---------------------------------------------------------------------------
# Pull logic
# ---------------------------------------------------------------------------

def pull_image(
    image: str,
    *,
    retries: int = 5,
    timeout: int = 3600,
) -> tuple[str, bool, str]:
    """Pull a single image with retries. Returns (image, success, message)."""
    if image_exists_locally(image):
        return image, True, "already local"

    last_error = ""
    for attempt in range(1, retries + 1):
        try:
            result = subprocess.run(
                [DOCKER_EXECUTABLE, "pull", image],
                capture_output=True, text=True,
                timeout=timeout, check=False,
            )
            if result.returncode == 0:
                return image, True, "pulled"
            combined = ((result.stderr or "") + "\n" + (result.stdout or "")).strip()
            last_error = combined[-500:] or "(no output)"
        except subprocess.TimeoutExpired:
            last_error = f"timed out after {timeout}s"

        if attempt < retries:
            delay = min(120, 5 * attempt)
            time.sleep(delay)

    return image, False, last_error


def pull_all(
    instances: list[dict[str, Any]],
    *,
    progress: PullProgress,
    workers: int = 1,
    retries: int = 5,
    timeout: int = 3600,
) -> None:
    """Pull Docker images for all instances with progress tracking."""
    image_to_ids: dict[str, list[str]] = {}
    for inst in instances:
        img = get_image_name(inst)
        image_to_ids.setdefault(img, []).append(inst["instance_id"])

    images = list(image_to_ids.keys())
    total = len(images)

    to_pull = [img for img in images if progress.status(img) != "done"]
    already_done = total - len(to_pull)
    if already_done:
        print(f"  Resuming: {already_done}/{total} images already done.")

    if not to_pull:
        print("  All images already pulled.")
        return

    done_count = already_done
    fail_count = 0

    def _do_pull(img: str) -> tuple[str, bool, str]:
        progress.set(img, "pulling")
        return pull_image(img, retries=retries, timeout=timeout)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_do_pull, img): img for img in to_pull}
        for fut in as_completed(futures):
            img, ok, msg = fut.result()
            if ok:
                progress.set(img, "done")
                done_count += 1
                print(f"  [{done_count}/{total}] OK   {img}  ({msg})")
            else:
                progress.set(img, "failed")
                fail_count += 1
                print(f"  [{done_count + fail_count}/{total}] FAIL {img}")
                print(f"         {msg[:200]}")

    print(f"\nPull complete: {done_count} done, {fail_count} failed, {total} total")
    if fail_count:
        failed = [img for img, s in progress.data.items() if s == "failed"]
        print("Failed images:")
        for img in failed:
            print(f"  - {img}")


# ---------------------------------------------------------------------------
# Eval image preparation
# ---------------------------------------------------------------------------

def prepare_eval_images(
    manifest: dict[str, Any],
    *,
    selected_keys: set[str] | None = None,
) -> None:
    """Pre-build harness evaluation images via swebench.harness.prepare_images.

    Supports any number of top-level groups in the manifest (``train``,
    ``test``, ``ood_test``, ...).  Groups that share the same
    ``(dataset_path, split)`` are merged into one call to avoid redundant
    dataset loads.  Subset groups (``val``, ``ood_val``) are skipped — their
    IDs are already covered by the parent group.
    """
    try:
        from swebench.harness import prepare_images  # type: ignore[import-untyped]
    except ImportError:
        print(
            "WARNING: swebench package not installed — skipping eval image preparation.\n"
            "  Install with: pip install swebench",
            file=sys.stderr,
        )
        return

    def _run(dataset_name: str, split: str, instance_ids: list[str]) -> None:
        if not instance_ids:
            return
        uniq = list(dict.fromkeys(instance_ids))
        print(f"\nPreparing evaluation images for {len(uniq)} instances ...")
        print(f"  dataset={dataset_name}  split={split}")
        prepare_images.main(
            dataset_name=dataset_name,
            split=split,
            instance_ids=uniq,
            max_workers=4,
            force_rebuild=False,
            open_file_limit=8192,
        )

    # Collect every group with a dataset_path + instance_ids, skipping subset
    # groups (val / ood_val) whose IDs are already in their parent unless the
    # caller explicitly selected those files via --dataset-files.
    groups: list[tuple[str, str, list[str]]] = []
    for key, g in manifest.items():
        if not isinstance(g, dict):
            continue
        if selected_keys is not None and key not in selected_keys:
            continue
        if g.get("subset_of") and (selected_keys is None or key not in selected_keys):
            continue
        dp = g.get("dataset_path")
        ids = list(g.get("instance_ids") or [])
        if not dp or not ids:
            continue
        sp = g.get("split", "test")
        groups.append((dp, sp, ids))

    if not groups:
        # Legacy single-split manifest.
        dp = manifest.get("dataset_path", "princeton-nlp/SWE-bench_Lite")
        sp = manifest.get("split", "test")
        ids = list(manifest.get("sampled_ids") or [])
        _run(dp, sp, ids)
        print("Evaluation image preparation complete.")
        return

    # Merge groups that share the same (dataset_path, split).
    merged: dict[tuple[str, str], list[str]] = {}
    for dp, sp, ids in groups:
        merged.setdefault((dp, sp), []).extend(ids)

    for (dp, sp), ids in merged.items():
        _run(dp, sp, ids)
    print("Evaluation image preparation complete.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pre-pull Docker images for a local SWE-Bench training dataset.",
    )
    parser.add_argument(
        "--dataset-path", type=str, default=None,
        help="Path to directory containing train_instances.jsonl (and optional test_instances.jsonl). "
             "Default: <swebench>/data/",
    )
    parser.add_argument(
        "--dataset-files", nargs="+", default=None,
        help=(
            "Specific *_instances.jsonl files to pull images for. "
            "Example: --dataset-files val_instances.jsonl ood_val_instances.jsonl. "
            "Default: all known SWE-Bench split files under --dataset-path."
        ),
    )
    parser.add_argument("--workers", type=int, default=1, help="Parallel pull workers. Default: 1")
    parser.add_argument("--retries", type=int, default=5, help="Retries per image. Default: 5")
    parser.add_argument("--timeout", type=int, default=6000, help="Timeout per pull attempt (s). Default: 3600")
    parser.add_argument(
        "--progress-file", type=str, default=None,
        help="Path to progress JSON file. Default: <dataset-path>/pull_progress.json",
    )
    parser.add_argument(
        "--prepare-eval-images", action="store_true",
        help="Also pre-build swebench harness evaluation images.",
    )
    args = parser.parse_args()

    _docker_preflight()

    data_dir = Path(args.dataset_path) if args.dataset_path else DEFAULT_DATA_DIR
    manifest_path = data_dir / "manifest.json"

    known_files = (
        "train_instances.jsonl",
        "test_instances.jsonl",
        "ood_test_instances.jsonl",
    )
    selected_files: list[str]
    if args.dataset_files:
        selected_files = []
        for item in args.dataset_files:
            selected_files.extend(part for part in item.split(",") if part)
    else:
        selected_files = [
            "train_instances.jsonl",
            "test_instances.jsonl",
            "val_instances.jsonl",
            "ood_test_instances.jsonl",
            "ood_val_instances.jsonl",
        ]

    if not any((data_dir / f).exists() for f in selected_files):
        print(
            f"ERROR: none of {selected_files} found in {data_dir}.\n"
            "Run environment/tasks/swebench/scripts/prepare_swebench_dataset.py or "
            "resplit_swebench_dataset.py first.",
            file=sys.stderr,
        )
        sys.exit(1)

    def _load_jsonl(path: Path) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        if not path.exists():
            return rows
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    # Pick up every selected top-level *_instances.jsonl file.  By default we
    # include all known split files; use --dataset-files to pull only a subset.
    jsonl_files = selected_files

    loaded: dict[str, int] = {}
    by_id: dict[str, dict[str, Any]] = {}
    for fname in jsonl_files:
        rows = _load_jsonl(data_dir / fname)
        if rows:
            loaded[fname] = len(rows)
            for inst in rows:
                by_id.setdefault(inst["instance_id"], inst)

    instances = list(by_id.values())
    for fname, n in loaded.items():
        print(f"Loaded {n:>4d} rows from {fname}")
    print(f"Unique instances for image pull: {len(instances)}")

    unique_images = {get_image_name(inst) for inst in instances}
    print(f"Unique Docker images to pull: {len(unique_images)}")

    progress_path = Path(args.progress_file) if args.progress_file else data_dir / "pull_progress.json"
    progress = PullProgress(progress_path)

    stale = progress.verify_done_images()
    if stale:
        print(f"  Verified local images: {stale} marked 'done' but missing locally — reset to pending.")

    pull_all(
        instances,
        progress=progress,
        workers=args.workers,
        retries=args.retries,
        timeout=args.timeout,
    )

    if args.prepare_eval_images:
        manifest: dict[str, Any] = {}
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text())
            except Exception:
                pass
        selected_keys = {
            fname.removesuffix("_instances.jsonl")
            for fname in selected_files
            if fname.endswith("_instances.jsonl")
        }
        prepare_eval_images(
            manifest,
            selected_keys=selected_keys if args.dataset_files else None,
        )


if __name__ == "__main__":
    main()
