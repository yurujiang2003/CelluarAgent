"""
Batched parallel SeaBench evaluator.

Runs each task as a separate run_iccl_sweep subprocess (--no-parallel, iso policy).
ThreadPoolExecutor distributes tasks across server URLs for concurrency.
"""
from __future__ import annotations

import csv
import hashlib
import os
import random
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

_SEABENCH_ROOT = Path(__file__).resolve().parents[2]  # scripts/baselines/ -> SeaBench/


def _run_one_task(
    *,
    task_id: str,
    server_url: str,
    model_key: str,
    prepend_path: str,
    exp_root: str,
    env: str = "corpdesk",
    pack_prefix: str = "corpdesk_v1_",
    max_steps: int = 60,
    axtree_max_lines: int = 5,
    reward_mode: str = "fractional",
    run_name: str = "eval",
) -> dict:
    run_env = os.environ.copy()
    run_env["ICCL_SYSTEM_PROMPT_PREPEND_FILE"] = prepend_path
    run_env["PYTHONPATH"] = str(_SEABENCH_ROOT) + os.pathsep + run_env.get("PYTHONPATH", "")
    if run_env.get("CONDA_PREFIX"):
        conda_lib = os.path.join(run_env["CONDA_PREFIX"], "lib")
        run_env["LD_LIBRARY_PATH"] = conda_lib + os.pathsep + run_env.get("LD_LIBRARY_PATH", "")

    task_exp_root = os.path.join(exp_root, task_id.replace("/", "_"))
    os.makedirs(task_exp_root, exist_ok=True)

    cmd = [
        sys.executable, "-m", "cwb.agentlab.run_iccl_sweep",
        "--server-url", server_url,
        "--server-urls", server_url,
        "--env", env,
        "--pack-prefix", pack_prefix,
        "--model-key", model_key,
        "--max-steps", str(max_steps),
        "--headless",
        "--no-parallel",
        "--history-policies", "iso",
        "--history-axtree-max-lines", str(axtree_max_lines),
        "--reward-mode", reward_mode,
        "--memory-strategy", "raw_history",
        "--memory-options", "{}",
        "--task-ids-list", task_id,
        "--run-name", run_name,
        "--exp-root", task_exp_root,
    ]

    try:
        proc = subprocess.run(
            cmd, env=run_env, cwd=str(_SEABENCH_ROOT),
            capture_output=True, text=True, timeout=600,
        )
        if proc.returncode != 0:
            stderr_tail = proc.stderr[-300:] if proc.stderr else ""
            print(f"  [eval] {task_id} rc={proc.returncode}: {stderr_tail}", flush=True)
    except subprocess.TimeoutExpired:
        print(f"  [eval] {task_id} timeout", flush=True)
        return {"task_id": task_id, "reward": 0.0, "error": "timeout"}
    except Exception as exc:
        print(f"  [eval] {task_id} error: {exc}", flush=True)
        return {"task_id": task_id, "reward": 0.0, "error": str(exc)}

    reward = _read_reward(task_exp_root, task_id)
    return {"task_id": task_id, "reward": reward}


def _read_reward(exp_root: str, task_id: str) -> float:
    """Scan exp_root for sweep_curves.csv and return reward for task_id."""
    for csv_path in Path(exp_root).rglob("sweep_curves.csv"):
        try:
            with csv_path.open(encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    if row.get("task_id", "").strip() == task_id:
                        return float(row.get("reward", 0.0))
        except Exception:
            continue
    return 0.0


class SeaBenchEvaluator:
    """
    Parallel batched evaluator for SeaBench (corpdesk by default).

    Parameters
    ----------
    server_urls : list[str]
        ICCL server URLs. Tasks round-robin across URLs.
    model_key : str
        OpenRouter model identifier.
    batch_size : int
        Max concurrent task evaluations (ThreadPoolExecutor workers).
    mock : bool
        Return deterministic hash-based rewards without calling ICCL.
    """

    def __init__(
        self,
        server_urls: list[str],
        model_key: str,
        batch_size: int = 15,
        env: str = "corpdesk",
        pack_prefix: str = "corpdesk_v1_",
        max_steps: int = 60,
        axtree_max_lines: int = 5,
        reward_mode: str = "fractional",
        mock: bool = False,
    ):
        self.server_urls = server_urls
        self.model_key = model_key
        self.batch_size = batch_size
        self.env = env
        self.pack_prefix = pack_prefix
        self.max_steps = max_steps
        self.axtree_max_lines = axtree_max_lines
        self.reward_mode = reward_mode
        self.mock = mock

    def evaluate(
        self,
        prompt_content: str,
        task_ids: list[str],
        run_name: str = "eval",
    ) -> dict[str, float]:
        if self.mock:
            return self._mock_evaluate(prompt_content, task_ids)

        with tempfile.TemporaryDirectory(prefix="seabench_eval_") as tmpdir:
            prepend_path = os.path.join(tmpdir, "prepend.txt")
            Path(prepend_path).write_text(prompt_content, encoding="utf-8")
            exp_root = os.path.join(tmpdir, "exp")
            os.makedirs(exp_root, exist_ok=True)

            n_workers = min(self.batch_size, len(task_ids), len(self.server_urls))
            futures_map = {}

            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                for i, task_id in enumerate(task_ids):
                    url = self.server_urls[i % len(self.server_urls)]
                    fut = pool.submit(
                        _run_one_task,
                        task_id=task_id,
                        server_url=url,
                        model_key=self.model_key,
                        prepend_path=prepend_path,
                        exp_root=exp_root,
                        env=self.env,
                        pack_prefix=self.pack_prefix,
                        max_steps=self.max_steps,
                        axtree_max_lines=self.axtree_max_lines,
                        reward_mode=self.reward_mode,
                        run_name=run_name,
                    )
                    futures_map[fut] = task_id

            rewards: dict[str, float] = {}
            for fut in as_completed(futures_map):
                result = fut.result()
                rewards[result["task_id"]] = result["reward"]

        return rewards

    def avg_reward(
        self,
        prompt_content: str,
        task_ids: list[str],
        run_name: str = "eval",
    ) -> float:
        rewards = self.evaluate(prompt_content, task_ids, run_name=run_name)
        if not rewards:
            return 0.0
        return sum(rewards.values()) / len(rewards)

    def _mock_evaluate(self, prompt_content: str, task_ids: list[str]) -> dict[str, float]:
        results = {}
        for tid in task_ids:
            seed = int(hashlib.md5((prompt_content[:50] + tid).encode()).hexdigest(), 16) % (2**32)
            rng = random.Random(seed)
            base = 0.35 + 0.1 * min(len(prompt_content.strip()), 200) / 200
            results[tid] = min(1.0, max(0.0, base + rng.gauss(0, 0.1)))
        return results
