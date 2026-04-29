"""CLWebBench task environment adapter.

By default this adapter uses the CLWebBench copy vendored inside the
repository under ``environment/tasks/clwebbench/CLWebBench``. Callers can
still override that location with ``CLWEBBENCH_ROOT`` or ``clwebbench_root``
when needed.
"""

from __future__ import annotations

import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..base import TaskEnvironment

DEFAULT_CLWEBBENCH_ROOT = Path(__file__).resolve().parent / "CLWebBench"
AGENT_EVOLVE_ROOT = Path(__file__).resolve().parents[3]
REPO_ROOT = AGENT_EVOLVE_ROOT.parent


def _resolve_clwebbench_root(root: Path) -> Path:
    """Resolve a user-provided root to the actual CLWebBench package root."""
    root = root.expanduser()
    search_roots: list[Path]
    if root.is_absolute():
        search_roots = [root]
    else:
        search_roots = [
            Path.cwd() / root,
            AGENT_EVOLVE_ROOT / root,
            REPO_ROOT / root,
            root,
        ]

    seen: set[Path] = set()
    candidates: list[Path] = []
    for search_root in search_roots:
        resolved_root = search_root.resolve()
        for candidate in (resolved_root, resolved_root / "CLWebBench"):
            if candidate in seen:
                continue
            seen.add(candidate)
            candidates.append(candidate)

    for candidate in candidates:
        if (candidate / "cwb").is_dir() and (candidate / "tests").is_dir():
            return candidate
    raise FileNotFoundError(
        f"CLWebBench checkout not found from {root}. "
        "Expected either the directory itself or a nested CLWebBench/ child "
        "to contain both 'cwb/' and 'tests/'."
    )


def _ensure_clwebbench_on_path(root: Path) -> Path:
    root = _resolve_clwebbench_root(root)
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root


def _parse_jsonish(answer: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(answer, dict):
        return answer
    text = str(answer or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return json.loads(text)


def _task_to_dict(task: Any) -> dict[str, Any]:
    return {
        "task_id": task.task_id,
        "env": task.env,
        "variant": task.variant,
        "instruction": task.instruction,
        "start_url": task.start_url,
        "difficulty": task.difficulty,
        "eval_config": task.eval_config,
        "eval": task.eval,
        "setup_config": task.setup_config,
    }


def _shopping_action_hint() -> dict[str, Any]:
    return {
        "description": "Submit a JSON object describing the desired shopping state.",
        "minimal_purchase_example": {
            "items": [{"product_id": 4, "quantity": 1}],
            "coupon_ids": [],
            "followed_shop_ids": [],
            "member_shop_ids": [],
            "checkout_mode": "cart",
        },
        "other_supported_keys": [
            "cart_items",
            "wishlist_items",
            "claimed_coupon_ids",
            "order_history",
            "last_order",
            "after_sales_requests",
        ],
    }


def _corpdesk_action_hint() -> dict[str, Any]:
    return {
        "description": "Submit a JSON object describing CorpDesk records/events to evaluate.",
        "minimal_event_log_example": {
            "event_log": [
                {
                    "event_type": "finish_task",
                    "module": "Review",
                    "payload_snapshot": {"submission_status": "complete"},
                }
            ]
        },
        "other_supported_keys": [
            "requests",
            "incidents",
            "approvals",
            "inventory",
            "inventory_reservations",
            "briefs",
            "setup_config",
            "virtual_now",
        ],
    }


@dataclass
class _CLWebBenchSession:
    env_name: str
    tasks: list[Any]
    root: Path
    idx: int = 0
    reward_mode: str = "binary"

    @property
    def done(self) -> bool:
        return self.idx >= len(self.tasks)

    def current(self) -> Any:
        if self.done:
            raise IndexError("No current CLWebBench task. Call env_reset().")
        return self.tasks[self.idx]


class CLWebBenchEnvironment(TaskEnvironment):
    """CLWebBench as a one-step state-submission environment."""

    def __init__(self, clwebbench_root: Path | None = None):
        configured_root = clwebbench_root or os.getenv("CLWEBBENCH_ROOT")
        self.root = Path(configured_root) if configured_root else DEFAULT_CLWEBBENCH_ROOT
        self._session: _CLWebBenchSession | None = None

    def reset(
        self,
        *,
        env: str = "shopping",
        task_id: str | None = None,
        seed: int | None = None,
        shuffle: bool = True,
        limit: int | None = None,
        reward_mode: str = "binary",
        clwebbench_root: str | None = None,
    ) -> dict[str, Any]:
        root = Path(clwebbench_root) if clwebbench_root else self.root
        root = _ensure_clwebbench_on_path(root)

        from cwb.tasks.registry import TaskRegistry  # type: ignore[import-not-found]

        registry = TaskRegistry()
        if task_id:
            tasks = [registry.get(task_id)]
            env_name = tasks[0].env
        else:
            env_name = env
            tasks = registry.list_by_env(env_name)
            if shuffle:
                rng = random.Random(seed)
                rng.shuffle(tasks)
            if limit is not None:
                tasks = tasks[:limit]

        if not tasks:
            raise RuntimeError(f"No CLWebBench tasks loaded for env={env!r}.")

        self._session = _CLWebBenchSession(
            env_name=env_name,
            tasks=tasks,
            root=root,
            reward_mode=reward_mode,
        )
        return self.observe()

    def observe(self) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError("Environment not initialized. Call env_reset().")
        task = self._session.current()
        action_hint = _shopping_action_hint() if task.env == "shopping" else _corpdesk_action_hint()
        return {
            "task": "clwebbench",
            "env": task.env,
            "sample_index": self._session.idx,
            "task_config": _task_to_dict(task),
            "action_format": action_hint,
        }

    def step(self, *, answer: str | dict[str, Any]) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError("Environment not initialized. Call env_reset().")
        _ensure_clwebbench_on_path(self._session.root)
        task = self._session.current()
        payload = _parse_jsonish(answer)

        if task.env == "shopping":
            results = self._evaluate_shopping(task, payload)
        elif task.env == "corpdesk":
            results = self._evaluate_corpdesk(task, payload)
        else:
            raise ValueError(f"Unsupported CLWebBench env: {task.env}")

        primary_result = results[self._session.reward_mode]
        binary_result = results["binary"]
        fractional_result = results["fractional"]

        out = {
            "task": "clwebbench",
            "env": task.env,
            "task_id": task.task_id,
            "reward_mode": self._session.reward_mode,
            "reward": float(primary_result.score),
            "done": bool(primary_result.terminal),
            "correct": bool(primary_result.correct),
            "details": primary_result.details,
            "matched_points": primary_result.matched_points,
            "total_points": primary_result.total_points,
            "binary_reward": float(binary_result.score),
            "binary_correct": bool(binary_result.correct),
            "fractional_reward": float(fractional_result.score),
            "fractional_correct": bool(fractional_result.correct),
            "sample_index": self._session.idx,
        }
        self._session.idx += 1
        return out

    def next_sample(self) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError("Environment not initialized. Call env_reset().")
        if self._session.done:
            raise IndexError("No next CLWebBench task. Call env_reset().")
        return self.observe()

    def _evaluate_shopping(self, task: Any, payload: dict[str, Any]) -> dict[str, Any]:
        from cwb.evaluation.shopping import evaluate_shopping  # type: ignore[import-not-found]
        from tests.task_audit import build_server_state  # type: ignore[import-not-found]

        server_state = payload.get("server_state")
        if server_state is None:
            server_state = build_server_state(payload, variant=task.variant)
        return {
            "binary": evaluate_shopping(task, server_state, reward_mode="binary"),
            "fractional": evaluate_shopping(task, server_state, reward_mode="fractional"),
        }

    def _evaluate_corpdesk(self, task: Any, payload: dict[str, Any]) -> dict[str, Any]:
        from cwb.evaluation.corpdesk import evaluate_corpdesk  # type: ignore[import-not-found]
        from tests.corpdesk_task_audit import build_server_state  # type: ignore[import-not-found]

        server_state = payload.get("server_state")
        if server_state is None:
            server_state = build_server_state(task.task_id, payload)
        return {
            "binary": evaluate_corpdesk(task, server_state, reward_mode="binary"),
            "fractional": evaluate_corpdesk(task, server_state, reward_mode="fractional"),
        }


__all__ = ["CLWebBenchEnvironment", "DEFAULT_CLWEBBENCH_ROOT"]
