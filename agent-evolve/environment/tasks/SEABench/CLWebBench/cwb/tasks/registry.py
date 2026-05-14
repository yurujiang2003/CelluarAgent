"""Load task definitions from YAML and provide lookup."""

from pathlib import Path

import yaml

from cwb.tasks.schema import TaskConfig


class TaskRegistry:
    """In-memory store of all TaskConfig objects, loaded from YAML files.

    Args:
        task_dir: Directory containing ``*_tasks.yaml`` files.
    """

    def __init__(self, task_dir: str | Path | None = None) -> None:
        self._tasks: dict[str, TaskConfig] = {}
        if task_dir is None:
            task_dir = Path(__file__).resolve().parents[2] / "data" / "tasks"
        self._load(Path(task_dir))

    def _load(self, task_dir: Path) -> None:
        if not task_dir.is_dir():
            raise FileNotFoundError(f"Task directory not found: {task_dir}")
        for path in sorted(task_dir.glob("*_tasks.yaml")):
            raw_list = yaml.safe_load(path.read_text(encoding="utf-8"))
            if not isinstance(raw_list, list):
                raise ValueError(f"Expected a list in {path}, got {type(raw_list)}")
            for raw in raw_list:
                clean = {k: v for k, v in raw.items() if not k.startswith("_")}
                task = TaskConfig(**clean)
                self._tasks[task.task_id] = task

    def get(self, task_id: str) -> TaskConfig:
        """Get a task by its ID. Raises KeyError if not found."""
        return self._tasks[task_id]

    def list_by_env(self, env: str) -> list[TaskConfig]:
        """Return all tasks for a given environment (e.g. 'shopping')."""
        return [t for t in self._tasks.values() if t.env == env]

    def all_ids(self) -> list[str]:
        """Return all registered task IDs."""
        return list(self._tasks.keys())
