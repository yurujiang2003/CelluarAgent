"""BrowserGym integration — register CWB tasks as gymnasium environments."""

from cwb.browsergym.task import CWBTask


def register_all(server_url: str = "http://localhost:5000") -> list[str]:
    """Register all CWB tasks with BrowserGym.

    Args:
        server_url: Base URL of the running Flask server.

    Returns:
        List of registered task IDs.
    """
    from browsergym.core.registration import register_task

    from cwb.tasks.registry import TaskRegistry

    registry = TaskRegistry()
    registered = []
    for task_id in registry.all_ids():
        gym_id = f"cwb.{task_id}"
        task_class = _make_task_class(task_id, server_url)
        register_task(id=gym_id, task_class=task_class)
        registered.append(gym_id)

    return registered


def _make_task_class(task_id: str, server_url: str) -> type:
    """Dynamically create a CWBTask subclass for a specific task_id.

    BrowserGym's register_task expects a class (not an instance).
    Each task needs its own class with a unique get_task_id().
    """
    return type(
        f"CWBTask_{task_id}",
        (CWBTask,),
        {
            "_task_id": task_id,
            "_server_url": server_url,
            "get_task_id": classmethod(lambda cls: cls._task_id),
        },
    )
