"""CWBTask — bridges CWB evaluation with BrowserGym's AbstractBrowserTask."""

import os
import time
from typing import Tuple

import numpy as np
import requests

import playwright.sync_api

from cwb.evaluation import EVALUATORS
from cwb.evaluation.shopping import EvalResult
from cwb.server.api import internal_api_headers
from cwb.tasks.registry import TaskRegistry
from cwb.tasks.schema import TaskConfig


SERVER_API_TIMEOUT_SECONDS = float(os.environ.get("CWB_SERVER_API_TIMEOUT_SECONDS", "30"))
SERVER_API_MAX_ATTEMPTS = int(os.environ.get("CWB_SERVER_API_MAX_ATTEMPTS", "4"))
SERVER_API_RETRY_BACKOFF_SECONDS = float(
    os.environ.get("CWB_SERVER_API_RETRY_BACKOFF_SECONDS", "1.5")
)
BROWSER_TIMEOUT_MS = int(os.environ.get("CWB_BROWSER_TIMEOUT_MS", "15000"))


def _server_request_with_retries(request_fn, url: str, **kwargs):
    """Tolerate short local server stalls during heavily parallel sweeps."""
    kwargs.setdefault("timeout", SERVER_API_TIMEOUT_SECONDS)
    max_attempts = max(1, SERVER_API_MAX_ATTEMPTS)
    last_error = None
    for attempt in range(1, max_attempts + 1):
        try:
            return request_fn(url, **kwargs)
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_error = exc
            if attempt == max_attempts:
                break
            time.sleep(SERVER_API_RETRY_BACKOFF_SECONDS * attempt)
    raise last_error


class CWBTask:
    """Base task class compatible with BrowserGym's AbstractBrowserTask interface.

    Subclasses are generated dynamically (one per task_id) in
    ``cwb.browsergym.__init__._make_task_class``.

    Note: We don't inherit from AbstractBrowserTask directly to avoid
    a hard dependency on browsergym-core at import time. The dynamic
    subclass created in register_all() handles the ABC compliance.
    """

    _task_id: str = ""
    _server_url: str = "http://localhost:5000"

    def __init__(self, seed: int = 0, reward_mode: str = "binary") -> None:
        self.seed = seed
        self.reward_mode = reward_mode
        self.random = np.random.RandomState(seed)
        self.allowed_url_origins = (self._server_url.rstrip("/"),)

        # Match BrowserGym task defaults so BrowserEnv can safely query them.
        self.viewport = {"width": 1280, "height": 720}
        self.slow_mo = 1000  # ms
        self.timeout = BROWSER_TIMEOUT_MS
        self.locale = None
        self.timezone_id = None

        registry = TaskRegistry()
        self.task_config: TaskConfig = registry.get(self._task_id)
        self._evaluate_fn = EVALUATORS[self.task_config.env]

    @classmethod
    def get_task_id(cls) -> str:
        return cls._task_id

    def setup(self, page: playwright.sync_api.Page) -> Tuple[str, dict]:
        """Reset server state and navigate to the task's start URL."""
        headers = internal_api_headers()
        _server_request_with_retries(
            requests.post,
            f"{self._server_url}/api/reset?full=true",
            headers=headers,
        )
        seeded_shopping_state = False
        shopping_seed_keys = (
            "seed_cart",
            "seed_wishlist",
            "seed_followed_shops",
            "seed_member_shops",
            "seed_claimed_coupons",
            "seed_orders",
        )
        if self.task_config.env == "shopping":
            payload = {
                key: self.task_config.setup_config[key]
                for key in shopping_seed_keys
                if key in self.task_config.setup_config
            }
            if payload:
                resp = _server_request_with_retries(
                    requests.post,
                    f"{self._server_url}/api/shopping/seed_state",
                    json=payload,
                    headers=headers,
                )
                resp.raise_for_status()
                seeded_shopping_state = True

        seed_orders = self.task_config.setup_config.get("seed_orders", [])
        if self.task_config.env == "shopping" and seed_orders and not seeded_shopping_state:
            _server_request_with_retries(
                requests.post,
                f"{self._server_url}/api/shopping/seed_orders",
                json={"orders": seed_orders},
                headers=headers,
            )
        corpdesk_seed_keys = (
            "virtual_now",
            "seed_records",
            "seed_approvals",
            "seed_briefs",
            "seed_assignments",
            "seed_inventory",
            "seed_inventory_reservations",
            "seed_events",
        )
        if self.task_config.env == "corpdesk":
            payload = {
                key: self.task_config.setup_config[key]
                for key in corpdesk_seed_keys
                if key in self.task_config.setup_config
            }
            if payload:
                _server_request_with_retries(
                    requests.post,
                    f"{self._server_url}/api/corpdesk/seed_state",
                    json=payload,
                    headers=headers,
                )
        start_url = self._server_url + self.task_config.start_url
        page.goto(start_url)
        return self._instruction_text(), {}

    def validate(
        self,
        page: playwright.sync_api.Page,
        chat_messages: list[str],
    ) -> Tuple[float, bool, str, dict]:
        """Query server state and evaluate the task.

        Returns:
            (reward, done, message, info) tuple.
        """
        env_name = self.task_config.env
        resp = _server_request_with_retries(
            requests.get,
            f"{self._server_url}/api/{env_name}/state",
            headers=internal_api_headers(),
        )
        server_state = resp.json()

        result: EvalResult = self._evaluate_fn(
            self.task_config,
            server_state,
            reward_mode=self.reward_mode,
        )

        done = result.terminal
        if env_name == "shopping" and server_state.get("last_order"):
            done = True

        return (
            result.score,
            done,
            result.details,
            {
                "correct": result.correct,
                "terminal": done,
                "details": result.details,
                "matched_points": result.matched_points,
                "total_points": result.total_points,
                "reward_mode": self.reward_mode,
            },
        )

    def teardown(self) -> None:
        """Cleanup (nothing needed for now)."""
        pass

    def _instruction_text(self) -> str:
        if self.task_config.env != "corpdesk":
            return self.task_config.instruction

        return (
            "You are logged in to CorpDesk, an employee service portal. Complete the requested work "
            "in the site and use Submit for Review when the work is finished. Do not switch accounts "
            "or leave the site.\n\n"
            f"Task: {self.task_config.instruction}"
        )
