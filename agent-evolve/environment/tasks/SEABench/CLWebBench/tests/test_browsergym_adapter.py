"""BrowserGym adapter compatibility checks."""

import pytest

from cwb.browsergym import _make_task_class
from cwb.browsergym.task import BROWSER_TIMEOUT_MS
from cwb.server.api import internal_api_headers
from tests.corpdesk_task_audit import (
    RAW_TASKS_BY_ID as CORPDESK_RAW_TASKS_BY_ID,
    build_server_state as build_corpdesk_server_state,
)
from tests.task_audit import RAW_TASKS, RAW_TASKS_BY_ID as SHOPPING_RAW_TASKS_BY_ID, build_server_state


_requires_shopping_task = pytest.mark.skipif(
    not any(task["task_id"] == "shop_iccl1_001" for task in RAW_TASKS),
    reason="shopping task pack is intentionally empty during re-authoring",
)


@_requires_shopping_task
def test_cwb_task_exposes_browsergym_default_task_properties():
    task_cls = _make_task_class("shop_iccl1_001", "http://127.0.0.1:5000")
    task = task_cls(seed=7)

    assert task.seed == 7
    assert task.allowed_url_origins == ("http://127.0.0.1:5000",)
    assert task.viewport == {"width": 1280, "height": 720}
    assert task.slow_mo == 1000
    assert task.timeout == BROWSER_TIMEOUT_MS
    assert task.locale is None
    assert task.timezone_id is None
    assert task.reward_mode == "binary"
    assert task.get_task_id() == "shop_iccl1_001"
    assert task.task_config.start_url.startswith("/shopping/")


@_requires_shopping_task
def test_cwb_task_setup_navigates_to_homepage_start_url(monkeypatch):
    task_cls = _make_task_class("shop_iccl1_001", "http://127.0.0.1:5000")
    task = task_cls(seed=0)
    page_gotos = []

    class FakePage:
        def goto(self, url):
            page_gotos.append(url)

    def fake_post(*args, **kwargs):
        return None

    monkeypatch.setattr("cwb.browsergym.task.requests.post", fake_post)

    instruction, info = task.setup(FakePage())

    assert instruction == task.task_config.instruction
    assert info == {}
    assert page_gotos == [f"http://127.0.0.1:5000{task.task_config.start_url}"]


@_requires_shopping_task
def test_cwb_task_setup_seeds_orders_when_present(monkeypatch):
    task_cls = _make_task_class("shop_iccl1_001", "http://127.0.0.1:5000")
    task = task_cls(seed=0)
    task.task_config.setup_config = {
        "seed_orders": [
            {
                "order_id": 1,
                "items": [],
                "fulfillment_status": "delivered",
            }
        ]
    }
    page_gotos = []
    posts = []

    class FakePage:
        def goto(self, url):
            page_gotos.append(url)

    class FakeResponse:
        status_code = 200
        def raise_for_status(self):
            return None
        def json(self):
            return {}

    def fake_post(url, *args, **kwargs):
        posts.append((url, kwargs))
        return FakeResponse()

    monkeypatch.setattr("cwb.browsergym.task.requests.post", fake_post)

    instruction, info = task.setup(FakePage())

    assert instruction == task.task_config.instruction
    assert info == {}
    assert page_gotos == [f"http://127.0.0.1:5000{task.task_config.start_url}"]
    assert posts[0][1]["headers"] == internal_api_headers()
    assert posts[0][0] == "http://127.0.0.1:5000/api/reset?full=true"
    assert posts[1][0] == "http://127.0.0.1:5000/api/shopping/seed_state"
    assert posts[1][1]["json"] == task.task_config.setup_config
    assert posts[1][1]["headers"] == internal_api_headers()


def test_cwb_task_setup_seeds_corpdesk_state_when_present(monkeypatch):
    task_cls = _make_task_class("corpdesk_v1_001", "http://127.0.0.1:5000")
    task = task_cls(seed=0)
    task.task_config.setup_config = {
        "virtual_now": "2026-04-28T10:30:00",
        "seed_records": {
            "incidents": [
                {
                    "record_id": "INC-4999",
                    "title": "Seeded incident",
                    "record_status": "new",
                }
            ]
        },
    }
    page_gotos = []
    posts = []

    class FakePage:
        def goto(self, url):
            page_gotos.append(url)

    def fake_post(url, *args, **kwargs):
        posts.append((url, kwargs))
        return None

    monkeypatch.setattr("cwb.browsergym.task.requests.post", fake_post)

    instruction, info = task.setup(FakePage())

    assert instruction.startswith("You are logged in to CorpDesk, an employee service portal.")
    assert info == {}
    assert page_gotos == [f"http://127.0.0.1:5000{task.task_config.start_url}"]
    assert posts[0][0] == "http://127.0.0.1:5000/api/reset?full=true"
    assert posts[0][1]["headers"] == internal_api_headers()
    assert posts[1][0] == "http://127.0.0.1:5000/api/corpdesk/seed_state"
    assert posts[1][1]["json"] == {
        "virtual_now": "2026-04-28T10:30:00",
        "seed_records": {
            "incidents": [
                {
                    "record_id": "INC-4999",
                    "title": "Seeded incident",
                    "record_status": "new",
                }
            ]
        },
    }
    assert posts[1][1]["headers"] == internal_api_headers()


@_requires_shopping_task
def test_cwb_task_validate_ends_episode_once_an_order_is_placed(monkeypatch):
    task_cls = _make_task_class("shop_iccl1_001", "http://127.0.0.1:5000")
    task = task_cls(seed=0)
    audit = SHOPPING_RAW_TASKS_BY_ID["shop_iccl1_001"]["_audit"]

    states = [
        {"last_order": None},
        build_server_state(audit["invalid_examples"][0]),
        build_server_state(audit["valid_examples"][0]),
    ]

    class FakeResponse:
        def __init__(self, payload):
            self._payload = payload

        def json(self):
            return self._payload

    def fake_get(*args, **kwargs):
        assert kwargs["headers"] == internal_api_headers()
        return FakeResponse(states.pop(0))

    monkeypatch.setattr("cwb.browsergym.task.requests.get", fake_get)

    reward, done, details, info = task.validate(page=None, chat_messages=[])
    assert reward == 0.0
    assert done is False
    # Soft-gate: "No order placed" is no longer a hard short-circuit; each
    # order-namespace leaf fails individually and an extra "Order not placed
    # (checkout point)" virtual point is appended.
    assert "Order not placed" in details
    assert info["correct"] is False
    assert info["terminal"] is False
    assert info["matched_points"] == 0
    # Original total_points + 1 virtual order_placed point.
    assert info["total_points"] == len(task.task_config.eval_config["checks"]) + 1
    assert info["reward_mode"] == "binary"

    reward, done, details, info = task.validate(page=None, chat_messages=[])
    assert reward == 0.0
    assert done is True
    expected_reason = audit["invalid_examples"][0].get("expected_reason_contains")
    if expected_reason:
        assert expected_reason in details
    assert info["correct"] is False
    assert info["terminal"] is True
    assert info["details"] == details
    assert info["reward_mode"] == "binary"
    # The valid-with-order branch picks up the new order_placed point too.
    assert info["total_points"] == len(task.task_config.eval_config["checks"]) + 1
    assert 0 < info["matched_points"] < info["total_points"]

    reward, done, details, info = task.validate(page=None, chat_messages=[])
    assert reward == 1.0
    assert done is True
    assert details == "All checks passed"
    # Soft-gate appends 1 virtual order_placed point — both matched & total grow by 1.
    expected_n = len(task.task_config.eval_config["checks"]) + 1
    assert info == {
        "correct": True,
        "terminal": True,
        "details": "All checks passed",
        "matched_points": expected_n,
        "total_points": expected_n,
        "reward_mode": "binary",
    }


def test_cwb_task_validate_keeps_corpdesk_episode_open_until_relevant_submission(monkeypatch):
    task_cls = _make_task_class("corpdesk_v1_001", "http://127.0.0.1:5000")
    task = task_cls(seed=0)
    invalid_example = CORPDESK_RAW_TASKS_BY_ID["corpdesk_v1_001"]["_audit"]["invalid_examples"][0]

    states = [
        build_corpdesk_server_state("corpdesk_v1_001", {}),
        build_corpdesk_server_state("corpdesk_v1_001", invalid_example),
    ]

    class FakeResponse:
        def __init__(self, payload):
            self._payload = payload

        def json(self):
            return self._payload

    def fake_get(*args, **kwargs):
        assert kwargs["headers"] == internal_api_headers()
        return FakeResponse(states.pop(0))

    monkeypatch.setattr("cwb.browsergym.task.requests.get", fake_get)

    reward, done, details, info = task.validate(page=None, chat_messages=[])
    assert reward == 0.0
    assert done is False
    assert details == "Awaiting review submission"
    assert info["correct"] is False
    assert info["terminal"] is False
    assert info["details"] == "Awaiting review submission"
    assert info["reward_mode"] == "binary"
    assert info["total_points"] >= len(task.task_config.eval or task.task_config.eval_config.get("eval", []))
    assert 0 <= info["matched_points"] < info["total_points"]

    reward, done, details, info = task.validate(page=None, chat_messages=[])
    assert reward == 0.0
    assert done is True
    assert "catalog_config" in details
    assert info["correct"] is False
    assert info["terminal"] is True
    assert info["details"] == details
    assert info["reward_mode"] == "binary"
    assert info["total_points"] >= len(task.task_config.eval or task.task_config.eval_config.get("eval", []))
    assert 0 < info["matched_points"] < info["total_points"]
