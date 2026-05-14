from __future__ import annotations

from pathlib import Path

import yaml

from scripts.export_corpdesk_manual_review import (
    build_manual_review_row,
    render_markdown,
    select_tasks,
)


def _load_raw_tasks() -> list[dict]:
    tasks_path = Path(__file__).resolve().parents[1] / "data" / "tasks" / "corpdesk_tasks.yaml"
    with tasks_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def test_manual_review_row_keeps_only_table_columns():
    raw_task = _load_raw_tasks()[0]

    row = build_manual_review_row(raw_task, index=1)

    assert list(row.keys()) == ["序号", "任务描述", "Check点"]
    assert row["序号"] == "1"
    assert row["任务描述"]
    assert row["Check点"]
    assert "task_id" not in row


def test_manual_review_markdown_renders_table():
    raw_task = _load_raw_tasks()[0]
    row = build_manual_review_row(raw_task, index=1)

    markdown = render_markdown([row])

    assert markdown.startswith("| 序号 | 任务描述 | Check点 |")
    assert "| 1 |" in markdown


def test_manual_review_export_can_filter_new_policy_tasks():
    raw_tasks = _load_raw_tasks()

    selected = select_tasks(
        raw_tasks,
        start_id=61,
        end_id=72,
        role="policy_grounded_request_authoring",
    )

    assert len(selected) == 12
    assert selected[0]["task_id"] == "corpdesk_v1_061"
    assert selected[-1]["task_id"] == "corpdesk_v1_072"
