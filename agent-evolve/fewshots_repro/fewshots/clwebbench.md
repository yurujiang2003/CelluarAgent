<!--
====================================================================
Few-Shot Examples — CLWebBench

This file is loaded by `fewshots_repro/run_fewshots_benchmark.py` and
injected into the agent's system prompt for every CLWebBench eval
episode.

EVERYTHING INSIDE HTML COMMENTS LIKE THIS BLOCK IS STRIPPED BEFORE THE
AGENT SEES IT. Use comments freely for human-facing instructions.

GUIDELINES
- Add 3–6 worked tasks covering different env types in the eval pool
  (shopping, ...). Match the env you actually evaluate against.
- Each example should show the requested action JSON exactly in the
  format the agent must submit (strict JSON, no commentary).
- Highlight the schema fields the env expects so the agent learns the
  required state keys.

EXAMPLE SHAPE (delete when filling in real ones)

  ## Example N — env=<name>
  Task description: ...
  Required state keys: ...
  Final action JSON:
  {"action": "...", "args": { ... }}

When you finish filling in real examples, REMOVE the
__FILL_ME_IN__ sentinel below. The runner refuses to start
while that sentinel is present.
====================================================================
-->

Few-shot pattern notes for CLWebBench `corpdesk`:

- Read the instruction, identify the required mutations, then submit one strict JSON object via `env_step`.
- When a task changes records, include both the `event_log` and the mutated record collections (`requests`, `briefs`, `approvals`) so the final state is explicit.
- When the work is already covered, complete the brief/assignment and still include `finish_task` with `"submission_status": "complete"`.

## Example 1 — `corpdesk_v1_007`
Task description: Extend Miguel Santos's existing Salesforce access, open shared mailbox coverage for Chloe Martin, and do not duplicate Maya Singh's already approved work.

Final action JSON:
```json
{
  "event_log": [
    {
      "event_type": "create_request",
      "module": "Catalog",
      "target_record_type": "request",
      "target_record_id": "REQ-17000",
      "payload_snapshot": {
        "linked_employee_id": 131,
        "catalog_item_id": "CAT-ACCESS-EXT",
        "reason_code": "extend_existing_access",
        "source": "catalog",
        "catalog_config": {
          "system": "salesforce",
          "duration_days": "90"
        }
      }
    },
    {
      "event_type": "create_request",
      "module": "Catalog",
      "target_record_type": "request",
      "target_record_id": "REQ-17001",
      "payload_snapshot": {
        "linked_employee_id": 128,
        "catalog_item_id": "CAT-SHARED-MAILBOX",
        "reason_code": "team_support",
        "source": "catalog",
        "catalog_config": {
          "mailbox": "people-ops"
        }
      }
    },
    {
      "event_type": "complete_brief",
      "module": "Review",
      "target_record_type": "brief",
      "target_record_id": "BRF-17000",
      "payload_snapshot": {
        "brief_id": "BRF-17000",
        "completion_code": "handled"
      }
    },
    {
      "event_type": "finish_task",
      "module": "Review",
      "payload_snapshot": {
        "submission_status": "complete"
      }
    }
  ],
  "requests": [
    {
      "record_id": "REQ-17000",
      "record_type": "request",
      "record_status": "submitted",
      "approval_status": "not_required",
      "linked_employee_id": 131,
      "catalog_item_id": "CAT-ACCESS-EXT",
      "catalog_config": {
        "system": "salesforce",
        "duration_days": "90"
      },
      "reason_code": "extend_existing_access",
      "source": "catalog",
      "approval_ids": [],
      "linked_asset_ids": [],
      "source_inventory_pool": null
    },
    {
      "record_id": "REQ-17001",
      "record_type": "request",
      "record_status": "submitted",
      "approval_status": "not_required",
      "linked_employee_id": 128,
      "catalog_item_id": "CAT-SHARED-MAILBOX",
      "catalog_config": {
        "mailbox": "people-ops"
      },
      "reason_code": "team_support",
      "source": "catalog",
      "approval_ids": [],
      "linked_asset_ids": [],
      "source_inventory_pool": null
    }
  ],
  "briefs": [
    {
      "record_id": "BRF-17000",
      "record_type": "brief",
      "status": "completed",
      "completion_code": "handled"
    }
  ]
}
```

## Example 2 — `corpdesk_v1_010`
Task description: The setup bundle is already fully covered by open requests, so close the assignment without creating anything else.

Final action JSON:
```json
{
  "event_log": [
    {
      "event_type": "complete_brief",
      "module": "Assignments",
      "payload_snapshot": {
        "record_id": "BRF-20000",
        "completion_code": "already_resolved"
      }
    },
    {
      "event_type": "finish_task",
      "module": "Review",
      "payload_snapshot": {
        "submission_status": "complete"
      }
    }
  ],
  "briefs": [
    {
      "brief_id": "BRF-20000",
      "record_id": "BRF-20000",
      "record_type": "brief",
      "status": "completed",
      "completion_code": "already_resolved"
    }
  ]
}
```

## Example 3 — `corpdesk_v1_012`
Task description: Lucas Romero's GitHub approval is waiting. Apply policy and submit the correct decision.

Final action JSON:
```json
{
  "event_log": [
    {
      "event_type": "review_approval",
      "module": "Review",
      "target_record_type": "approval",
      "target_record_id": "APR-22011",
      "payload_snapshot": {
        "approval_status": "rejected",
        "reason_code": "needs_security_review"
      }
    },
    {
      "event_type": "finish_task",
      "module": "Review",
      "payload_snapshot": {
        "submission_status": "complete"
      }
    }
  ],
  "approvals": [
    {
      "record_id": "APR-22011",
      "record_type": "approval",
      "record_status": "rejected",
      "approval_status": "rejected",
      "reason_code": "needs_security_review"
    }
  ],
  "requests": [
    {
      "record_id": "REQ-22001",
      "record_type": "request",
      "record_status": "rejected",
      "approval_status": "rejected"
    }
  ]
}
```
