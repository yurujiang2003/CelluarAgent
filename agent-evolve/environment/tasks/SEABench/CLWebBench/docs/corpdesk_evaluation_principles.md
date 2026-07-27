# CorpDesk Evaluation Principles

These principles are part of the CorpDesk task authoring and evaluator review prompt.

- Evaluate task requirements, not incidental canonical outcomes. Use fixed record ids only when the instruction explicitly points to a unique record, entity, or fixed content.
- For tasks with possible equivalent solutions, resolve the correct target set from semantic task conditions instead of hard-coding the current environment's target ids.
- Each evaluation point must correspond to one clear semantic requirement. Field-level checks may run inside an evaluator, but they should not become separate points when that would obscure the scoring meaning.
- Do not keep logical redundancy. If one check's pass/fail is fully implied by another check in the same task, delete or merge it.
- Do not leave logical gaps. Explicit instruction requirements, target-selection criteria, required actions, required preservation, and no-extra-work constraints must all be covered.
- Treat "the agent did no extra work" as one semantic evaluation point, even if it internally checks extra creates, unrelated updates, unrelated approval reviews, unrelated brief completion, and forbidden field changes.
- If a task requirement cannot be evaluated reliably from the available state or event log, report the task id, missing evaluator capability, and recommended handling. Do not silently fall back to fixed-answer evaluation.
