"""Evaluation logic for benchmark tasks."""

from cwb.evaluation.corpdesk import evaluate_corpdesk
from cwb.evaluation.shopping import evaluate_shopping

EVALUATORS: dict[str, object] = {
    "shopping": evaluate_shopping,
    "corpdesk": evaluate_corpdesk,
}
