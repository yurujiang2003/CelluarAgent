"""Task configuration dataclass."""

from dataclasses import dataclass, field


@dataclass
class TaskConfig:
    """A single benchmark task.

    Attributes:
        task_id: Unique identifier, e.g. "shop_001".
        env: Which site this task belongs to, e.g. "shopping".
        variant: Environment variant for continual-learning experiments.
        instruction: Natural-language instruction shown to the agent.
        start_url: Relative URL where the agent begins (e.g. "/shopping/").
        eval_config: Legacy structured evaluation parameters (kept for shopping).
        eval: Evaluator stack for v2 environments such as CorpDesk.
        difficulty: Human-assigned difficulty label.
    """

    task_id: str
    env: str
    instruction: str
    start_url: str
    variant: str = "default"
    eval_config: dict = field(default_factory=dict)
    eval: list[dict] = field(default_factory=list)
    setup_config: dict = field(default_factory=dict)
    difficulty: str = "medium"
