# TextGrad-Style Reproduction

This directory is a standalone reproduction path that references the local
[`textgrad/`](../../textgrad) codebase but does not reuse `agent-evolve --evolve`.

The core idea matches `textgrad/evaluation/prompt_optimization.py`:

1. Keep an optimizable text variable.
2. Run benchmark episodes with that text appended to the agent system prompt.
3. Feed task prompt, outcome, and rollout summary into a TextGrad loss.
4. Backpropagate textual feedback into the prompt variable.
5. Update the prompt with `TextualGradientDescent`.

## Files

- `run_textgrad_benchmark.py`
  Unified entrypoint for `omni_math`, `terminal_bench`, `swebench`, and `clwebbench`.
- `benchmark_adapters.py`
  Benchmark-specific episode runners built on top of `agent-evolve` runtimes.

## Example

Run from `agent-evolve/`:

```bash
python textgrad_repro/run_textgrad_benchmark.py \
  --benchmark omni_math \
  --backward-engine experimental:gpt-4o \
  --train-episodes 8 \
  --eval-episodes 4 \
  --batch-size 2 \
  --max-steps 4 \
  --max-turns 20 \
  --validation-revert
```

## Benchmark Prerequisites

- `omni_math`
  Prepare local train/test data first:
  `python environment/tasks/omni_math/scripts/prepare_omni_math_dataset.py`
- `terminal_bench`
  Prepare local data and make sure Docker is available:
  `python environment/tasks/terminal_bench/scripts/prepare_tb_dataset.py`
- `swebench`
  Prepare local jsonl files and Docker images first:
  `python environment/tasks/swebench/scripts/prepare_swebench_dataset.py`
  `python environment/tasks/swebench/scripts/pull_swebench_images.py --dataset-path environment/tasks/swebench/data/`
- `clwebbench`
  Set `CLWEBBENCH_ROOT` to your local checkout. The runner slices train/eval
  task IDs directly from that checkout.

## Outputs

Each run writes under `agent-evolve/textgrad_runs/<run_name>/`:

- `results.json`
- `current_prompt.txt`
- `best_prompt.txt`
