# GEPA Reproduction

This directory contains a standalone GEPA-based reproduction path for the
`agent-evolve` benchmarks.

It uses the local [`gepa/`](../../gepa) source tree and follows the same
high-level pattern as GEPA's official prompt-optimization examples:

1. Treat the optimizable artifact as a single prompt string.
2. Evaluate that prompt on benchmark episodes.
3. Return score plus rich side information to GEPA.
4. Let GEPA reflect on failures and propose improved prompts.

## Files

- `run_gepa_benchmark.py`
  Unified entrypoint for `omni_math`, `terminal_bench`, `swebench`, and `clwebbench`.
- `benchmark_adapters.py`
  Lightweight wrappers around the benchmark runners already used in this repo.

## Example

Run from `agent-evolve/`:

```bash
python gepa_repro/run_gepa_benchmark.py \
  --benchmark omni_math \
  --reflection-lm openai/gpt-5 \
  --train-episodes 8 \
  --eval-episodes 4 \
  --max-metric-calls 48 \
  --reflection-minibatch-size 2
```

## Benchmark Prerequisites

- `omni_math`
  `python environment/tasks/omni_math/scripts/prepare_omni_math_dataset.py`
- `terminal_bench`
  `python environment/tasks/terminal_bench/scripts/prepare_tb_dataset.py`
  and Docker must be available.
- `swebench`
  `python environment/tasks/swebench/scripts/prepare_swebench_dataset.py`
  and
  `python environment/tasks/swebench/scripts/pull_swebench_images.py --dataset-path environment/tasks/swebench/data/`
- `clwebbench`
  Set `CLWEBBENCH_ROOT` to your local checkout.

## Outputs

Each run writes under `agent-evolve/gepa_runs/<run_name>/`:

- `summary.json`
- `baseline_prompt.txt`
- `best_prompt.txt`
- GEPA's own internal run artifacts under the same run directory
