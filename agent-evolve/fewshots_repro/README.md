# Few-Shots Baseline

A minimal **non-evolve** baseline. Same agent runtime as the other
`*_repro/` baselines, only difference: the agent's system prompt is
augmented with a benchmark-specific block of **static few-shot examples**
read from disk. There is no optimization loop; what you see is what the
agent gets, every episode.

## Files

- `run_fewshots_benchmark.py`
  Unified entrypoint for `omni_math`, `terminal_bench`, `swebench`,
  and `clwebbench`.
- `benchmark_adapters.py`
  Re-exports `textgrad_repro.benchmark_adapters` so this baseline shares
  the same SWE-Bench fixes (pool aliasing, offline default, orphan
  container cleanup, patch-aware eval cache) as the others.
- `fewshots/<benchmark>.md`
  One per benchmark. Each ships as a template containing instructions
  inside HTML comments plus a single `__FILL_ME_IN__` sentinel. Edit each
  file with real worked examples for that benchmark **before** running.

## Authoring rules for `fewshots/<benchmark>.md`

1. Anything inside `<!-- ... -->` HTML comments is stripped before the
   text reaches the agent. Use comments for human-facing instructions.
2. The literal string `__FILL_ME_IN__` is treated as a placeholder; the
   runner refuses to start while it is present so we never accidentally
   evaluate against an empty template.
3. Whatever survives is inserted into the agent's system prompt under a
   "Reference few-shot examples" header.
4. Keep total length under ~3000 tokens per benchmark to leave room for
   the rest of the rollout context.

## Example runs

Run from `agent-evolve/`:

```bash
# Omni-MATH (assumes you've already filled in fewshots/omni_math.md)
python fewshots_repro/run_fewshots_benchmark.py \
  --benchmark omni_math \
  --eval-episodes 50 \
  --max-turns 50

# Terminal-Bench
python fewshots_repro/run_fewshots_benchmark.py \
  --benchmark terminal_bench \
  --eval-episodes 88 \
  --max-turns 100

# SWE-Bench (in-domain val by default; override eval pool via env)
python fewshots_repro/run_fewshots_benchmark.py \
  --benchmark swebench \
  --eval-episodes 50 \
  --max-turns 100

SWEBENCH_EVAL_POOL=ood_val \
python fewshots_repro/run_fewshots_benchmark.py \
  --benchmark swebench \
  --eval-episodes 50 \
  --max-turns 100

# CLWebBench
python fewshots_repro/run_fewshots_benchmark.py \
  --benchmark clwebbench \
  --eval-episodes 20 \
  --max-turns 30
```

Override the source markdown without editing the default file:

```bash
python fewshots_repro/run_fewshots_benchmark.py \
  --benchmark omni_math \
  --fewshots-file /tmp/my_omni_math_examples.md
```

## Outputs

Each run writes under `agent-evolve/fewshots_runs/<run_name>/`:

- `results.json` — full config + per-episode records + aggregate summary.
- `episodes/episode_NNN.json` — per-episode crash-safe snapshot.
- `fewshots_used.md` — exact text injected into the agent prompt this
  run (post HTML-comment stripping). Useful for reproducibility when
  the source markdown is edited between runs.
- `empty_skills/` — empty SkillLoader directory passed to AgentLoop, so
  this baseline starts with zero `cognitive` / `learned` skills.

## Benchmark prerequisites

Same as the other baselines:

- `omni_math` — `python environment/tasks/omni_math/scripts/prepare_omni_math_dataset.py`
- `terminal_bench` — `python environment/tasks/terminal_bench/scripts/prepare_tb_dataset.py` + Docker
- `swebench`
  - `python environment/tasks/swebench/scripts/prepare_swebench_dataset.py`
  - `python environment/tasks/swebench/scripts/pull_swebench_images.py --dataset-path environment/tasks/swebench/data/`
- `clwebbench` — set `CLWEBBENCH_ROOT` to your local checkout.
