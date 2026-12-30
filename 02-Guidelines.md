# Research guidelines

[Handbook](README.md) · ChadGPT-Cortex

## Before collecting results

- Commit a dated plan naming the primary task, model pair, metric, expected direction, data exclusions, training budget, seed list and stopping rule. Label subsequent changes and explain why they were made.
- Freeze dataset revisions, generator versions, split manifests, tokenizer and scoring code. Keep test answers outside model inputs. Deduplicate examples across splits and check for equivalent graph structures under node renaming.
- Select architecture, hyperparameters, stopping thresholds and checkpoint policy on development data. Give each model comparable tuning effort. Keep failed trials in the ledger.
- Agree on the smallest improvement worth the added complexity. A proposed starting target is two percentage points of held-out exact match at matched compute. Revisit it on pilot data before freezing the study.

## Fair comparisons

| Comparison | Hold fixed | Report alongside the outcome |
|---|---|---|
| Equal parameters | Total unique trainable parameters within a declared tolerance | Active parameters and FLOPs |
| Equal training compute | Measured or consistently estimated training FLOPs | Tokens, steps and elapsed time |
| Equal inference compute | Average FLOPs per evaluated problem on the same workload | Accuracy, median and p95 latency, peak memory |
| Equal data exposure | Same token stream and order for paired seeds | Differences in model size and training cost |

Run separate comparisons when these constraints conflict. Predeclare a tolerance such as 5% and publish actual differences. If budgets miss the tolerance, show a curve or describe the comparison as unmatched.

## Reproducibility

Use paired training seeds across variants. Start with three independent training runs and increase to five or more when feasible. A fresh decoding sample from the same checkpoint does not count as another training run. Keep code revision, dependency lockfile, accelerator model, precision, attention backend and random number generator states.

For each run preserve the resolved configuration, logs, checkpoint hash, per-example predictions, profiler output and evaluation script. Use the same timing boundaries across models. Record all out-of-memory failures, retries, early stops and missing data.

## Interpreting evidence

- Show individual seed scores and paired differences. Distinguish variability across training runs from uncertainty across test examples. Small seed counts limit conclusions.
- Identify exploratory analyses. If testing many secondary claims, specify a multiplicity adjustment or label the results descriptive.
- Require a task-specific removal experiment before claiming a ring specializes. A routing heatmap tells you where computation went.
- Distinguish estimated FLOPs, measured time and energy. Report energy only if measured over a documented interval.
- Report regressions, ties and inconclusive findings. A successful unit test establishes the tested behaviour only.

## Data and continual learning

Use licensed or generated data with documented provenance. Obtain permission before using private interactions for training. Remove identifying details from published traces. Use isolated candidate training, held-out evaluation and a rollback checkpoint. Keep the evaluator and deployment permissions outside candidate control.

## Run record to copy

~~~yaml
run_id:
hypothesis:
git_commit:
config_hash:
data_revision:
split_hash:
training_seed:
generator_seed:
model_variant:
budget_type:
target_budget:
actual_budget:
hardware_and_precision:
checkpoint_hash:
evaluation_command:
predictions_path:
status:
deviations:
~~~
