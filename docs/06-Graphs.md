# Graphs and reporting

[Handbook](README.md) · Plot specifications for measured experiments

## First paper

Start with G07, G10, G14, G16 and a paired ablation plot. Add a line chart of exact match versus hop count, with separate model curves and a marked boundary after four hops. That chart directly tests generalization beyond the training range. Show G10 only for adaptive models.

For the ablation plot, put component removals on the vertical axis and paired accuracy changes in percentage points on the horizontal axis. Include zero, individual seeds and uncertainty. Keep inference interventions separate from retraining experiments.

## Measurements to retain

| File | One row per | Minimum fields |
|---|---|---|
| runs.csv | Run | run_id, model, seed, K, M, R, T_max, B, parameters, hardware, precision, batch_size, config_hash |
| train.csv | Logging interval | run_id, step, tokens, seconds, train_loss, val_loss, val_accuracy, gradient_norm, cumulative_flops |
| predictions.csv | Problem and exit | run_id, example_id, split, domain, difficulty, exit, selected_exit, correct, confidence, relative_state_change, cumulative_flops |
| routing.csv | Ring and tick | run_id, example_id, tick, ring, active, destination, bytes_sent, gate_weight |
| performance.csv | Timed trial | run_id, trial, context_length, generated_tokens, batch_size, active_rings, latency_ms, prefill_ms, decode_ms, peak_allocated_bytes, kv_bytes, joules |
| adaptation.csv | Task and update | run_id, cycle, task, first_learned_cycle, version, accuracy, drift, promotion, rollback |

Save reference labels and predictions with controlled access. For adaptive runs score the selected exit only. Collect every-exit curves in separate diagnostic runs so extra evaluation work is excluded from production timing. Store unavailable metrics as missing.

## Figure register

| ID | Horizontal axis | Vertical axis or cell value | Interpretation |
|---|---|---|---|
| G01 | Step | Training loss | Optimization |
| G02 | Step | Validation loss | Overfitting |
| G03 | Training tokens | Perplexity | Language models with shared tokenizer only |
| G04 | Step | Unclipped gradient norm | Instability by ring |
| G05 | Cumulative training FLOPs | Validation accuracy | Compute efficiency |
| G06 | Elapsed training time | Validation loss | Practical training cost |
| G07 | Revolutions | Exact match | Benefit or degradation from further passes |
| G08 | Revolutions | Validation cross-entropy | Effect on likelihood |
| G09 | Revolution | Relative hidden-state change | Compare correct and incorrect predictions |
| G10 | Problem difficulty | Mean chosen revolutions | Adaptive allocation by hop count |
| G11 | Revolution | Confidence and accuracy | Overconfidence |
| G12 | Revolution | Gradient norm at that pass | Use activation gradients to distinguish tied passes |
| G13 | Context length | Peak allocated MiB | Memory scaling |
| G14 | Revolutions | KV cache MiB | Separate exact, shared and hybrid modes |
| G15 | Batch size | Generated tokens per second | Throughput |
| G16 | Mean inference FLOPs per problem | Accuracy | Highlight nondominated measured points |
| G17 | Active ring count | Median and p95 latency | Routing overhead |
| G18 | Unique parameters | Accuracy | Annotate training budget |
| G19 | Measured joules | Correct answers | Same workload and measurement boundary |
| G20 | Prompt length | Time to first token | Separate queue time |
| G21 | Ring | Task rows, activation fraction | Specialization hypothesis |
| G22 | Ring | Assignment frequency | Routing imbalance |
| G23 | Receiving ring | Sending ring rows, bytes sent | Communication paths |
| G24 | Bus slots | Accuracy and retrieval error in separate panels | Compression trade-off |
| G25 | Training step | Utilization by ring | Emerging collapse |
| G26 | Confidence bin | Observed accuracy | Calibration against diagonal |
| G27 | Update cycle | Previous-task accuracy | Retention |
| G28 | Update cycle | New-task accuracy | Acquisition |
| G29 | Adapter version | Anchor representation drift | Compatibility |
| G30 | Update cycle | Mean forgetting | Long-term cost of updates |

## Reporting conventions

- Use the same axes and model colours across comparisons. Show raw points and name the uncertainty calculation. Keep tuning and held-out plots separate.
- Report accuracy as a percentage and differences as percentage points. For forgetting, subtract each old task's current accuracy from its best accuracy since acquisition and average over old tasks.
- Compute relative state change as the norm of the difference divided by the previous state's norm plus a small recorded epsilon. A small change alone cannot establish correctness.
- A measured point is dominated if another costs no more and is at least as accurate, with one strict improvement. Include router and communication costs in G16 and report latency alongside FLOPs.
- For each published figure, retain source rows, plotting command, exact run IDs, export format and a caption naming the comparison and its main limitation. Never fill missing measurements with hypothetical data.
