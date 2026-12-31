# Model implementation and run commands

[Handbook](README.md) · [Main notebook](../chatgpt-cortex.ipynb)

All variants use the same PyTorch training entry point. Set the model ID in `model/config.py` or use `python -m training --model M0` through `--model M8`.

See the [Cortex model family](ChadGPT-Cortex-Model-Family.md) for the target Debug, Mini, Base and Large architecture presets, including the full causal decision transformer planned for the next implementation phase.

| Model | Implementation |
|---|---|
| M0 | Serial decoder with GQA, RoPE and tied embeddings |
| M1 | One recurrent stack with shared worker weights |
| M2 | Token-wise sparse mixture of feed-forward experts |
| M3 | Independent rings with an equal-weight readout |
| M4 | Recurrent rings connected by the axial spine |
| M5 | Axial spine and outward radial projections |
| M6 | M5 plus a per-token B-slot workspace with feedback delivered in the next global round |
| M7 | M5 plus a prompt-level learned depth decision |
| M8 | Configurable adaptive parent with per-ring adapters and the P0–P3 continual-learning controller |

The default M8 configuration combines the M6 workspace with the M7 decision model and permits the policy to select the full grid or the outer stack. This is a prototype configuration; parent selection for the research study requires development results. Initializing M8 from an ordinary M7 checkpoint instead preserves that parent's topology and adds zero-initialized adapters.

## Decision model

`model/decision_model.py` implements a small MLP. It reads the mean of the observed prompt embeddings and the final prompt token embedding. Padding after the answer marker is masked. The output is a categorical distribution over permitted computation plans.

The default M7 plans are depths 1, 2, 4 and 8 with every ring active. M8 can optionally include an outer-stack-only plan at each depth. The chosen plan is hard-dispatched for each example and pinned for a cached inference session. The final outer stack is mandatory. A skipped inner ring contributes no axial or radial message. Global workspace rounds have separate cache IDs.

During supervised training the expected answer loss over all permitted plans is combined with a normalized worker-execution cost penalty. This supplies gradients to the decision network. During inference only the highest-scoring plan executes. Worker execution counts in prediction logs are a proxy; measure total FLOPs, including the router and bridges, for the research comparison. The current policy chooses depth once from the observed prompt. For autoregressive use, pin the plan at prefill and retain it for the request.

## M8 lifecycle

| State | Role |
|---|---|
| P0 | Previous active checkpoint retained for rollback |
| P1 | Active checkpoint pinned by inference sessions |
| P2 | Conservative candidate trained from P1 using lower learning rate and more replay |
| P3 | Exploratory candidate trained independently from P1 with a higher learning rate |

Only ring adapters are updated during candidate training. Both candidates have the same example and optimizer-step budget. Replay examples can include a KL alignment penalty against P1. Verified graph records are checked with an independent solver, deduplicated and quarantined if malformed or conflicting. Adaptation/replay graphs, promotion graphs and final audit graphs remain disjoint across recorded cycles.

The controller evaluates P1 and both candidates on the target and every protected anchor metric. Its initial promotion threshold is a two-percentage-point target improvement with at most one percentage point of regression on each protected metric. These thresholds are configurable before starting a cycle. A candidate that passes all checks may become the new P1, with the previous P1 becoming P0. Both candidates and the decision history are retained regardless of promotion.

`ContinualController.start_cycle` runs candidate updates in the background. `open_session` pins the current checkpoint reference and its own exact cache. Promotion does not mutate that checkpoint, so already-running requests continue with their original weights. Checkpoints are hash-verified and the manifest pointers are updated atomically.

## Run a complete development cycle

Generate data with independent seeds. Use the base train/dev splits for development training and the adaptation train/dev splits for the first candidate cycle. For a small pipeline check, add `--debug` to each dataset command.

```bash
python -m dataset --data-dir data/graphs --seed 42
python -m dataset --data-dir data/adaptation --seed 43

python -m training --model M7 --m8-parent --data-dir data/graphs --run-dir runs/adaptive_parent
python -m continual --store-dir runs/m8_continual init --checkpoint runs/adaptive_parent/best.pt
python -m continual --store-dir runs/m8_continual cycle --adapt-data-dir data/adaptation --anchor-data-dir data/graphs
python -m continual --store-dir runs/m8_continual status
```

`--m8-parent` trains the combined workspace and decision backbone with M7. `init` attaches zero-initialized adapters to that checkpoint. Alternatively train `--model M8` and initialize the store from its M8 checkpoint. For a depth-only parent use M7 without `--m8-parent`.

An untrained or smoke-test checkpoint is useful for verifying the pipeline. It is insufficient for the continual-learning research comparison. Default adaptive training evaluates every candidate plan and can use substantially more compute and memory than the fixed variants.

After model selection and adaptation decisions are complete, use a separate audit set and retrieve the active state.

```bash
python -m dataset --data-dir data/audit --seed 44
python -m continual --store-dir runs/m8_continual audit --data-dir data/audit --split longer --output-dir runs/m8_audit
```

Restore an available P0 version with `python -m continual --store-dir runs/m8_continual rollback`.

Run `python -m unittest discover -v` for model correctness, routing, candidate isolation, promotion and rollback checks. Full training, matched-compute comparisons, forgetting curves and service-performance measurements remain research runs.
