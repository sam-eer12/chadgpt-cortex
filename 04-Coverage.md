# Research coverage checklist

[Handbook](README.md) · All boxes start open. Check them only when the corresponding evidence exists.

## First paper

- [ ] Write the problem statement, H1–H3 and scope limits from [Purpose](01-Purpose.md).
- [ ] Compare published work on weight sharing, recurrent depth, sparse routing and shared workspaces. Identify the closest implementation for each baseline.
- [ ] Draw the actual dataflow for a single token, a full prompt and one feedback round. Include tensor shapes, state ownership and cache lifetime.
- [ ] Freeze the study and split manifests. Run the [correctness tests](05-Test-Cases.md).
- [ ] Complete the primary task, generalization controls, compute comparison and core ablations.
- [ ] Save per-example outcomes, training curves and the [primary figures](06-Graphs.md).
- [ ] Explain at least one failure by replaying the same example under a controlled change.
- [ ] Release reproducible settings, negative findings, costs and limitations, subject to dataset and checkpoint licenses.

## Model registry

| ID | Variant | Role |
|---|---|---|
| M0 | Plain ChadGPT-style decoder | Standard baseline trained on the same data |
| M1 | One repeated stack | Baseline for weight reuse |
| M2 | Sparse mixture of experts | Later routing comparison if affordable |
| M3 | Independent recurrent rings with fixed readout | Local recurrence |
| M4 | Rings with axial bridges | Spine experiment |
| M5 | M4 with radial shortcuts | Fixed Cortex for H1 and H2 |
| M6 | M5 with a multi-slot global channel | Bandwidth experiment |
| M7 | Adaptive depth on a named fixed parent | H3, start with M5 and add no other change |
| M8 | Selected model with four-state adapters | Separate continual-learning study |

Keep the released 250M ChadGPT model as an external reference. Its published scores are not a matched baseline for a small model trained on generated graphs.

## Benchmark plan

| Stage | Tasks | Scoring |
|---|---|---|
| Primary | Graph traversal at seen and unseen hop counts | Macro exact match by hop |
| Replication | Addition with carry chains, generated mazes | Exact sum, valid path rate and excess path length |
| Engineering extension | Cortex-ControlBench | Agreement with independent mathematical solvers |
| Language modelling | WikiText-103, ARC-Easy, HellaSwag, PIQA, WinoGrande | Perplexity under a fixed tokenizer or task-specific accuracy |
| Larger models | ARC-Challenge, MMLU, GSM8K, MATH, LogiQA | Official task metrics with fixed prompts |
| Optional transfer | HumanEval, MBPP, TruthfulQA, RULER, SCAN, ARC-AGI | Pin task version, execution policy and scoring before evaluation |

Use advanced benchmarks only when the model has relevant training and a meaningful baseline above chance. Record licensing, split, prompt, shot count and contamination checks. Keep generated code execution in an isolated evaluator.

### Cortex-ControlBench

- [ ] Generate transfer functions, closed-loop poles, Routh–Hurwitz decisions and state-space conversions. State feedback sign and continuous or discrete time.
- [ ] For a first task, sample second- and third-order continuous-time systems. Label stable, unstable and boundary cases separately using pole locations. Verify against an independent analytic test. Define a tolerance for poles near the imaginary axis.
- [ ] Hold out higher orders and coefficient ranges. Split related systems together. Accept equivalent symbolic answers and document numerical tolerances.
- [ ] Extend to PID tuning under explicit objectives, step responses, eigenvalues, circuit truth tables, convolution and Laplace transforms.

## Ablation register

Retrain architecture changes under the same protocol. Label interventions on an existing checkpoint as inference-only diagnostics. Record the affected metric and cost for each row.

| ID | Change | What it isolates |
|---|---|---|
| A01 | Set T to one | Recurrence |
| A02 | Replace spine with identity | Value of learned transfer |
| A03 | Use parameter-matched feed-forward bridge | Attention in the bridge |
| A04 | Remove radial edges | Cross-level flow |
| A05 | Bypass the multiplexer | Shared communication |
| A06 | Random routing with matched usage | Learned routing |
| A07 | Fixed depth sweep | Adaptive computation |
| A08 | Remove revolution conditioning | Pass identity |
| A09 | Compare exact and shared K/V | Quality versus memory |
| A10 | Disable personality adapters | Perspective effect |
| A11 | Bypass verification | Controller effect |
| A12 | Remove replay | Forgetting |
| A13 | Remove alignment penalty | Interface drift |
| A14 | One candidate versus two at equal update budget | Candidate competition |
| A15 | Rewire matched directed edges | Topology |

Prioritize A01–A04 and A15 for the fixed model, then A07 for adaptive depth. Test later modules only after implementing them.

## Scaling and stability

- [ ] Sweep one axis at a time. Try K, M, R in {1, 2, 4}, T in {1, 2, 4, 8} and B in {1, 2, 4, 8}. Log actual parameters and FLOPs. Choose a few T × B pairs to test interaction.
- [ ] Track relative state change, gradient norms and accuracy by revolution. Check whether states converge to wrong answers. Compare response to small input and spine perturbations.
- [ ] For smooth fixed-route updates near a fixed point, estimate the local Jacobian spectrum. Treat it as a local diagnostic. For switching routes, inspect multi-step perturbation growth and the route sequence.
- [ ] Stress the system with 10% and 25% ring removal, spine noise, reduced bandwidth, delayed messages, misrouting, miscalibration, conflicting adapters, distractors, single-domain updates, corrupted checkpoints and exhausted budgets.

## Continual learning study

- [ ] Keep P0 for rollback and P1 active. Train conservative P2 and exploratory P3 independently. Freeze the backbone and record the adapter set for each session.
- [ ] Compare with no updates and one candidate at equal total cost. Separate adaptation data, promotion checks and a final audit set.
- [ ] Track new-task accuracy, retention, forward and backward transfer, sample cost, drift, promotions and rollbacks after 10, 50 and 100 cycles where feasible.
- [ ] Require a predefined improvement on the target metric and bounded regression on each protected metric. Replay rejected candidates offline. Test rollback under concurrent inference.
