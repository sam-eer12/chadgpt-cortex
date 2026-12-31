# ChadGPT-Cortex model family

**Project SLM · Target architecture and development roadmap**

[Handbook](README.md) · [Full 450M architecture specification](ChadGPT-Cortex-450M.md)

Build one configurable architecture with three language model sizes and a synthetic-data debug preset. Start actual language model training with Cortex Mini at 37.75M parameters. Validate the recurrent worker rings, spinal communication, multiplexer and custom decision model before moving to Base and the flagship 450M model.

These are proposed design configurations and calculated parameter budgets. The current [M0–M8 research implementation](07-Implementation.md) provides the initial graph-task experiments. The target architecture requires implementation and integration of the full decision transformer and its scheduling rules.

## 1. Model configurations

| Configuration | Cortex Debug | Cortex Mini | Cortex Base | Cortex Large |
|---|---:|---:|---:|---:|
| Preset ID | `cortex_debug` | `cortex_mini` | `cortex_base` | `cortex_large` |
| Configuration file | [YAML](configs/cortex_debug.yaml) | [YAML](configs/cortex_mini.yaml) | [YAML](configs/cortex_base.yaml) | [YAML](configs/cortex_large.yaml) |
| Unique parameters | 1,577,152 | **37,752,576** | **125,066,752** | **448,379,904** |
| Rounded size | 1.58M | 37.75M | 125.07M | 448.38M (450M) |
| Worker hidden dimension | 64 | 256 | 512 | 1,024 |
| Worker FFN dimension | 224 | 896 | 1,792 | 3,584 |
| Worker query heads | 8 | 8 | 8 | 16 |
| Worker KV heads | 2 | 2 | 2 | 4 |
| Attention head dimension | 8 | 32 | 64 | 64 |
| Concentric levels | 3 | 3 | 3 | 3 |
| Rings per stack | 3 | 3 | 3 | 3 |
| Transformers per ring | 4 | 4 | 4 | 4 |
| Worker transformers | 36 | 36 | 36 | 36 |
| Spinal transformers | 6 | 6 | 6 | 6 |
| Decision transformers | 3 | 3 | 3 | 3 |
| Decision hidden dimension | 32 | 128 | 256 | 512 |
| Spinal hidden dimension | 32 | 128 | 256 | 512 |
| Decision and spinal FFN dimension | 128 | 512 | 1,024 | 2,048 |
| Decision and spinal query heads | 4 | 4 | 4 | 8 |
| Decision and spinal KV heads | 1 | 1 | 1 | 2 |
| Decision control outputs | 28 | 28 | 28 | 28 |
| Communication slots | 8 | 8 | 8 | 8 |
| Vocabulary | 36 | 50,264 | 50,264 | 50,264 |
| Initial context length | 80 | 512 | 1,024 | 4,096 |
| Maximum local revolutions | 4 | 4 | 4 | 4 |
| Maximum stack passes | 2 | 2 | 2 | 2 |
| Maximum global passes | 2 | 2 | 2 | 2 |
| Maximum worker block executions | 576 | 576 | 576 | 576 |

Mini, Base and Large preserve the full cylindrical topology, with worker width as the main scaling variable. The decision and spinal widths are half the worker width, and their FFNs expand by 4×. Their query and KV head counts scale with their width to retain the same head dimension and 4:1 grouped-query attention ratio as the workers.

The Debug preset is a proposed concrete 1–5M configuration using the repository's synthetic graph vocabulary and context length. It exercises the same topology at a smaller width.

### Shared architecture

- Three concentric levels with three axial rings per level, four distinct transformers per ring and six spinal bridges. The 36 worker, six spinal and three decision blocks give 45 distinct transformer blocks.
- Spinal bridges use a down projection, a causal transformer and an up projection with a residual connection. Two shared outward radial projections connect adjacent levels.
- All transformers use pre-LayerNorm, GELU and RoPE. Worker FFNs expand by 3.5×, with bias-free Q/K/V projections, biased attention output and feed-forward projections, and tied input and output embeddings.
- An eight-slot multiplexer mixes information at each token position. Its slot width equals the worker width and its readout feeds subsequent global passes or the tied output head.
- Local, stack and global repeats reuse weights. Initial training uses one pass at each level and fixed routing. The maximum schedule of 4 × 2 × 2 passes permits 576 worker block executions, with decision, spine and communication costs measured separately.
- Exact KV caches distinguish the session, model version, module, global pass, stack pass and local pass as appropriate. RoPE positions follow the absolute token index.
- All language model sizes share the [extended GPT-2 `TOKENIZER_CONFIG` and control-token IDs](ChadGPT-Cortex-450M.md#24-gpt-2-tokenizer-extension), with tied embeddings and internal token masking enabled. Debug uses the synthetic graph tokenizer.

## 2. Central decision model

Train a custom three-block causal transformer from scratch alongside the worker network. It uses the shared token embeddings at the first decision and the latest causal multiplexer readout at subsequent decisions. Its input is projected to half the worker width, and its final hidden state is projected to 28 control scores per token. The decision model shares Cortex's tokenizer, and all its weights are initialized and trained within Cortex.

| Component | Debug | Mini | Base | Large |
|---|---:|---:|---:|---:|
| Input projection dimensions | 64 → 32 | 256 → 128 | 512 → 256 | 1,024 → 512 |
| Control projection dimensions | 32 → 28 | 128 → 28 | 256 → 28 | 512 → 28 |
| Decision transformer parameters | 36,160 | 556,288 | 2,210,304 | 8,811,520 |

The 28 outputs are consistent across all models.

The [450M `DECISION_CONFIG`](ChadGPT-Cortex-450M.md#11-role-and-interface) defines the shared token embeddings and the eight named control-head groups. Each preset scales the transformer and projection dimensions while preserving those groups.

| Indices | Function | Count |
|---|---|---:|
| 0–8 | Worker ring activation | 9 |
| 9–17 | Local halt | 9 |
| 18–20 | Stack halt | 3 |
| 21 | Global halt | 1 |
| 22–24 | Communication priority | 3 |
| 25 | Confidence | 1 |
| 26 | Verification request | 1 |
| 27 | Response request | 1 |

The controller selects rings and reasoning depth, allocates computation, prioritizes communication and requests verification or response generation. A later research extension can use its decisions to guide personality-ring learning. The runtime enforces hard execution caps, causal scheduling and exact cache bookkeeping.

Train routing in four stages.

1. **Fixed routing.** Establish worker capabilities with deterministic schedules.
2. **Supervised routing.** Learn from successful computational pathways and prefer the least costly correct schedule under the chosen cost metric.
3. **Joint optimization.** Balance task accuracy, routing supervision, computational cost, utilization and confidence calibration.
4. **Adaptive learning.** Study improved routing using verified outcomes.

Retain a lightweight MLP router as a research baseline with the same 28 outputs and scheduler. The bias-free input → decision width → 28 GELU MLP contains 2,944, 36,352, 138,240 and 538,624 parameters respectively. The [450M specification](ChadGPT-Cortex-450M.md#12-control-outputs) defines the exact routing semantics, verification precedence and cache rules for all presets.

## 3. Parameter budgets

The estimates use the projection, normalization and weight-sharing conventions in the 450M design.

| Component | Debug | Mini | Base | Large |
|---|---:|---:|---:|---:|
| Shared embedding and tied LM head | 2,304 | 12,867,584 | 25,735,168 | 51,470,336 |
| 36 worker blocks | 1,422,720 | 22,500,864 | 89,828,352 | 358,963,200 |
| Six spinal blocks with projections | 91,008 | 1,433,088 | 5,716,992 | 22,837,248 |
| Decision transformer with projections | 36,160 | 556,288 | 2,210,304 | 8,811,520 |
| Multiplexer projections | 16,384 | 262,144 | 1,048,576 | 4,194,304 |
| Two shared radial projections | 8,192 | 131,072 | 524,288 | 2,097,152 |
| Four shared local-pass embeddings | 256 | 1,024 | 2,048 | 4,096 |
| Final LayerNorm | 128 | 512 | 1,024 | 2,048 |
| **Total** | **1,577,152** | **37,752,576** | **125,066,752** | **448,379,904** |

For transformer width `d` and FFN width `f`, the block count with 4:1 grouped-query attention is `2.5d² + 2df + 6d + f`. Each spine adds two bias-free projections between the worker and spinal widths. The controller adds its input and control projections. Multiplexer slots have fixed distinct encodings, and the four learned local-pass embeddings are shared across rings. Count tied weights once and check the actual implementation against these budgets before training.

## 4. Development roadmap

```mermaid
flowchart TD
    A[1–5M Debug Model] --> B[38M Cortex Mini]
    B --> C{Architecture validated?}
    C -->|No| D[Debug and optimize]
    D --> B
    C -->|Yes| E[125M Cortex Base]
    E --> F{Scaling benefits demonstrated?}
    F -->|No| G[Revise architecture]
    G --> E
    F -->|Yes| H[450M Cortex Large]
    H --> I[Continual Learning Research]
```

### Phase 0 — Debug

- Verify tensor dimensions, recurrence, KV caching and causal information flow.
- Check gradient stability and overfit a small synthetic dataset.
- Test the custom decision model and scheduler on scripted states.

### Phase 1 — Mini

- Complete core regression tests and implement all nine rings, six spines and the multiplexer.
- Train the decision model, beginning with fixed routing.
- Conduct ablations and compare with conventional and recursive transformers.
- Evaluate synthetic reasoning tasks and measure the cost of additional computation.

### Phase 2 — Base

- Investigate scaling behaviour and evaluate natural language modelling.
- Test adaptive reasoning and measure ring specialization.
- Optimize computational efficiency and validate Mini's findings.

### Phase 3 — Large

- Conduct full-scale pretraining and supervised fine-tuning.
- Evaluate standard reasoning benchmarks and compare against established architectures.
- Introduce experimental personality adapters once the base architecture is validated.
- Release research checkpoints and results, then investigate continual learning.

## 5. Training data planning

| Model | Initial experimental training | Larger training target |
|---|---:|---:|
| Debug | 1–5M tokens | 10M tokens |
| Cortex Mini | 50–100M tokens | 750M tokens |
| Cortex Base | 250–500M tokens | 2.5B tokens |
| Cortex Large | 1B tokens | 9–12B tokens |

These are planning budgets for experiments. Profile actual recurrent training cost, cache memory and throughput before committing to the larger targets. Record both consumed training tokens and total computation, including repeated passes and controller execution.

Train each language model size independently from scratch for the first controlled scaling comparisons. Later experiments may evaluate weight expansion, knowledge distillation, progressive model growth, teacher-student training and decision-router transfer.

## 6. Scaling research and reporting

| Figure | Research objective |
|---|---|
| Parameters vs accuracy | Model scaling on held-out reasoning tasks |
| Parameters vs perplexity | Language modelling improvement |
| Parameters vs reasoning depth | Adaptive computation behaviour |
| Parameters vs specialization | Emergence of specialized rings |
| Parameters vs computational efficiency | Accuracy at measured compute and latency |
| Parameters vs convergence | Optimization and recurrence stability |

Use the same tokenizer, held-out evaluations, context length (up to 512 tokens for the common comparison), routing schedules and measurement conventions when isolating the effects of width. Report separate experiments at each preset's full context length and training budget. Three model sizes provide preliminary evidence about scaling behaviour. A reliable scaling law requires more measured configurations. Follow the [graphs and reporting protocol](06-Graphs.md) for run metadata and measured results.

## 7. Configuration implementation

Keep the model topology, dimensions, attention heads, context length, vocabulary, pass caps and routing behaviour configurable through the same architecture interface. The four YAML files in [configs](configs/) are the target presets for that interface.

Validate head divisibility, matching worker and controller input widths, vocabulary and tied-head shapes, ring and spine counts, control-output count and maximum execution count. Count unique parameters on initialization and retain the resolved configuration and tokenizer mapping with checkpoints.

Use [the 450M two-phase specification](ChadGPT-Cortex-450M.md) for detailed causality, tokenizer, routing, cache and integration acceptance tests at every size.
