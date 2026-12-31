# ChadGPT-Cortex-450M
## Two-phase architecture specification

**Project SLM · Research design v0.1 · 30 December 2026**

[Model family and scaling roadmap](ChadGPT-Cortex-Model-Family.md) · [Large YAML preset](configs/cortex_large.yaml)

Build a custom decision transformer first, then integrate it with nine recurrent worker rings and the extended GPT-2 tokenizer. The proposed configuration totals **448,379,904 unique parameters** under the assumptions below. “450M” is the rounded model name. This document specifies a design. No training or benchmark results are implied.

| Phase | Deliverable | Acceptance criterion |
|---|---|---|
| 1 | Decision model and deterministic routing tests | Produces 28 causal control scores and obeys execution limits on simulated worker states |
| 2 | Cortex worker network, communication paths and tokenizer | Passes tokenizer, cache, causality and integration tests before adaptive training |

## Phase 1 — Build the decision model

### 1.1 Role and interface

Train a small causal transformer from scratch. It shares Cortex’s input representations and has no separate tokenizer, vocabulary head or dependency on another pretrained language model. It chooses where to spend computation. The runtime enforces execution limits and owns cache updates.

For a batch of N sequences of length L, accept states shaped **[N, L, 1024]**. Project to 512 dimensions, run three causal transformer blocks, then project to **[N, L, 28]**. At the first decision use the shared token embeddings. At later checkpoints use the latest causal bus readout for each position. During Phase 1, use synthetic input tensors and scripted bus responses to test the interface before workers exist.

| Parameter | Configuration |
|---|---:|
| Architecture | Custom causal transformer |
| Parameters | 8,811,520 (~8.81M) |
| Transformer blocks | 3 |
| Hidden dimension | 512 |
| Attention heads | 8 |
| KV heads | 2 |
| FFN dimension | 2,048 |
| Context length | 4,096 |
| Control outputs | 28 |
| Tokenizer | Shared extended GPT-2 |
| External model dependency | None |

The decision model's Python configuration is defined as follows.

```python
DECISION_CONFIG = {
    "architecture": "causal_transformer",
    "input_dim": 1024,
    "hidden_dim": 512,
    "n_layers": 3,
    "n_heads": 8,
    "n_kv_heads": 2,
    "ffn_dim": 2048,
    "context_length": 4096,
    "shared_token_embeddings": True,

    "output_heads": {
        "ring_activation": 9,
        "local_halting": 9,
        "stack_halting": 3,
        "global_halting": 1,
        "communication_priority": 3,
        "confidence": 1,
        "verification": 1,
        "response": 1,
    },

    "total_control_outputs": 28,
}
```

A single bias-free projection produces all 28 scores. The named output heads define the groups of scores in their declared order.

```yaml
decision_model:
  architecture: causal_transformer
  initialization: from_scratch
  input_dim: 1024
  hidden_dim: 512
  blocks: 3
  query_heads: 8
  kv_heads: 2
  head_dim: 64
  ffn_dim: 2048
  activation: gelu
  normalization: pre_layernorm
  positional_encoding: rope
  max_context: 4096
  shared_token_embeddings: true
  input_projection_bias: false
  control_projection_bias: false
  output_dim: 28
  output_heads:
    ring_activation: 9
    local_halting: 9
    stack_halting: 3
    global_halting: 1
    communication_priority: 3
    confidence: 1
    verification: 1
    response: 1
  separate_lm_head: false
```

### 1.2 Control outputs

Indices are zero-based and inclusive. Use one 512 × 28 projection and split its output into eight groups. The following score interpretations are proposed defaults for the first implementation.

| Indices | Count | Signal | Runtime interpretation |
|---|---:|---|---|
| 0–8 | 9 | Ring activation | Rank eligible rings. Start with top 3 when sparse routing is enabled. |
| 9–17 | 9 | Local halt | One sigmoid score per ring. Stop repeating that ring when its threshold is met. |
| 18–20 | 3 | Stack halt | One stop score per stack after its last ring. |
| 21 | 1 | Global halt | Stop requesting additional global rounds. |
| 22–24 | 3 | Communication priority | Softmax over active stack outputs to weight bus access. |
| 25 | 1 | Confidence | Estimate answer correctness and check calibration on held-out tasks. |
| 26 | 1 | Verification | Request an available verification step within the remaining budget. |
| 27 | 1 | Response | Request transition to visible answer generation. |

**Scheduling rule.** Start with fixed routing. When adaptive routing is enabled, decide on the observed prefix only. Preserve ring order and use identity bypasses for skipped stages. Do not route earlier training positions using later tokens. If no stack is eligible, fall back to the first worker ring. A halt score stops repetition at its own level. An allowed verification request takes precedence over responding while budget remains. A hard cap always ends recurrence. Record whether verification actually ran.

For the first sparse experiment, fix the active set for a request after processing its prompt. If a newly selected ring needs earlier keys and values, replay its required prefix before use. Never treat missing cache entries as valid history.

### 1.3 Training and comparison

1. **Fixed routing.** Test the controller on scripted states. Once Phase 2 workers exist, train them with all rings active and one pass each.
2. **Supervised routing.** Run several allowed schedules on training examples. Among correct schedules, label the least expensive one under a declared cost metric. Record failures separately when none succeed.
3. **Joint training.** Optimize task loss, routing supervision, measured or estimated compute cost, utilization balance and confidence calibration. Use a differentiable routing relaxation or a separate policy objective for discrete decisions. A hard top-k choice alone does not provide gradients to unselected alternatives.
4. **Adaptive evaluation.** Compare against fixed depths and a lightweight MLP on identical held-out problems. Report accuracy, average worker executions, actual latency, cache memory and confidence calibration.

The original 529,408-parameter MLP used 10 outputs. For a fair control with all 28 signals, use a bias-free 1024 → 512 → 28 GELU MLP with **538,624 parameters**. Keep the same scheduler for both models.

### 1.4 Phase 1 acceptance checks

- [ ] Assert the output shape, index map, finite scores and deterministic tie-breaking.
- [ ] Change a suffix and confirm that earlier control scores remain unchanged in evaluation mode.
- [ ] Force every halt head to continue. Check that the scheduler still terminates at its caps.
- [ ] Test simultaneous verify and respond requests, disabled verification and exhausted budgets.
- [ ] On a small labelled fixture, check gradients and confirm that routing loss can decrease.
- [ ] Log ring choices, pass counts, confidence, stop reason and cost for every decision.

## Phase 2 — Configure Cortex and extend the tokenizer

### 2.1 Worker topology

**Three concentric stacks × three rings per stack × four transformer blocks per ring = 36 distinct worker blocks.** The central decision model is separate from those three worker levels. Each stack has two dedicated spinal transformers. With the three decision blocks, the complete architecture has 45 distinct transformer blocks.

| Radial level | Axial position 1 | Axial position 2 | Axial position 3 | Spine bridges |
|---|---|---|---|---|
| Inner | R1, blocks 1–4 | R2, blocks 5–8 | R3, blocks 9–12 | S1, S2 |
| Middle | R4, blocks 13–16 | R5, blocks 17–20 | R6, blocks 21–24 | S3, S4 |
| Outer | R7, blocks 25–28 | R8, blocks 29–32 | R9, blocks 33–36 | S5, S6 |

```mermaid
flowchart TD
    D[Decision model] --> A[Inner stack]
    D --> B[Middle stack]
    D --> C[Outer stack]
    A -.->|Outward shortcuts| B
    B -.->|Outward shortcuts| C
    A --> M[Eight-slot multiplexer]
    B --> M
    C --> M
    M -->|Next round| D
    M -->|Respond| O[Tied output head]
```

Each ring traverses its four blocks in order. A local repeat sends the last hidden state back to the first block. An axial bridge projects 1024 → 512, applies a causal transformer, projects 512 → 1024 and adds the original input. Radial shortcuts connect corresponding positions outward, with one shared matrix per adjacent pair of levels. Evaluate dependencies in order to avoid simultaneous circular reads.

The bus mixes stack outputs at the **same token index**. Use eight latent slots of width 1024 and a single set of four attention projection matrices. For the budget below, initialize slots with distinct fixed encodings, apply stack priorities to attention scores and mean-pool the resulting slots for a 1024-wide readout. This is a proposed baseline. Measure whether the slots retain distinct information.

### 2.2 Target configuration

```yaml
cortex:
  name: ChadGPT-Cortex-450M
  vocab_size: 50264
  context_length: 4096
  tie_embeddings: true
  worker:
    concentric_levels: 3
    rings_per_stack: 3
    blocks_per_ring: 4
    hidden_dim: 1024
    ffn_dim: 3584
    query_heads: 16
    kv_heads: 4
    head_dim: 64
    activation: gelu
    normalization: pre_layernorm
    norm_eps: 0.00001
    qkv_bias: false
    dropout: 0.0
    position_encoding: rope
    rope_theta: 10000
  spine:
    bridges: 6
    direction: forward
    hidden_dim: 512
    ffn_dim: 2048
    query_heads: 8
    kv_heads: 2
    head_dim: 64
  radial:
    direction: outward
    shared_projections: 2
  multiplexer:
    slots: 8
    hidden_dim: 1024
    heads: 16
    causal: true
  routing:
    controller: decision_model
    target_top_k: 3
    adaptive_halting: true
  reasoning:
    shared_weights: true
    max_local_passes: 4
    max_stack_passes: 2
    max_global_passes: 2
    max_worker_block_executions: 576
  cache:
    strategy: exact_per_pass
  personality_adapters: false
  continual_learning: false
```

### 2.3 Reasoning and cache rules

Pass counts include the first traversal. Each repeat reuses weights. The numbers below assume all nine rings are active.

| Mode | Local × stack × global | Maximum worker block executions |
|---|---|---:|
| Single pass | 1 × 1 × 1 | 36 |
| Local only | 4 × 1 × 1 | 144 |
| Repeat complete stacks | 4 × 2 × 1 | 288 |
| Repeat global computation | 4 × 2 × 2 | 576 |

Begin at 1 × 1 × 1 with fixed routing. Enable local, stack and global recurrence separately. Feed the final stack state back to its first ring only on the next stack pass. Deliver global feedback only on the next global pass. The 576 cap excludes spine, bus and decision costs. Measure those separately.

Keep RoPE tied to absolute token position. Use four shared learned local-pass embeddings. Index exact caches by session, model version, module, global pass, stack pass, local pass and token position as applicable. For a cached prefix of length p, new query j can see keys through p+j inclusive. Test multi-token additions as well as single-token decoding.

### 2.4 GPT-2 tokenizer extension

Keep the original tiktoken GPT-2 vocabulary and both ChadGPT ChatML IDs. Add five Cortex markers. This yields **50,257 + 2 + 5 = 50,264 rows**, with valid IDs 0–50,263. The newline character already works in GPT-2. Use the message role to distinguish user input and assistant output.

| ID | Literal token | Origin | Meaning |
|---:|---|---|---|
| 50256 | `<\|endoftext\|>` | GPT-2 | End of document. Reused for masked padding in ChadGPT. |
| 50257 | `<\|im_start\|>` | ChadGPT | Start a role-labelled message. |
| 50258 | `<\|im_end\|>` | ChadGPT | End a message. |
| 50259 | `<\|think_start\|>` | Cortex | Enter the latent computation stage. |
| 50260 | `<\|think_end\|>` | Cortex | Leave the latent computation stage. |
| 50261 | `<\|verify\|>` | Cortex | Mark a verification request. |
| 50262 | `<\|respond\|>` | Cortex | Begin visible response generation. |
| 50263 | `<\|memory\|>` | Cortex | Reserved for a future memory interface. |

Use `TOKENIZER_CONFIG` when extending ChadGPT’s custom encoding. Retain the base encoding’s merge ranks and regex. Give the extended encoding its own name.

```python
TOKENIZER_CONFIG = {
    "base_encoding": "gpt2",
    "vocab_size": 50264,

    "special_tokens": {
        "<|endoftext|>": 50256,
        "<|im_start|>": 50257,
        "<|im_end|>": 50258,
        "<|think_start|>": 50259,
        "<|think_end|>": 50260,
        "<|verify|>": 50261,
        "<|respond|>": 50262,
        "<|memory|>": 50263,
    },

    "tie_embeddings": True,
    "mask_internal_tokens": True,
}
```

`mask_internal_tokens` enables masking Cortex's internal control tokens during visible response generation. The runtime may insert these tokens at trusted control boundaries.

**Example serialized training fixture**

```text
<|im_start|>user
What is 17 + 25?<|im_end|>
<|im_start|>assistant
<|think_start|><|think_end|><|verify|><|respond|>42<|im_end|>
```

The adjacent markers represent a runtime interval. Actual latent passes occur in the model and consume no text positions beyond any markers explicitly serialized. The runtime can omit verification when unused. Markers alone do not perform reasoning or grant access to tools or memory.

- Encode user text as ordinary text. Insert control IDs only in trusted formatting code. Block internal tokens in user-visible sampling and strip them from the display.
- Keep a separate loss mask for padding and runtime-inserted controls. Preserve genuine end-of-document targets. Train the controller from explicit control labels.
- Resize the tied embedding and output matrix together. When importing ChadGPT's ChatML checkpoint, copy rows 0–50258 unchanged and initialize only five new rows. From base GPT-2 vocabulary size, seven new rows are required.
- Replace hard-coded vocabulary sizes in token counting, batching, loss reshaping and checkpoint validation. Store the tokenizer mapping and version with every checkpoint.

### 2.5 Parameter budget

| Component | Unique parameters |
|---|---:|
| Extended shared embedding and tied LM head | 51,470,336 |
| 36 worker blocks | 358,963,200 |
| 6 spinal blocks with down and up projections | 22,837,248 |
| Phase 1 decision transformer including input and control projections | 8,811,520 |
| Multiplexer projections | 4,194,304 |
| Two shared radial projections | 2,097,152 |
| Four shared local-pass embeddings | 4,096 |
| Final LayerNorm | 2,048 |
| **Total** | **448,379,904** |

For hidden width d, GELU feed-forward width f and a 4:1 query-to-KV head ratio, the ChadGPT-style block count is **2.5d² + 2df + 6d + f**. This includes two affine LayerNorms, biased feed-forward layers and a biased attention output projection. Q/K/V and the additional external projections are bias-free. The controller has no extra final normalization. The estimate excludes additional learned slots, separate verifiers, memory modules and personality adapters. Count tied weights once in the implementation.

### 2.6 Integration checks

- [ ] Round-trip each reserved ID. Confirm ordinary GPT-2 text and prior ChatML IDs retain their encoding. Test literal control strings inside user input.
- [ ] Verify tied matrix shape [50264, 1024] and count unique parameters. Document any difference from the budget.
- [ ] Parameterize ChadGPT’s existing hard-coded 4× feed-forward expansion. The worker width is 3584. Original 4096-wide worker tensors cannot be loaded unchanged.
- [ ] Run serial parity using an identical-width reference with shortcuts and recurrence disabled. Check cached versus full logits at every enabled depth.
- [ ] Mutate suffixes and disabled branches. Confirm earlier outputs and isolated active paths remain unchanged.
- [ ] Check gradients, numerical stability and hard caps before enabling adaptive routing. Run the same workload against the MLP and fixed schedules.
- [ ] Record task accuracy, controller overhead, peak memory, latency, throughput and actual pass counts. Report any failure or regression.

## Implementation references

- [Project SLM worker implementation](https://github.com/sam-eer12/projectSLM/blob/main/SLM/chadgpt.py)
- [ChadGPT ChatML tokenizer](https://github.com/sam-eer12/projectSLM/blob/main/SLM/chatml_tokenizer.py)
- [OpenAI tiktoken](https://github.com/openai/tiktoken)
