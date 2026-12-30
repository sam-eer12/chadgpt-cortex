# Experimental methodology

[Handbook](README.md) · [Test cases](05-Test-Cases.md) · [Figures](06-Graphs.md)

## 1. Build a small, verifiable task

Use directed graph traversal as the primary task. Each of 32 labels has one outgoing edge. Sample a random permutation of labels arranged in a single directed cycle, shuffle the edge list, then ask which node is reached from a given start after h hops. A prediction is correct only when it matches the endpoint exactly.

**Example with four nodes.** Given C→D, A→C, B→A and D→B, start at A. After two hops the answer is D. The intermediate chain is A→C→D. Store it for verification and keep it outside the input.

All single cycles of equal size are structurally equivalent. For this controlled pilot, split by labelled cycle before choosing queries and describe the test as hop extrapolation on the same graph family. For a separate structural transfer test, hold out graphs with multiple cycles or branching inbound edges. Check the distribution of endpoints and shortest cycles for shortcuts.

| Split | Proposed examples | Hop counts | Use |
|---|---:|---|---|
| Train | 100,000 | 1–4 | Weight updates |
| Development | 5,000 | 1–4 | Model selection |
| In-distribution test | 5,000 | 1–4 | Check familiar difficulty |
| Longer-chain test | 10,000 | 5–8 | Primary endpoint |
| Stress test | 5,000 | 9–12 | Exploratory limits |

Balance hop counts, use one query per graph and disjoint graph seeds. Encode h as a repeated step marker so the longer test does not introduce untrained number tokens. Keep node labels atomic. Verify labels by direct traversal and independently by permutation matrix powers. Score the first answer token over the same allowed node vocabulary. Uniform chance is 1/32. Also evaluate an edge-blind baseline to detect shortcuts.

## 2. Specify the forward pass

Start with two serial rings for debugging. Use a larger connected grid for H1 so that meaningful rewiring is possible. A proposed H1 configuration is K=2, M=3, R=2 and T=2. This gives 12 distinct worker blocks plus any bridges. Use the same hidden width, attention style, input embeddings and output interface wherever budgets allow.

1. Embed the prompt and initialise the first ring with those token states. Process the grid in increasing radial level, then increasing stack position.
2. Each ring takes its predecessor's final token states through the axial bridge. The first ring at a new level receives the embedding stream. For outer rings, add the corresponding inner ring's token states through a gated projection. Combine at the same token position only.
3. Run K causal blocks in order. Feed the output back through those same blocks until T passes finish. Use full backpropagation in the reference model. Keep token positions fixed across passes.
4. Read the final outer ring through the shared prediction head. This initial schedule has outward and axial links. It has no same-pass circular dependency between rings.
5. For the optional bus, mix stack outputs separately at each token into B slots. Deliver feedback only in the next global round. Record global rounds separately from local revolutions. Never broadcast future token information into earlier positions.

For ChadGPT parity, disable new branches and gates, set T=1 and explicitly run the original blocks in their original serial order. A different graph can legitimately change logits.

## 3. Establish the cache reference

Allocate independent K/V tensors by request, model version, ring, block and revolution. Track absolute token positions. For a cached prefix of length p, new query j may read key indices up to p+j inclusive, with zero-based indices. Test both one-token and multi-token additions.

Exact cached decoding should agree with a full forward pass of the same model. Sharing keys across revolutions changes the computation. Compare shared-cache quality and memory against exact caching, and test shared-cache implementation parity against its own uncached definition.

## 4. Train in stages

| Stage | Starting design | Exit criterion |
|---|---|---|
| Debug | 1–5M parameters, fixed routing, 128 examples | Five blocking checks pass and training can fit the small set |
| Pilot | 5–15M, one development seed, M0/M1 and the connected model | Verified labels, learnable short chains, stable loss and feasible memory |
| Main | 25–35M target if affordable, paired seeds 17, 29, 43 | Complete matched comparisons and report deviations |
| Replication | Larger model or new task family | Verify whether the same direction persists |

For the pilot, start with AdamW, peak learning rate 0.0003, 5% warmup, cosine decay, global gradient clipping at 1.0 and effective batch 128 examples. Train for up to ten passes over the pilot data. Compute cross-entropy on the answer position. Use development accuracy with lower development loss as the tie-breaker. Log the unclipped gradient norm. These are proposed settings to tune before freezing the main comparison.

## 5. Run the comparisons

- **H1:** Compare a standard decoder, shared loop, fixed connected model and rewired control. Preserve node degrees, edge types, causality and output reachability when rewiring. Verify the new graph is genuinely different. If the grid admits no valid alternative, expand it or report the limitation.
- **H2:** Keep ring routing fixed and replace each learned causal spine with an identity path or a token-wise feed-forward bridge. Log the cost of each option. Use the feed-forward control to separate parameter count from communication.
- **H3:** Evaluate fixed T in {1, 2, 4, 8}. Train a halt head only after fixed-depth runs work. For the pilot, select depth once per problem using its observed prompt. Charge the router and all executed passes to the inference budget. For language modelling, each routing decision must use only its available prefix.

## 6. Analyse and reproduce

For each seed, compute accuracy separately at each hop count. Average the four longer-chain scores with equal weight. Subtract the baseline score from the Cortex score for that same seed. Report every difference, their mean in percentage points and sample standard deviation.

For an example-level 95% interval, resample paired test problems within each hop count 10,000 times, keeping predictions from both models and all seeds together per problem. Take the 2.5th and 97.5th percentiles. Label this interval as conditional on the trained checkpoints. It does not capture training-seed uncertainty.

Benchmark on the same device with fixed batch and input lengths. Warm up 20 iterations, then time at least 100 synchronized iterations. Measure prefill separately from generation. The graph task produces one answer token, so use a separate fixed-length generation workload for sustained decoding and cache growth. Report raw timings and any unsupported configurations.

Reproduce a selected run in a clean environment from its manifest. Retain all seeds and publish the commands, data generator, scoring script and failure analysis.
