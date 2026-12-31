# Test cases and failure criteria

[Handbook](README.md) · Proposed tests, awaiting implementation and execution

## Five blocking checks

Before a main run, pass T01, T11, T21, T06 together with T03, and T22. If a feature is absent, mark its test pending and avoid claiming validation. Save the failing input, seed, device, precision and first divergent tensor.

Use a tiny deterministic fixture with dropout off, fixed weights and two different input lengths. For float32 parity, start with absolute tolerance 1e-5 and relative tolerance 1e-4. Calibrate backend differences with repeated reference runs. Document separate reduced-precision tolerances before testing. Use exact comparisons for IDs, routing permissions and immutable weights.

## Core and recurrence

| ID | Procedure | Acceptance |
|---|---|---|
| T01 | Load identical ChadGPT weights. Run serial parity mode for one pass. | All token logits agree with ChadGPT. |
| T02 | Unroll 1, 2 and 4 passes manually and through the scheduler. | Hidden states agree at every exit. |
| T03 | Backpropagate a nonconstant loss through enabled paths with open gates. | Every intended trainable branch receives finite gradients. |
| T04 | Log per-ring gradient norms for 100 pilot updates. | Investigate any active trainable branch that stays at zero. Exclude intentionally frozen paths. |
| T05 | Increase depth and log pre-clipping norms and clipping frequency. | No nonfinite norm. Flag sustained clipping above the preregistered pilot threshold. |
| T06 | Check activations, loss, gradients and updated weights at maximum depth. | All are finite, including after the optimizer step. |
| T07 | Force the controller to request another pass forever. | Execution stops at the configured ceiling. |
| T08 | Repeat with deterministic kernels, seed, inputs and checkpoint. | Same routes and outputs under the declared tolerance. |
| T09 | Compare mixed precision with the float32 fixture. | Finite values and deviation inside predeclared precision limits. |
| T10 | Save and resume with optimizer, scheduler, sampler and RNG states. | Next batch, learning rate and update agree with uninterrupted execution. |

## Cache and memory

| ID | Procedure | Acceptance |
|---|---|---|
| T11 | Compare full forward with incremental cached decoding at T=1, 2, 4. | Every aligned position agrees for each depth. |
| T12 | Write unique sentinels to each exact cache slice. | Only the requested block, ring and pass return that sentinel. |
| T13 | Run shared K/V with and without cache materialization. | Shared-mode logits agree internally. Report the quality gap versus independent K/V separately. |
| T14 | Cache five tokens, append three in one call. | New queries see keys 0–5, 0–6 and 0–7. Compare against full decoding. |
| T15 | Reactivate a ring after skipping two tokens. | Matches the specified dense or sparse reference, or explicitly rejects unsupported routing. |
| T16 | Cross the cache capacity boundary. | Eviction matches a reference using the same window, or a clear limit error is returned. |
| T17 | Try context sizes L−1, L and L+1 around the limit. | Supported sizes run, excess handled by documented policy. |
| T18 | Interleave requests A and B and compare with separate runs. | Predictions match isolated execution. |
| T19 | Promote an adapter while a request is active. | Old request retains pinned weights, new request uses promoted version. |
| T20 | Repeat 100 equal-size sessions after warm-up. | No retained live request tensors. Separate allocated and allocator-reserved memory. |

## Communication and routing

| ID | Procedure | Acceptance |
|---|---|---|
| T21 | Mutate suffixes after several cut points with fixed random state. | Prefix logits and prefix-dependent routing agree at every pass. |
| T22 | Perturb a disabled ring's weights and outgoing messages. | Active results remain unchanged. Re-enable it as a positive control. |
| T23 | Perturb a downstream ring in the current tick. | Earlier spinal outputs remain unchanged until an allowed feedback step. |
| T24 | Send a single labelled impulse through a radial edge. | Only reachable destinations respond at the specified tick. |
| T25 | Transmit known vectors at increasing bus load. | Plot reconstruction error and retrieval accuracy against a simple pooling control. |
| T26 | Train on balanced tasks and log assignments per ring. | Flag persistent unused eligible rings and compare with loss and task mix. |
| T27 | Bin predicted success probabilities against observed correctness. | Report calibration error and Brier score against a constant baseline. |
| T28 | Delay a worker message and replay a synchronous tick. | Reads use only permitted message versions. |
| T29 | Offer more messages than the bus can hold. | Queue stays bounded. All deferred or discarded messages are accounted for. |
| T30 | Disable a required worker during inference. | Documented fallback or explicit error, with no partial cache committed. |

## Sandbox and continual learning

| ID | Procedure | Acceptance |
|---|---|---|
| T31 | Train P2 and P3 while serving P1. | P1 parameter hashes and fixed probe outputs stay unchanged. |
| T32 | Evaluate improving, tied and regressing candidates. | Only candidates meeting all predefined criteria can be promoted. |
| T33 | Restore P0 following a simulated failed promotion. | Previous weights, manifest and probe outputs restored. |
| T34 | Learn successive tasks and reevaluate earlier tasks. | Report forgetting against a no-replay control and the agreed tolerance. |
| T35 | Evaluate untouched behavioural anchors. | Every protected metric stays within its specified limit before promotion. |
| T36 | Retest old skills after multiple update cycles. | Record task-by-cycle scores with uncertainty. |
| T37 | Insert known malformed, unverified and duplicate records. | Reject or quarantine according to documented rules and record counts. |
| T38 | Supply conflicting labels for identical inputs. | Flag conflict before an update can use the pair. |
| T39 | Serve the same workload with training off and on. | Compare p95 latency, throughput and peak memory to the agreed service budget. |
| T40 | Repeat training, promotion and rollback cycles. | All active manifests resolve, versions are recoverable and histories are complete. |

Tests with continuous metrics are diagnostics until the team records an acceptance threshold. A missing threshold is not a pass.
