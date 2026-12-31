# ChadGPT-Cortex research handbook

**Project SLM · Proposed protocol v0.1 · 30 December 2026**

Can a model trained on short reasoning problems solve longer ones more accurately by circulating information through connected transformer rings? The first study compares Cortex with a standard decoder and a simpler recurrent decoder at measured computational budgets.

## Reading order

| Document | Decision it supports |
|---|---|
| [Research purpose](01-Purpose.md) | What would count as evidence for each claim? |
| [Research guidelines](02-Guidelines.md) | How will we keep comparisons fair and reproducible? |
| [Methodology](03-Methodology.md) | How do we build, train and evaluate the first experiment? |
| [Research coverage](04-Coverage.md) | Which models, benchmarks, ablations and later studies belong in scope? |
| [Test cases](05-Test-Cases.md) | Which failures should stop a run? |
| [Graphs and reporting](06-Graphs.md) | What data must each run capture? |
| [Implementation and run commands](07-Implementation.md) | How to build and run M0–M8 and the four-state controller |

## Architecture specifications

| Document | Description |
|---|---|
| [ChadGPT-Cortex model family](ChadGPT-Cortex-Model-Family.md) | Mini (37.75M), Base (125.07M), Large (448.38M) and Debug, with parameter budgets, training roadmap and scaling experiments |
| [ChadGPT-Cortex-450M](ChadGPT-Cortex-450M.md) | Two-phase architecture specification (decision transformer, 9 worker rings, extended GPT-2 tokenizer) |

| Preset | Configuration | Unique parameters |
|---|---|---:|
| Debug | [cortex_debug.yaml](configs/cortex_debug.yaml) | 1,577,152 |
| Mini | [cortex_mini.yaml](configs/cortex_mini.yaml) | 37,752,576 |
| Base | [cortex_base.yaml](configs/cortex_base.yaml) | 125,066,752 |
| Large | [cortex_large.yaml](configs/cortex_large.yaml) | 448,379,904 |

Begin with the synthetic-data Debug preset, then use Mini as the primary language model experiment. Scale to Base and Large after validating the architecture and measuring the computational cost.

## First run

1. Implement the plain decoder, the shared loop and a fixed two-ring model using the same small transformer block. Use deterministic graph problems with known answers.
2. Validate the generator against a second solver. Run the five blocking checks in the test plan before spending time on training.
3. Overfit 128 examples as a pipeline check. Then run one development seed on fresh data. Verify the short-hop task is learnable before interpreting longer-hop scores.
4. Freeze the protocol, rerun the matched comparisons with independent seeds and produce the primary figures. Leave the held-out test set untouched until configuration selection is complete.

All numbers describing proposed experiments are starting choices. No Cortex training results are reported here. Keep the Markdown files together for relative links to work.
