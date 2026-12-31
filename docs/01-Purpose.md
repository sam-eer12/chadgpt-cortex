# Research purpose

[Handbook](README.md) · ChadGPT-Cortex

## The problem

A decoder can gain extra computation by repeating its transformer blocks. If Cortex gets a better answer after four revolutions, extra computation alone could explain it. This study asks whether **the way blocks exchange information** adds value beyond a simpler loop.

The first paper focuses on generalization to longer chains of reasoning. It also measures the cost of supporting those chains during generation. A negative result that identifies when a simpler model is sufficient is useful.

## Architecture under test

- **Circumference K** counts distinct transformer blocks traversed in order within a ring. Its output becomes the input to the next revolution.
- **Stack height M** counts successive rings connected by a unidirectional spine. A learned bridge may transform the message between neighbours.
- **Radial levels R** are concentric stacks. Outward shortcuts transfer information at corresponding stack positions.
- **Revolutions T** count repeated passes with shared weights. Increasing T adds execution cost without creating new copies of those weights.
- **Bandwidth B** counts shared latent slots per token. A central decision model may later select participating rings and determine when to stop.

For uniform worker rings, the number of distinct worker blocks is K × M × R. Count bridges, adapters, the router, embeddings and the output head separately, counting tied weights once.

## Questions and decision criteria

| ID | Hypothesis | Primary comparison | Evidence to look for |
|---|---|---|---|
| H1 | Structured ring connections improve length generalization. | Fixed Cortex against the shared loop and a degree-matched rewiring | Higher exact-match accuracy on unseen hop counts at matched compute, with uncertainty reported |
| H2 | A learned spine helps transfer information between rings. | Learned bridge against identity and parameter-matched feed-forward bridges | A repeatable gain over both controls on the same problems |
| H3 | Adaptive revolutions allocate compute more efficiently. | Learned halting against a sweep of fixed depths | Lower average inference FLOPs at equal accuracy or higher accuracy at equal FLOPs on the same test mix |

H1 is primary. Evaluate H2 and H3 separately. A win over the plain decoder alone leaves the source of the improvement unresolved. If a rewired graph ties Cortex within uncertainty, report that the experiment cannot establish a benefit from cylindrical connectivity.

## Research boundaries

The original proposal includes specialist and personality rings, a multiplexed global channel, four-state background training and a controller for learning. Preserve these ideas as later studies with separate objectives. The first study holds weights fixed at evaluation. Its results cannot establish autonomous learning, consciousness or AGI.

## Starting references

- [Project SLM](https://github.com/sam-eer12/projectSLM) and [ChadGPT model card](https://huggingface.co/sam-eer12/chadGPT) provide the implementation and published reference checkpoint.
- [Universal Transformers](https://arxiv.org/abs/1807.03819) provides a recurrent-depth comparison.
- [Mixture-of-Recursions](https://arxiv.org/abs/2507.10524) motivates adaptive depth and a separate KV sharing experiment.
- [Coordination Among Neural Modules Through a Shared Global Workspace](https://arxiv.org/abs/2103.01197) motivates a constrained communication channel.

Before claiming novelty, compare the actual execution graph, update rules and training objectives with the closest published systems.
