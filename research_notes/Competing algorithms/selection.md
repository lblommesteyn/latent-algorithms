# Causal control of competing computations

## Has transferable causal control been shown?

### Takeaway

Yes, for directed choices of graph transitions, symbolic rules, and memory versus context. A narrower test asks if the same intervention can restore conditional use of two strategies when a nuisance cue reverses, with no external choice of which strategy each example needs. [Wu et al.](https://arxiv.org/html/2609.39892v1) [Wessel](https://arxiv.org/html/2609.36265v1) [Li et al.](https://arxiv.org/html/2503.10996v1)

### Cited Findings

- Wu et al. trained separate input-state maps for one-hop and two-hop graph transitions. In Figure 3, one-hop accuracy rose from 48.2% to 99.6% on held-out graphs. The two-hop map reached 98.2%. Attention-pattern patching switched the transition. The target-specific map is selected externally. [Shared Weights, Selected Computations](https://arxiv.org/html/2609.39892v1)
- Wessel extracted one vector per symbolic rule. On held-out zero-shot examples, ABA went from 1% to 86% and ABB from 11% to 89%. Ablating retrieval heads reduced those scores to 13% and 29%. The paper includes norm-matched random vectors and describes limitations of its copy-based task. Rule-specific rescue and downstream dependence have precedent. [In-Context Learning Amplifies a Latent Symbolic Circuit, Figure 3](https://arxiv.org/html/2609.36265v1)
- Li et al. found overlapping head contributions to parametric and contextual answers. JuICE uses two passes, tests cross-domain reuse of head selection, and sets scaling on validation data. The direction of desired reliance is provided by the intervention. [Taming Knowledge Conflicts in Language Models, Sections 3–4](https://arxiv.org/html/2503.10996v1)
- Todd et al. show that task representations transported by attention heads can trigger a function in new contexts. They examine how much the output vocabulary alone explains. [Function Vectors in Large Language Models](https://arxiv.org/html/2310.15213v2)
- Panickssery et al. use mean paired residual differences as an inference-time steering baseline. Geiger et al. search rotated subspaces for causal variables, allowing neurons to participate in several roles. [Contrastive Activation Addition](https://arxiv.org/html/2312.06681v2) [Distributed alignment search](https://arxiv.org/abs/2303.02536)

### Inferences

- Fit one correction on development data and apply it identically on all conflicting cases. Score both intended arithmetic and intended lookup. Compare with unconditional rule steering and answer-logit bias. For causal interchange, vary rule evidence at fixed content and cross donors with different answers. Test a downstream block to see if it selectively removes recovery while preserving the other route.
- Require support across independent model seeds. High interchange accuracy alone is compatible with changing readout.

### Gaps

- These sources leave unresolved whether a single development-fitted intervention can undo a reversed shortcut while preserving legitimate shortcut use in the same checkpoint. The search was targeted and cannot establish priority.

## How do learning dynamics constrain interpretation?

### Takeaway

Coexistence, disappearance of behavior, and competition across training conditions have precedents. Single-checkpoint causal recovery requires separate evidence. [Chan et al.](https://arxiv.org/abs/2205.05055) [Singh et al.](https://arxiv.org/html/2311.08360v2) [Gibson et al.](https://arxiv.org/html/2604.12151v1)

### Cited Findings

- Chan et al. report that skewed Zipfian training allows contextual and in-weights performance to coexist. Their abstract also reports effects of burstiness and rare classes. [Data Distributional Properties Drive Emergent In-Context Learning in Transformers](https://arxiv.org/abs/2205.05055)
- Singh et al. observe that in-context performance can rise and subsequently decline as in-weights performance improves while loss falls. They characterize circuit competition as preliminary. [The Transient Nature of Emergent In-Context Learning in Transformers](https://arxiv.org/html/2311.08360v2)
- Gibson et al. study Markov chains, distinguishing one- and two-point statistics crossed with memorization and generalization. Edge mean ablation and training perturbations support circuit accounts. They attribute two diversity thresholds to kinetic competition and representational limits. Their phenomenological gating parameter requires independent validation before interpreting a learned network as having a separable selector. [Distinct mechanisms underlying in-context learning in transformers](https://arxiv.org/html/2604.12151v1)

### Inferences

- Track agreement, arithmetic-only and lookup-only behavior by checkpoint. Compare the same candidate sites across checkpoints. A drop in ordinary accuracy can reflect lost capacity, competition, or readout changes.

### Gaps

- Markov-chain phase results do not determine which mechanism a particular modular model learned. Verify leakage, representation use and intervention specificity directly. Sources were retrieved from arXiv on lukespc. Chan and Geiger were checked at abstract level. The other citations above include full-text checks.
