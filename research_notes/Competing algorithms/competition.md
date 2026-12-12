# Competition, grokking and shortcuts

## What does prior work establish?

### Takeaway
Gradual formation of a modular circuit and delayed changes in behavior have mechanistic precedent. Competition has multiple possible explanations. [Progress measures](https://arxiv.org/abs/2301.05217) [Circuit efficiency](https://arxiv.org/abs/2309.02390)

### Cited Findings
- A small modular-addition transformer learned trigonometric composition in Fourier space. Weight and activation analysis plus frequency ablation supported separate phases of memorization, circuit formation and cleanup. [Progress measures for grokking via mechanistic interpretability](https://arxiv.org/abs/2301.05217)
- A proposed tradeoff between learning speed and logit production per unit norm predicts partial grokking and regression after generalization. [Explaining grokking through circuit efficiency](https://arxiv.org/abs/2309.02390)
- A competition framework relates four learning regimes to model and dataset size, and extends to multitask emergence. [Unified View of Grokking, Double Descent and Emergent Abilities](https://arxiv.org/abs/2402.15175)
- Scaling logits and softmax numerical collapse can influence generalization timing in unregularized models. [Grokking at the Edge of Numerical Stability](https://arxiv.org/abs/2501.04697)
- In modular multiplication, removing coherent paths to held-out pairs or randomizing labels reduced generalization despite matched counts and marginals. [Algebraic Generalization through Coherent Bridges](https://arxiv.org/abs/2612.03180)

### Inferences
- Record logit margins and test the causal role of frequency components before assigning a mechanism. Check whether split construction explains failures.

### Gaps
- These abstracts leave open whether a fixed activation edit can preserve keyed retrieval while restoring addition under cue reversal.

## What counts as a shortcut?

### Takeaway
A cue is suspect when a label-preserving transformation breaks performance. [Shortcut learning](https://arxiv.org/abs/2004.07780)

### Cited Findings
- Decision rules may transfer poorly despite strong conventional performance. [Shortcut Learning in Deep Neural Networks](https://arxiv.org/abs/2004.07780)
- Equivalent compositions inflate apparent generalization and changing context coverage can depress it. [Evaluating Compositional Generalization in Transformers](https://arxiv.org/abs/2611.13498)
- Monotone rescaling of objectives exposed fragile feature-based algorithm selection when underlying optimizers were rank invariant. This concerns an external selector. [Shortcut Learning in Feature-Based Algorithm Selection](https://arxiv.org/abs/2611.20440)

### Inferences
- Flip only the badge while fixing the answer. Hold both operand orders out and measure matched task preservation. Key lookup is valid when requested.

### Gaps
- Abstract-level verification on the PC. No exhaustive priority determination or independent replication of cited results.
