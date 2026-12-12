# Execution requirement

Run every project step on lukespc, the desktop PC with the RTX 3080. This includes repository setup, literature retrieval, dependency installation, data generation, tests, training, interventions, analysis, and figure generation. Keep project files, environments, checkpoints, and results on the PC. The laptop may issue SSH commands and display status. If the PC is unavailable, pause until it is reachable. Before starting a run, verify the hostname and GPU on the remote host.

# Research Project: Latent Algorithms and the Mechanisms of Generalization

## Central research question

Can neural networks simultaneously learn multiple algorithms for solving the same problem, and can we causally identify and manipulate the mechanisms that determine which algorithm is executed?

In particular, investigate whether a transformer can possess a generalizable algorithm internally while relying on a non-generalizable shortcut during normal inference.

Can we recover latent generalization through targeted activation interventions alone, without updating model weights?

This is primarily a mechanistic interpretability research project, not an inference optimization or model performance project.

Do not assume the hypothesis is true.

## Environment

Local hardware:

- RTX 3080, 10 GB VRAM
- Ryzen 7 5800X
- 64 GB RAM
- NVMe storage

Inspect my existing `goat-interp` repository and reuse relevant activation patching, causal tracing, ablation, probing and small-model training infrastructure.

Create a standalone repository named `latent-algorithms`.

Use local compute. Do not incur paid cloud costs. Keep experiments small, reproducible and scientifically informative before scaling.

## Phase 0: Literature and novelty

Conduct a targeted literature review covering:

- Grokking and mechanistic circuit formation
- Memorization versus algorithmic generalization
- Competing neural circuits
- Shortcut learning
- In-context learning versus in-weights learning
- Latent capabilities
- Mechanistic interpretability of algorithm selection
- Causal abstraction and interchange interventions
- Activation steering and circuit suppression

Starting points:

- Progress Measures for Grokking via Mechanistic Interpretability: https://arxiv.org/abs/2301.05217
- Unified View of Grokking, Double Descent and Emergent Abilities: https://arxiv.org/abs/2402.15175
- Distinct Mechanisms Underlying In-Context Learning in Transformers: https://arxiv.org/abs/2604.12151

Independently verify all citations and investigate newer related work.

Do not claim that circuit competition, memorization circuits or activation steering are novel.

Identify whether previous work has demonstrated a causally manipulable algorithm-selection mechanism that transfers across inputs, tasks or distribution shifts.

If the exact proposed question is already answered, identify a narrower unresolved question before proceeding.

## Phase 1: Construct a controlled algorithm-competition benchmark

Design a synthetic environment where two computational strategies can produce identical answers on some inputs but disagree on others.

Example:

- Algorithm A: computes modular addition.
- Algorithm B: retrieves a memorized answer from a lookup table or an in-context association.

Construct training distributions where both mechanisms can be learned and neither is universally sufficient.

Independently manipulate:

- Shortcut reliability
- Availability of memorized examples
- Evidence supporting each algorithm
- Training frequency
- Compositional complexity
- Context length
- Distribution shifts

Include independently generated conditions where:

1. Both algorithms agree.
2. Only Algorithm A is reliable.
3. Only Algorithm B is reliable.
4. Both produce plausible but conflicting answers.
5. Neither algorithm is sufficient.

Ensure that the task contains enough observable information to determine the intended answer. Do not confuse irreducible ambiguity with model failure.

The key experimental design requirement is that the model has opportunities to learn both algorithms without being explicitly architected to contain two separate circuits.

Establish exact algorithmic baselines and test for unintended shortcuts or dataset leakage.

Use modular arithmetic as the initial debugging environment. Subsequently consider compositional functions, permutation tasks, graph traversal or synthetic symbolic reasoning.

## Phase 2: Train small transformers

Start with approximately 100K to 5M parameter decoder-only transformers.

Train matched models under different distributions:

- Algorithmic examples only
- Memorization examples only
- Mixed examples with complementary algorithm applicability
- Mixed examples with systematic shortcut correlations
- Mixed examples with changing shortcut reliability

Save frequent checkpoints throughout training.

Measure:

- Training and held-out accuracy
- Performance on algorithm-disagreement examples
- Compositional generalization
- Shortcut dependence
- Logit differences between competing answers
- Learning dynamics across checkpoints

Identify checkpoints where the model demonstrates knowledge of both algorithms under different conditions.

Do not interpret high training accuracy as evidence that both mechanisms exist.

## Phase 3: Discover and reverse-engineer competing circuits

This is the core scientific contribution.

Determine whether the two algorithms are implemented by:

- Distinct attention heads
- Distinct MLP components
- Different residual-stream subspaces
- Overlapping circuits
- Shared computational components
- Context-dependent configurations of the same circuit

Use:

- Direct logit attribution
- Activation patching
- Path patching
- Causal tracing
- Mean and resample ablation
- Attention-head interventions
- MLP interventions
- Weight and activation analysis
- Linear probes as exploratory diagnostics
- Sparse autoencoders only where justified

Do not stop at identifying features correlated with algorithm choice.

Reverse-engineer the computation and formulate an explicit mechanistic explanation.

Evaluate each proposed circuit for necessity, sufficiency, faithfulness and specificity.

Test whether a circuit attributed to one algorithm selectively affects that algorithm while preserving the other.

Use matched negative controls to exclude generic answer-generation components.

## Phase 4: Identify the mechanism of algorithm selection

Investigate whether the model has a separable mechanism that selects, suppresses or weights competing computational strategies.

Consider multiple competing explanations:

A. Both algorithms execute, and their outputs compete in the residual stream.

B. A context-dependent mechanism determines which algorithm executes.

C. Both mechanisms share components, with their effective computation changing according to context.

D. The model has learned a single hybrid algorithm.

E. Apparent algorithm selection is an artifact of the readout or intervention method.

Test these explanations rather than assuming an explicit selector exists.

Investigate whether algorithm selection is driven by:

- Contextual evidence
- Familiarity
- Uncertainty
- Shortcut reliability
- Input structure
- Learned priors
- Conflict between intermediate computations

Construct matched counterfactual input pairs that vary evidence favouring one algorithm while holding problem content fixed.

Use interchange interventions to test whether patching candidate selection mechanisms changes which computation is performed without directly inserting the correct answer.

## Phase 5: Attempt to unlock latent generalization

Identify cases where a model fails using its default computation but may possess a functional alternative algorithm.

Freeze all model weights.

Apply targeted causal interventions to:

- Suppress shortcut computation
- Restore a candidate generalization circuit
- Alter a candidate algorithm-selection mechanism
- Modify the contribution of competing computational paths

Evaluate whether these interventions improve performance on genuinely unseen problems.

Fit all intervention parameters on development data only. Do not use held-out labels, correct-answer activations or oracle algorithm choices during deployment-style evaluation.

Compare against:

- Unmodified model
- Random matched interventions
- Random directions with matched norms
- Generic activation steering
- Direct output-logit modification
- Circuit-specific ablations
- A small fine-tuning baseline
- An oracle intervention, reported separately

Distinguish genuine algorithmic recovery from merely biasing the model toward a particular output.

A successful intervention should work across many independently generated inputs and answers, including combinations never observed during intervention discovery.

Test whether recovered generalization preserves unrelated capabilities.

## Phase 6: Developmental dynamics

Investigate when competing algorithms emerge during training.

Using intermediate checkpoints, determine:

- When memorization becomes functional
- When generalizable computation becomes functional
- Whether one algorithm suppresses another
- Whether a candidate selection mechanism emerges before or after the algorithms
- Whether apparent capability emergence reflects circuit formation or a change in circuit dominance

Fork training runs from identical checkpoints and manipulate the subsequent reliability of shortcuts.

Test whether previously learned algorithms are destroyed, retained, repurposed or merely suppressed.

Investigate whether reversing the training distribution reverses the internal mechanism.

Control for changes in total training tokens, optimizer state and weight decay.

## Phase 7: Cross-task and pretrained-model validation

Only proceed after establishing a credible mechanistic result in the controlled environment.

Test whether findings generalize across:

- Architectures
- Model sizes
- Random seeds
- Algorithm families
- Training distributions

Investigate whether a similar phenomenon appears in existing open-weight language models.

Possible settings include factual recall versus contextual evidence, memorized arithmetic versus compositional arithmetic, or reasoning shortcuts versus systematic reasoning.

Use small pretrained models that can be meaningfully instrumented on the RTX 3080.

Do not claim that synthetic results explain real-world language model reasoning unless supported by direct evidence.

## Falsifiable hypotheses

H1: A single transformer can simultaneously contain functionally distinct computational mechanisms for the same task.

H2: The presence of a generalization circuit does not guarantee that it determines the model's final prediction.

H3: Algorithm choice is causally influenced by identifiable internal computations rather than being solely an emergent consequence of output competition.

H4: Targeted inference-time interventions can recover latent generalization without updating model weights.

H5: Intervention effects generalize to unseen problem instances and are not explained by answer bias or generic changes in confidence.

H6: Behavioral transitions during training can reflect changes in the dominance of existing circuits rather than the creation of entirely new capabilities.

Treat every hypothesis as potentially false.

## Scientific standards

- Establish development and sealed test splits before experimentation.
- Predefine primary metrics and success criteria.
- Evaluate across multiple independent training seeds.
- Record all failed experiments and negative results.
- Match intervention magnitudes and include appropriate controls.
- Distinguish decodable representations from causally used representations.
- Distinguish algorithm recovery from answer steering.
- Do not use the same examples to discover and validate a circuit.
- Test alternative mechanistic explanations.
- Report uncertainty and effect sizes.
- Do not manufacture novelty or favourable outcomes.

## Immediate execution

Begin with Phases 0 through 3 and a small preliminary experiment from Phase 5.

1. Inspect my existing repositories and hardware.
2. Verify the literature and identify a specific unresolved question.
3. Implement the smallest controlled benchmark capable of distinguishing competing algorithms.
4. Train matched baseline models and mixed-distribution models.
5. Establish whether both algorithms are behaviorally present.
6. Perform causal interventions to investigate their computational implementations.
7. Attempt one carefully controlled latent-generalization intervention.
8. Document results and select subsequent experiments based on empirical evidence.

Maintain:

- `README.md`
- `docs/literature.md`
- `docs/novelty.md`
- `docs/methodology.md`
- `docs/research_log.md`
- `docs/findings.md`
- `configs/`
- `experiments/`
- `tests/`
- `results/`
- `figures/`

Prioritize scientific discoveries over engineering infrastructure.

Work autonomously through implementation, testing, training and analysis. Begin with small pilot runs and expand only when justified.

The desired outcome is an empirically supported mechanistic explanation of how learned algorithms coexist, compete and influence generalization inside neural networks.