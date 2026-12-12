# Research log

The original goat-interp environment lacked torch. Reused the desktop 3x3_canbball CUDA runtime read-only. Initial test launch failed before training because a Windows process consumed the configuration command stream. Restored configuration and isolated stdin. Split checks then passed.

The first unconstrained embedding add model fit the batch but scored zero on development at step 2400. Mixed seed 11 showed a similar gap early. Before opening the sealed split, add a separate representation-assisted follow-up. Encode each operand as a point on the unit circle, mapping both through one learned projection. The model must learn composition. Use the same splits and criteria, 1200 steps at 0.001 with 0.05 decay to reduce instability and cost. This changes multiple factors and cannot identify the effect of encoding alone. Analyze both variants, including failures.

Completed 15 token and 15 circular runs with 135 checkpoints. The token runs had occasional loss spikes and poor unseen arithmetic. Selected edits on development were second-block head 3, first-block head 0 and first-block residual respectively. The sealed evaluation failed the recovery criterion. A one-step donor analysis appeared to show strong sum transfer. Expanding to all 16 offsets sharply reduced it. Error inspection and donor experiments are exploratory analyses of the opened split. No edits were refitted from those outcomes. The pilot covers the immediate phases. Developmental forks, cross-task and pretrained validation remain outside these results.

## Cue reversal follow-up

Predefined the far-distractor comparison before testing five new seed/split pairs. Completed ten paired biased and random-cue runs, then ten exploratory runs with rarer or absent cue contradictions. Logged 60 new checkpoints on lukespc. The original accuracy loss failed to replicate. Arithmetic margin loss did replicate. See cue_findings.md for the mirror, permutation, activation and training-time checks. The stress and path analyses use opened splits and remain exploratory.

## Geometry and readout

Completed five new runs and 15 checkpoints on lukespc. Evaluated 18 frozen models including previous controls. The fitted angular probe moved but its two directions carried little causal effect. Explored the class-mean plane, Fourier score components and last attention routes. Both exact decompositions reproduced measured margins within 0.0001 logits. See geometry_findings.md for seed heterogeneity and limits.

## Neuron interventions

Ten new training runs and 30 checkpoints completed on lukespc. Development-selected whole-unit suppression failed the primary arithmetic endpoint. Locked the symmetric cue-averaging follow-up before training five additional models within those ten runs. Its primary 32-unit mask improved aggregate arithmetic and preserved lookup in the new cohort, with heterogeneous effects and clean arithmetic regressions in earlier cohorts. Verified batched evaluation against forward hooks and audited individual regressions. See neuron_findings.md.

## One-pass comparison

Completed 24 new training runs and 72 checkpoints on lukespc. The final-layer ridge approximation missed the target. Before training a second 12-seed cohort, locked an alternative that modifies the badge embedding once. It matched the two-pass point estimate within tolerance and preserved lookup, with substantial seed-level uncertainty. See single_findings.md.

## Phases 3, 4 and 6 together

The perfect badge branch stayed intact. Adding an answer-bearing key induced a delayed decline. Added a key-only control and a late reversal because early reversal largely preceded impairment. Locked the fitted residual intervention and ran five fresh parent/control/shortcut sets. The selective rescue replicated with heterogeneous effect sizes. Matched-key transfer and leave-one-key-out diagnostics are exploratory. See fork_findings.md and fork_protocol.md. Both sets of weights and optimizer states are retained on the desktop.

## Competition and transfer

Mapped matched key replacement across all ten previously studied assisted models. The residual bypass and direct attention to the key dominated the measured contrast. Ran five categorical arithmetic seeds at each modulus and five composition seeds. All short baselines failed the competence gate. The curriculum enabled four composition forks. Three stabilized modulo-53 seeds and one extended modulo-17 seed qualified. Preserved unstable and null results. See transfer_findings.md for the two partial arithmetic recoveries, failed permutation recovery and limitations.

## Complete takeover diagnostics

Evaluated all 64 parent/descendant module combinations in each of three models, key-template subtraction, fixed gates, shared offsets, linear probes, paired relearning and permutation interchange. Expanded the study after seed 487 failed to recover in 800 updates. Frozen tests did not restore the complete task. See survival_findings.md for the retained permutation intermediate and limits of the retraining evidence.
