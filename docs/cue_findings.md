# Does the cue switch the rule?

At the original 99.5% training reliability, reversing the cue weakened the score of the correct sum relative to its nearest competitor. The errors it introduced were local. Evidence for a small lookup influence appears in the scores, but the predictions never followed a distant lookup answer at the final checkpoint. The original accuracy drop did not replicate across five new seeds.

## Paired comparison

Each model saw the same unseen sum under both cues, crossed with every conflicting dictionary answer. The table restricts answers to distances 2 through 8 in either direction modulo 17. A new error means that the correct cue produced the right sum and the reversed cue produced a wrong answer. A rescue is the reverse. Counts include both operand orders and share problems across keys. Seed variation is more informative than treating rows as independent.

| Cue reliability | Cases | Accuracy change in points, mean ± seed SD | New errors | Rescues | One step away among new | Exact lookup among new |
|---|---:|---:|---:|---:|---:|---:|
| Original 99.5%, 3 seeds | 1,428 | −7.42 ± 5.66 | 106 | 0 | 106 | 0 |
| Random 50%, 5 seeds | 2,380 | 0.00 ± 0.00 | 0 | 0 | 0 | 0 |
| Fresh 99.5%, 5 seeds | 2,380 | +0.21 ± 0.47 | 6 | 11 | 6 | 0 |
| 99.95%, 5 seeds | 2,380 | −5.13 ± 12.30 | 132 | 10 | 73 | 16 |
| 100%, 5 seeds | 2,380 | −21.47 ± 29.88 | 524 | 13 | 259 | 46 |

The fresh 99.5% models went from 2,291 to 2,296 correct. All six newly wrong cases came from seed 83. Replacing the key with one whose answer lay equally far on the other side of the sum left all 2,380 predictions unchanged. Changing the explicit instruction to lookup made the models follow the key on every trial. The design can detect switching when it occurs.

## Scores and causal interventions

All five fresh biased models lost arithmetic margin. The mean correct-sum logit minus the stronger neighboring logit decreased by 0.489, compared with a 0.001 increase in paired random-cue controls. Averaging logits across all 17 keys before computing the margin still gave a 0.469 drop. The misleading cue also increased the actual lookup answer's advantage over its mirrored alternative by 0.104 logits, compared with 10.936 for changing the instruction to lookup. These raw score changes are model-specific, not probabilities of switching.

An exploratory intervention restored the first block's final-position residual from the same problem with a congruent cue. This reduced the lookup preference shift from 0.104 to 0.013 and the arithmetic margin loss from 0.489 to 0.118. Restoring the last feed-forward output instead reduced the margin loss to 0.250 while leaving the lookup shift at 0.108. This suggests partially separable effects. These patches can transfer answer information and do not identify a discrete selector. On the original models the early restoration reduced lookup preference from 0.924 to 0.128 while a 1.498 arithmetic margin loss remained.

## Stress tests and limits

At 99.95%, one seed contributed 129 of 132 new errors. At 100%, two seeds contributed 509 of 524. Permuting the assignment of the 14 distant lookup answers within each problem gives expected match counts of 3.93 and 18.71, compared with observed counts of 16 and 46. This descriptive comparison supports some key-specific attraction. Only two mirrored pairs at 99.95% and one at 100% followed both replacement keys. The fully correlated condition is mixed under the predefined majority criterion. During training its instruction and cue are indistinguishable on non-reject examples. No unique rule is identifiable from that training distribution.

Earlier checkpoints differ. At step 400 the original three models made 103 new exact lookup errors on far trials, falling to 12 at step 800 and zero at step 1200. The fresh 99.5% models made zero at all three checkpoints. Seed, split and dictionary vary together across replications. These tests describe assisted modular arithmetic with explicit rule tokens. They cannot distinguish a noisy internal computation from a perturbed readout or exclude temporarily active competing computations.
