# A misleading cue reduced arithmetic precision

**The frozen correction failed.** Across three assisted biased models, reversing the badge lowered held-out sum accuracy from 98.04% to 90.44%. The correction scored 90.38%. The paired change was −0.06 percentage points with a sample SD of 0.70. Individual changes were −0.55, −0.37 and +0.74 points. The predeclared 10-point threshold exceeded the average available headroom of 9.56 points. The near-zero gain also fails a weaker improvement test.

| Method | Congruent sum | Reversed sum | Reversed lookup |
|---|---:|---:|---:|
| Frozen baseline | 98.04 | 90.44 | 99.69 |
| Selected activation edit | 96.08 | 90.38 | 99.63 |
| Random directions | 97.70 | 89.80 | 99.82 |
| Generic rule steering | 94.30 | 88.54 | 100 |
| Output correction | 98.04 | 91.18 | 99.75 |
| Development fine-tuning | 99.20 | 93.38 | 100 |
| Oracle badge | 98.04 | 98.04 | 100 |

All entries are percentages on disagreement examples. Congruent lookup stayed at 100%. Seed 37 lost 5.88 points on congruent sums with the edit. Rejection remained perfect. All 156 reversed sum errors lay one modular step from the target. Only 15 also equaled the dictionary value. This pattern favors perturbation of arithmetic precision over wholesale switching to retrieval. Some errors could still reflect competition.

## Where the two behaviors depend on the network

On congruent trials, resampling the last feed-forward output at the answer position reduced sum accuracy from 98.04% to 16.91% while lookup remained at 97.73%. Mean replacement gave 29.53% and 100%. Resampling the first block's answer residual left 72.18% sum and 29.29% lookup. This asymmetric dependence is consistent with an earlier route carrying key information and a later transformation particularly important for sums.

Replacing all second-block head outputs with a changed-pair donor transferred its sum 71.74% of the time. Holding the following feed-forward output fixed reduced that to 10.88%. Transfer varied markedly by seed (94.12%, 100%, 21.12%). Swapping the first residual transferred changed keys at 71.81% and changed sums at 2.07%. Swapping only the last feed-forward output transferred a one-step sum change at about 98%, falling to 26.23% across all nonzero offsets and 1.61% for changed keys. Changing irrelevant content preserved baseline congruent accuracy. The last feed-forward output appears to work jointly with the residual. Its apparent sufficiency depends heavily on donor distance.

## Scope and next experiment

Ordinary token models failed to generalize addition within budget. Mixed models averaged 1.41% on congruent unseen sums and 100% on lookup. The assisted mixed models scored 97.86% and 100%. Assisted changing-reliability models reached 99.51% on reversed sums. Both behaviors are present with periodic inputs. The current results leave independent algorithms, a shared hybrid computation and a separable selector unresolved. They give no evidence of successful latent recovery or transfer to language models.

The next controlled test should vary the distance between sum and distractor on new splits, counterbalance both directions and vary the badge while fixing content. Measure whether the prediction moves toward the distractor or a neighboring residue independently of distractor position. Match optimization schedules between encodings. Require a substantial development deficit before a new recovery experiment. Cross-task scaling awaits stronger evidence.
