# Removing cue sensitivity from final-layer neurons

The final MLP uses some of the same units for useful arithmetic and for cue-sensitive changes. Muting entire neurons was unreliable. Averaging only the cue-dependent part of 32 selected activations improved misleading-cue arithmetic by 1.25 percentage points on five fresh models. Lookup gained 14 correct answers and lost none. Most of the benefit came from seed 263.

## Two tests of suppression

First, replace each of 256 answer-position post-GELU activations with its matched clean value on development pairs. Rank by the increase in the sum's margin over its stronger neighbor. In parallel, rank by direct suppression and search attenuation and mask size. All ten development selections favored the direct ranking. On the five fresh whole-unit models, reversed arithmetic fell from 2,629 to 2,601 correct out of 2,720. Both lookup conditions remained perfect. For seed 163, jointly restoring the eight highest-ranked donor units recovered 0.459 logits versus 0.061 for random sets. Units 14, 211 and 162 individually restored 0.248, 0.193 and 0.138 logits. These effects overlap.

The follow-up used five additional seeds. For each problem run both badge values with operands, key and instruction fixed. At the answer position replace each of the 32 highest donor-ranked units with the mean of its two activations. Each selected unit now has the same value under either badge. The remaining activations and residual use the original input. The intervention uses no answer, rule choice or weight updates. It requires two forward evaluations, batched together, and assumes the badge is known and flippable.

| Fresh seed | Reversed sums before | After | Net | Correctly cued sums net | Reversed lookup net |
|---|---:|---:|---:|---:|---:|
| 239 | 534 | 539 | +5 | 0 | 0 |
| 251 | 513 | 512 | −1 | +1 | 0 |
| 263 | 470 | 498 | +28 | 0 | +14 |
| 277 | 518 | 521 | +3 | 0 | 0 |
| 293 | 515 | 514 | −1 | 0 | 0 |
| Total | 2,550 | 2,584 | +34 | +1 | +14 |

Each condition has 544 disagreements per seed. Reversed sum accuracy went from 93.75% to 95.00%. The sample SD of paired changes was 2.23 points. Thirty-two random sets per seed averaged 94.11%. The selected sets fixed 37 errors and introduced three. Excluding seed 263 the net gain was six answers in 2,176 trials. Reversed lookup rose from 2,698 to 2,712 correct. Congruent lookup stayed perfect. No previously correct lookup answer regressed on disagreement or agreement cases. One reversed arithmetic agreement regressed and two improved. Rejection stayed perfect.

On the same fresh models zeroing those 32 units dropped reversed sums to 1,984 and reversed lookup to 2,692. Development-selected whole-unit suppression scored 2,551 and 2,698 respectively. Averaging all 256 units recovered more reversed sums (2,629), with nine previously correct congruent sums lost and a net loss of six. The 32-unit result met the prespecified group criterion in the fresh cohort. It carries no guarantee across seeds. On the two earlier exploratory cohorts the same method gained 35 and 26 reversed sums while losing three and 34 congruent sums respectively.

## Neuron identities

Indices are zero-based within the last MLP, after GELU and before the output projection. They are specific to each trained model. For seed 263, units 167 and 135 individually recovered 0.067 and 0.061 logits with clean donor replacement. Leaving 103 out of the 32-unit averaging intervention cost three correct reversed sums. Leaving out 167 or 131 cost two each. These are conditional effects and cannot be added. For seed 239 the largest leave-one-out loss was two answers at unit 177. The weak individual effects and large cost of zeroing the group favor distributed mixed use. These tests localize causal contributions without proving where the distortion first originates.

The complete rankings, individual donor gains and per-seed outcomes are in results/symmetric-symmetric.json. The first 32 entries of each units list define the fixed mask. results/neuron-audit.json gives each selected unit's leave-one-out impact in the same order. The same-model comparison and leave-one-out results are exploratory. No test labels were used to choose the masks.
