# Where the arithmetic margin is lost

The cue changes the computation before the final readout. The last feed-forward layer (MLP) carries the largest average share of the loss. The input operand vectors stay fixed. A simple rotation of a two-dimensional sum representation explains only part of the effect.

Five new seeds used independent splits, circular operand features and 99.5% badge reliability. Each final model saw 476 pairs of matched trials with lookup answers at least two steps from the sum. The margin is the correct sum score minus the stronger immediate neighbor, measured in logits. Mean loss was 1.275 with a sample SD of 1.155 across seeds. The five earlier fair-badge controls averaged −0.001 ± 0.009. Counts share operands and are dependent.

## Where scores change

| Seed | Margin loss | Residual bypass | Last MLP | Final normalization | New errors |
|---|---:|---:|---:|---:|---:|
| 101 | 3.285 | 0.201 | 2.976 | 0.108 | 121 |
| 113 | 1.058 | 0.142 | 0.512 | 0.403 | 4 |
| 127 | 0.980 | 0.123 | 0.785 | 0.072 | 8 |
| 139 | 0.664 | 0.074 | 0.418 | 0.172 | 0 |
| 151 | 0.386 | 0.055 | 0.141 | 0.189 | 0 |
| Mean | 1.275 | 0.119 | 0.967 | 0.189 | 26.6 |

We replaced the post-attention residual, last MLP update and final normalization divisor with matched clean values in every combination. Averaging the marginal recovery across all replacement orders allocates interactions. These are contributions to the score gap. The MLP can propagate changes originating upstream. Its share of the aggregate loss was 76%, or about 61% excluding seed 101. The final normalization divisor accounted for 15%. Readout weights were fixed in both conditions.

Replacing only the last MLP update restored 0.899 logits on average and corrected 116 of 133 newly induced errors while introducing 17 errors on previously correct reversed trials. Replacing only the bypass restored 0.302 logits, corrected 23 and introduced 25. Single replacements need not add up. These matched patches are diagnostics using the congruent version of each input.

## What happens to the circle

The badge follows the operands. Earlier token states were invariant to cue flips in the causal decoder. The first block's answer state decoded the sum poorly. By the input to the last MLP, a clean-trained linear sine/cosine probe achieved 0.101 steps of mean absolute angular error. Reversal increased it to 0.511. At the final residual the corresponding errors were 0.100 and 0.613. Yet restoring the probe's two directions just before the MLP recovered only 0.020 logits. At the final residual it recovered approximately zero. Decodability overstates the role of this particular plane.

An exploratory second definition used the first sinusoidal component of the 17 training class means. Its plane describes how typical activations vary with sum. The regression plane instead describes directions that predict the sum while discounting nuisance variation. In the class-mean plane before the MLP, restoring angle alone recovered 0.169 logits and radius alone 0.160. Joint restoration recovered 0.403, corrected 102 newly induced errors and introduced 18. Individual gains ranged from −0.211 to 1.514 logits. Equal-norm random changes averaged −0.044. Seed 113 had poor clean angular accuracy in this plane. Restoring all 16 class-mean directions recovered 0.933 logits. Larger subspaces have more capacity to transfer answer information.

A Fourier analysis across the 17 output scores found only 9.7% of clean nonconstant spectral energy in the first harmonic. Restoring that harmonic recovered −0.012 logits. Restoring frequencies 2–8 recovered 1.276. This is an output diagnostic. Swapping seven of eight frequencies replaces most of the score vector and cannot establish a specific internal Fourier algorithm.

## How the cue arrives

A second decomposition varied the last attention layer's cue key/value, answer key/value, answer query and residual bypass in all 16 combinations. Earlier keys and values were identical. The cue key/value accounted for 0.756 logits on average, the answer residual 0.454, query 0.062 and answer key/value 0.003. Seeds 101 and 113 relied mostly on the direct cue path. Seeds 127 and 139 relied mainly on the previous answer residual. These measurements allocate the same margin loss at a different stage and must be kept separate from the table.

The evidence supports a distributed change in the representation feeding the last MLP, amplified or transmitted by its update, with an additional normalization effect. It leaves the precise nonlinear operation unresolved. One seed contributed 121 of 133 new mistakes. Only the original probe and three-factor attribution were specified before evaluation. Route, class-mean, angle/radius and Fourier checks are exploratory.
