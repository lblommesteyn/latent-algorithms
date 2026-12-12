# One-pass recovery by weakening the cue

A development-calibrated change to the input badge recovered 42 net arithmetic answers on 6,528 fresh misleading-cue disagreement trials. The original two-pass method recovered 33 on the same examples. The one-pass method preserved every previously correct lookup answer, including agreement cases. It matched the point estimate under the predefined tolerance. The paired interval leaves equivalence uncertain.

## Independent comparison

| Method | Correct sums under reversal | Change in points | Correct sums with matching cue | Previously correct lookup answers lost |
|---|---:|---:|---:|---:|
| Baseline | 6,287 | 0 | 6,375 | 0 |
| Two-pass neuron averaging | 6,320 | +0.506 | 6,362 | 0 |
| One-pass fitted input adjustment | 6,329 | +0.643 | 6,375 | 0 |
| Fixed halfway input adjustment | 6,230 | −0.873 | 6,375 | 0 |

Each arithmetic column covers 544 disagreements per model in 12 new models. The fitted intervention corrected 51 mistakes and introduced nine. Arithmetic accuracy with a misleading cue rose from 96.31% to 96.95%. Lookup was already perfect on all 13,872 lookup trials with both badges and all keys. Rejection stayed perfect. Reversed arithmetic on agreements stayed at 396 of 408, with two fixes and two regressions.

The one-pass gain was 0.138 points higher than two passes. Its paired 95% bootstrap interval spanned −1.088 to +1.409 points, crossing the −0.25 practical threshold. The interval for gain against baseline was 0.000 to 1.700 points. These percentile intervals resample 12 whole seeds 20,000 times. The models have distinct initializations, splits and dictionaries. Four seeds improved, seven tied and one declined. Seed 421 supplied 32 of the 42 net gains. Removing it left +0.167 points. Four models selected zero intervention. These results support a useful one-pass option on this benchmark, with uncertain transfer across seeds.

## Mechanism and inference cost

The intervention changes the lookup badge embedding toward the arithmetic badge embedding by a scalar chosen separately per checkpoint. A grid search on development trials disallows any new lookup, clean arithmetic or rejection errors. At inference the model sees a single input with the original instruction. Both rules receive the same adjustment for a given badge. There is no rule oracle or second evaluation. The method requires a known, manipulable nuisance token and paired development data. The transformer weights are frozen. A forward hook verified one model call at the original batch size. Isolated examples reproduced batch logits within numerical tolerance. Runtime speedup was not measured.

## Why the approach changed

In a separate first cohort of 12 seeds, an affine ridge map predicted the previous 32-neuron correction using current activations. That single-pass approximation lost two net sums while the paired two-pass method gained 39. It preserved lookup but lost 13 net clean sums. The preregistered variants in results/single-one-pass-summary.json also missed the target. That motivated the independent input intervention above.

On the original five models the input adjustment gained 64 answers (+2.35 points) versus 34 (+1.25) with two passes. On the first 12 it gained 562, including 503 from one model. These are exploratory comparisons. The input adjustment lost zero previously correct lookup answers across all 29 models. A fixed halfway edit lost 26 lookup answers on the original five, so per-model calibration matters. On the independent cohort neither method reproduced the earlier absolute 1.25-point gain.

See results/neutral-neutral.json for fitted strengths, counts and individual regressions aggregated by seed, and results/neutral-summary.json for the grouped comparisons.
