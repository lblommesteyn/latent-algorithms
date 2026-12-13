# What protects arithmetic during shortcut learning?

**The learned weights had the larger effect in the natural checkpoint crossover. AdamW history changed how much damage those weights sustained. Evidence for either factor determining rescue after collapse was much weaker.** All comparisons use previously studied token-only modulo 53 models. The independent unit is a seed. Results refer to held-out reversed-badge arithmetic disagreements after 800 shortcut updates. All corrections were fit on development pairs.

![Seed-level crossover](../results/isolation/crossover.png)

## Separate weight development from optimizer history

We crossed the same model's weights and AdamW history immediately before and after 1,200 settling updates. Both continuations used the same learning rate, decay and examples. Four seeds passed the 90% development threshold at both starts (487, 499, 607, 631). Their initial mean correct-answer margins all increased during settling. The other four started below threshold at the earlier checkpoint.

| Weights | AdamW state | Raw | Frozen correction | 64 dev updates |
|---|---|---:|---:|---:|
| Earlier | Earlier | 17.0% | 32.8% | 85.1% |
| Earlier | Later | 12.8% | 25.9% | 78.2% |
| Later | Earlier | 98.2% | 98.8% | 96.9% |
| Later | Later | 68.7% | 77.2% | 94.5% |

Among those four seeds the average corrected advantage of later weights was **58.7 percentage points** (paired seed bootstrap 95% interval 21.7 to 81.4). Earlier optimizer state had a 14.3 point advantage (5.6 to 21.1). Across all eight the advantages were 35.3 and 8.3 points respectively. The four-seed contrasts are descriptive. This supplemental experiment was motivated by watching some initial head edits wash out. Changing checkpoints also changes geometry, feature routing and other learned properties. It does not isolate margin as the unique cause.

The [evaluation audit](matched_log.md) restored two previously hidden lookup regressions. Seed 631 scored 0% after correction with either history on earlier weights. Later weights gave 68.5% with later history and 100% with earlier history. Seed 499 stayed above 93% in every combination. Seed 479 improved from 0% with earlier weights to just 5.3% or 9.5% with later weights. No optimizer choice rescued every model.

## Targeted change in initial head strength

In the primary experiment, attenuating one arithmetic-sensitive attention head reduced the starting margin by 8–30% while keeping all four development accuracies at least 90%. The manipulation scales that head's output columns once and allows subsequent adaptation. It also affects other positions and potentially key processing. Each of eight seeds received all four conditions with both answer-bearing and independent keys.

| Initial head | AdamW | Raw with shortcut | Frozen with shortcut | Frozen with independent key |
|---|---|---:|---:|---:|
| Intact | Kept | 36.9% | 44.8% | 95.0% |
| Weakened | Kept | 27.1% | 35.7% | 94.5% |
| Intact | Reset | 15.7% | 22.8% | 67.4% |
| Weakened | Reset | 18.0% | 25.9% | 64.4% |

Averaging over the other factor, intact heads gained 3.0 points after correction (−2.8 to 10.2) and retaining history gained 15.9 (−4.5 to 38.4). The intact-head advantage was 9.1 points with inherited history and −3.2 after reset. Their difference was 12.3 points (2.1 to 26.0), with seed 607 contributing heavily. The corresponding interaction after subtracting the independent-key contrast was 14.8 points (4.1 to 28.0). The reset penalty was larger even without the shortcut. Thus a restart tests general training stability as well as competition. The targeted edit and the much broader settling intervention answer different questions.

## Where optimizer history matters

Using intact settled weights and all eight seeds, clearing first moments alone changed mean corrected accuracy from 44.8% to 44.6%. Also replacing each tensor's second moments by its own mean gave 42.0%, with large opposite changes in 607 and 631. A full restart gave 22.8%. In a supplemental stress test clearing both moments while keeping the mature step counter gave 5.4%. By step 10 that mismatched state moved weights by 8.68% of starting norm versus 1.21% after a clean restart and 0.20% with intact state. This deliberately inconsistent initialization tests sensitivity to bias correction and scale. It is not evidence of an algorithm stored inside the optimizer. The early versus late states also differ in step counter. A single drift magnitude cannot explain everything. With later weights in the four-seed crossover, earlier state moved weights more by step 10 yet preserved more arithmetic.

## Preservation versus recovery

Of 32 primary shortcut forks, 30 lost at least 20 points relative to their own held-out start. **Zero of those 30** reached 90% on both arithmetic and lookup badges with no new lookup errors after the frozen edit. Five passed after 64 development updates, four with retained history and one after reset. These are related forks selected on observed decline. Relearning may reconstruct missing functionality. The 15.9-point average history effect after correction included 15.1 points already present before correction. The additional gain attributable to correction differed by only 0.8 points (−6.3 to 7.2). The comparable intact-head effect on gain was −0.8 (−2.2 to 0.5). Later weights also gave a smaller incremental correction benefit in the natural crossover because they often stayed near ceiling.

The evidence supports protection against damage. It does not identify a reliable determinant of post-collapse rescue or prove erasure. A fresh replication should randomize settling duration and optimizer transfer before evaluating and match exposure to a common degree of impairment to separate the recovery question.

## Data and reproducibility

[Primary protocol](isolation_protocol.md) · [Supplemental crossover](isolation_cross.md) · [Run log](isolation_log.md) · [Primary endpoints](../results/isolation/data.csv) · [Checkpoint crossover](../results/isolation/cross/data.csv) · [Parameter movement](../results/isolation/movement.csv)
