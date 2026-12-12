# The lookup shortcut competes with retained arithmetic

Eight of ten models lost at least five percentage points on unseen sums after 800 updates in which the lookup key always gave the correct answer. A correction fitted on development activations restored most of that loss with weights frozen. The evidence favors competition that masks a still-functional arithmetic pathway. It does not establish a discrete gate, preservation of every neuron, or an explanation for every error.

## Independent replication

All accuracy columns below are percentages on previously unseen pairs where the two answers disagree, the instruction requests arithmetic and the badge suggests lookup. Each group tests 544 trials per seed. The controlled models use periodic operand features. The five original seeds had previously opened test sets. The five replication seeds used fresh splits and permutations with a locked analysis.

| Cohort | Fair continuation | Shortcut | Frozen correction | Matched random perturbation | Correction gain ± seed SD |
|---|---:|---:|---:|---:|---:|
| Initial five | 100.00 | 87.46 | 97.79 | 84.43 | 10.33 ± 7.56 points |
| Fresh five | 97.65 | 82.39 | 94.04 | 80.42 | 11.65 ± 14.27 points |

The correction fixed 333 of 415 new replication errors and introduced 16 errors on previously correct disagreement trials. Seed 467 accounted for 194 of the 317 net gains. Removing it leaves 123 net gains in 2,176 trials, or 5.65 points. Lookup stayed perfect in both badge conditions across all ten models, including agreement trials. The peak effect varies substantially. Seed 463 started at 88.24% on held-out sums and was retained.

## Phase 6. When interference appeared

The initial five parents continued from update 1200 with identical optimizer states and random draws. A kept independent keys and a fair badge. B made the badge perfectly predict the instruction. The stronger B also made every arithmetic key return the sum. C shared the first 400 shortcut steps before restoring independent keys and fair badges. The key-only control kept a fair badge. Checkpoints record matched operands, instructions, labels and RNG state. Each 800-step branch received 204,800 sequences.

| Initial cohort after 800 updates | Reversed arithmetic |
|---|---:|
| Independent keys and fair badge | 100.00% |
| Perfect badge only | 100.00% |
| Answer-bearing key only | 87.21% |
| Both shortcuts | 87.46% |
| Both shortcuts removed at update 400 | 100.00% |

The change was visible in scores before large accuracy losses. Preference for the lookup value over its equally distant mirror rose from 0.15 logits at the fork to 1.11 at update 400 and 3.39 at update 800. Sum accuracy was still 99.89% at update 400. Early reversal largely prevented the decline.

The late branch restarted from the actual impaired endpoint. Restoring independent examples initially worsened arithmetic to 72.61% after one update and 46.14% after five. It reached 73.38% after 25 and 99.96% after 100. The dip means the reversal trajectory cannot be interpreted as instantaneous unmasking. This is a retraining result. The separate frozen intervention is stronger evidence for retention.

## Phase 3. What survived

At the parent, each seed's last-layer attention head was chosen for arithmetic-selective disruption on development data. After frozen recovery, replacing that same head's answer-position activation with a different operand pair at the same key drove accuracy from 94.04% to 38.93% in replication while lookup stayed perfect. The corresponding initial-cohort result was 97.79% to 10.92%. Resampling the final MLP output after shortcut training cost 67.14 points of arithmetic and 4.34 points of reversed lookup in replication. The original readout alone only brought the impaired models to 82.87%. These results support continued dependence on earlier arithmetic components. Changing a head may disrupt several computations, and its function can change across training.

## Phase 4. Why competition is plausible

The model encountered exactly the same arithmetic with each of 17 dictionary keys. Averaging the final residual over alternative keys while excluding the key under test recovered the true sum on 703 of 756 newly wrong examples across both groups. This is a multi-input diagnostic and erases key information needed for retrieval.

For the distant distractors, 170 of 379 replication errors equaled the lookup answer. In 154 of those 170 cases the key-averaged residual favored the true sum. Adding the actual key-dependent component changed the winner to lookup. Removing only the key-dependent residual bypass fixed 96 copies, and removing only the MLP's key-dependent part fixed 53. The effects overlap. The decomposition holds the original final normalization scale fixed and reconstructs the logits. Swapping in the key-dependent component from other sums produced about 186 matches to the recipient's lookup answer per 2,380 trials when keys matched and 0.58 when keys differed, averaged across shifts. This post hoc test shows transferable key-specific evidence. It cannot identify two fully independent algorithms.

Changing the instruction with operands, key and badge fixed and transferring the first-block answer residual shifted reversed arithmetic toward lookup on 72.35% of replication examples versus 53.79% in A. The reverse transfer induced arithmetic on only 5.29% in B. Such a patch can carry answer content. The asymmetry leaves a separate selector unproven.

## Frozen recovery and limits

Fit a 64-dimensional affine correction to the pre-MLP residual using only development examples. For arithmetic the target is the difference to the residual averaged over all keys for those operands. For lookup the target is zero. Select ridge strength and scale by development arithmetic with lookup preserved. Application uses only the current residual and changes the input to both the MLP and its bypass. The transformer is frozen. The fitted map uses supervision about which development cases request arithmetic. This tests access to an existing computation with additional fitted parameters. It does not show that the unmodified model can spontaneously choose it. The key-averaging and transfer checks are complementary evidence.

The strongest conclusion is partial, reversible interference from the answer-bearing key. Some errors remain unexplained. In this task the key with perfect agreement also removes disagreement examples from training. The experiment cannot separate loss of conflict practice from reinforcement of the shortcut. The result is specific to small assisted modular models.
