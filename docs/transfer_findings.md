# The shortcut reaches the answer through two attention paths

In ten assisted arithmetic models, blocking the attention link from the answer position to the dictionary key in at most two heads improved accuracy from 84.93% to 92.72% on unseen sums with conflicting keys and reversed badges. This is a net 424 additional correct answers out of 5,440. All 11,560 lookup trials across both badges, agreements and disagreements retained their correct answers. Eight models improved and two already at ceiling selected no edit. These ten models were studied previously, so the path analysis is exploratory.

## 1. Where the competing evidence comes from

Hold the operands, rule and badge fixed. Replace the key by one giving an equally distant dictionary answer on the other side of the correct sum. Measure the logit advantage for the original dictionary answer over that alternative, averaging both directions. The actual dictionary answer is at least two steps from the sum. Average all 24 orders of exchanging four internal signals in the last block to divide interactions among them.

| Path into the final block or its output | Fair training | Shortcut training |
|---|---:|---:|
| Answer state passed forward from block one | 0.133 | 1.812 |
| Direct attention to the dictionary key in block two | 0.048 | 1.250 |
| Other downstream key and value positions | 0.010 | 0.013 |
| Change in the answer query | 0.000 | 0.019 |
| Total key preference, logits | 0.191 | 3.093 |

The first two paths together explain about 99% of this specific key preference. That percentage applies to the score contrast, not the fraction of errors. The contributions reconstruct the measured contrast before rounding. The first block carries a key-dependent signal into the answer residual. The second block reads the key again. Their contributions vary substantially by model. The query change contributes little on average.

The strongest second-block head by development attribution was patched with the opposite key on held-out examples. Preference fell from 3.09 to 1.87 logits. Changing its direct output while holding the last MLP output fixed lowered preference to 1.79. Changing only the downstream MLP response left 3.13. This supports direct competition at the readout. The MLP is still important for distinguishing nearby sums. Its aggregate signed key preference was close to zero, with offsetting neuron contributions. These observations do not uniquely identify a separate rule selector.

For the behavioral intervention, select a single head, one per block, or no edit on development trials. Require zero new lookup errors and maximize correct sums pooled over both badges. Remove only the answer-to-key attention score and renormalize that head. The corresponding arithmetic results for congruent badges were 4,626 to 5,035 correct out of 5,440. Blocking every later position from reading the key in both blocks pushed reversed sums to 97.65% but reduced congruent lookup to 5.4%. Selective blocking retains other routes for genuine retrieval. Full head IDs and alternatives are in results/head-competition.json. For example, seed 467 used head 3 in block 0 and head 2 in block 1, raising reversed sums from 268 to 397 correct out of 544.

## 2. Learned arithmetic without circular features

All operands were categorical token IDs with learned embeddings. The original 1,200-update modulo-17 schedule gave 0% on unseen sums in all five seeds. After longer training at weight decay 0.8 and 1,200 lower-rate settling updates, only seed 499 passed the 90% development gate. Its control and shortcut branches both scored 100%. The original effect therefore remains unreplicated at matched modulus.

At modulus 53, three of five stabilized parents qualified. Controls and shortcuts used the same draws, optimizer state and 800-update budget. Each percentage covers 5,512 disagreements. The correction is the earlier affine removal of key variation fitted on development examples, using only the current pre-MLP state at inference. The edge edit is the separate intervention described above.

| Seed | Parent | Fair control | Shortcut | Copied lookup | Frozen correction | Edge edit |
|---|---:|---:|---:|---:|---:|---:|
| 479 | 96.0% | 91.2% | 0.2% | 98.3% | 5.4% | 0.3% |
| 487 | 100% | 100% | 71.8% | 16.8% | 88.7% | 81.9% |
| 499 | 100% | 100% | 93.5% | 2.0% | 99.3% | 96.7% |

All three retained perfect lookup after correction. In seed 487, blocking just first-layer access to the key recovered 100% arithmetic but destroyed most lookup. Seed 479 was much more impaired. Its correction introduced three arithmetic disagreement regressions and recovered 293 cases that the fair control solved. Even removing key variation by averaging the pre-MLP residual over all keys yielded only 22.6%. The two models that qualified before settling both fell to 0% after shortcut training under their earlier optimizer schedule. Both copied the key on every disagreement, and the tested correction recovered none. Those two runs share parents with the stabilized study and are not independent replications.

## 3. Permutation composition

The model saw explicit arrays for two permutations of five objects and a query i. The target was q[p[i]]. Every test pair of permutations was excluded from training across all five queries. The initial schedule stayed near chance. Moving the query to the final position and starting with easier examples containing an identity permutation enabled four of five seeds to qualify. No identity pair occurred in development or test. Each condition contains 2,560 disagreements, with a 20% uniform five-way baseline.

| Seed | Fair control | Shortcut | Frozen correction | Edge edit |
|---|---:|---:|---:|---:|
| 479 | 100% | 0% | 15.3% | 1.0% |
| 487 | 100% | 100% | 100% | 100% |
| 499 | 100% | 100% | 100% | 100% |
| 503 | 77.3% | 99.96% | 99.96% | 100% |

Seed 479 copied the dictionary answer on all 2,560 disagreements. The correction recovered 392, still below the uniform baseline. Blocking all key access reached 29.1% and reduced lookup to 19.0%. In seed 503 the fair continuation itself deteriorated. The other two remained at ceiling. This experiment demonstrates occasional shortcut takeover, with no reliable cross-task evidence for the same recoverable arithmetic mechanism.

## Limits

The training schedule, problem size and encoding differ between studies. Seeds change initialization, splits and key permutations together. The original heads were mapped after examining earlier results. New transfer trials are small and conditional on learning the task. Perfect shortcut training removes conflicting examples as well as increasing key reliability. Failed rescue cannot distinguish destruction from a code that the tested interventions cannot recover. Exact path accounting applies to the stated counterfactuals in these models.
