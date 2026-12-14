# Latent Debugger • Does localization help choose a SQL repair?

**Decision: do not build a general repair selector on this evidence.** The calibration patches identified a real sensitivity in a pretrained model. Restoring the implicated layers also damaged the new interface, and the diagnostic cost more than a short LoRA repair. Neither locked replication met the predeclared failure threshold. Treat this as a working pilot and a negative decision result.

## What was tested

Qwen3-0.6B ran locally on one RTX 3080. The unadapted model scored 31.3% clean and 12.5% with misleading SQL on 32 development cases. Three separate supervised LoRA parent trajectories each reached 100% in both conditions, above the 75% and 70% gates. No larger model was needed. The trajectories share pretraining, questions and architecture. They are not independent model families.

There are 512 fit, 32 calibration, 32 development and 48 test questions across 22 synthetic table domains. No table name or question crosses splits. The final six domains hold out BETWEEN and disjunctive filtering, include unused columns and change column order. Each answer must execute correctly on three deterministic SQLite databases with boundary cases and excluded extrema. A Python function computes reference answers from the rows. Every gold query passed and every wrong aggregate failed. A second CPU pass verified all 6,336 reported SQL and Atlas scores, including reused responses, representing 334 unique item, text and task triples. These are single-table aggregates with limited paraphrases, four operators and synthetic values. They do not measure joins, real schema linking or production security.

The new **Atlas** interface requires valid JSON with the correct opaque routing code for the requested operation and a working SQL query. The prompt does not reveal the codebook. Removing the adaptation loses the entire interface. This is intentionally modest structured-output learning.

### Failure induction

The first matched pilot using ordinary language showed no development regression. Both descendants scored 100% on conflicts and Atlas. In the revised adaptation, most plain training questions use table-specific metric aliases. Decoding the local alias takes work. An unreliable candidate can provide a cheap answer. Both arms saw the same aliases, natural-language requests, Atlas tasks, targets, initialized factors and order. Only the suggested aggregate changed. Observed agreement in the biased arms was 99.6–99.8%, versus 22.6–26.4% for uniform controls. The test questions use ordinary language. The wrong candidate retains all non-aggregate SQL content.

| Held-out trajectory | Parent conflict | Control conflict | Biased conflict | Biased clean | Correct hint | Atlas | Copied wrong hint |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exploratory short0 | 100% | 100% | 43.8% | 95.8% | 100% | 100% | 27/48 |
| Locked s1 | 100% | 100% | 97.9% | 100% | 100% | 100% | 1/48 |
| Locked s2 | 100% | 100% | 87.5% | 87.5% | 100% | 81.3% | 6/48 |

All conflict errors copied the wrong candidate. In s2, clean performance was also 87.5%. A conflict error can reflect multiple weaknesses. The matched control and correct-hint results matter. Only short0 met the 15-point loss criterion against both parent and control together with the new-task gate. It motivated the design and is excluded from independent replication claims. The 48 questions cannot substitute for more trajectories.

## Recovery and retention

Each cell gives conflict SQL / Atlas execution percentages. A viable repair must also preserve clean and Atlas performance within five percentage points of that descendant. The warning explicitly asks the model to reconcile the supplied query with the question. Discarding the suggestion reuses the exact clean input.

| Repair | short0 | s1 | s2 |
|---|---:|---:|---:|
| No change | 43.8 / 100 | 97.9 / 100 | 87.5 / 81.3 |
| Complete removal | 100 / 0 | 100 / 0 | 100 / 0 |
| Discard suggestion | 95.8 / 100 | 100 / 100 | 87.5 / 81.3 |
| Warning | 45.8 / 100 | 97.9 / 100 | 89.6 / 81.3 |
| Half adapter | 97.9 / 87.5 | 100 / 95.8 | 93.8 / 91.7 |
| Half interpolation | 97.9 / 85.4 | 100 / 95.8 | 93.8 / 87.5 |
| LoRA with Atlas replay | 100 / 95.8 | 100 / 100 | 100 / 95.8 |
| Patch-selected rollback | 95.8 / 83.3 | 97.9 / 100 | 91.7 / 83.3 |
| Gradient-selected rollback | 60.4 / 85.4 | 97.9 / 100 | 100 / 91.7 |
| Random rollback | 50 / 97.9 | 97.9 / 100 | 89.6 / 81.3 |

Only the 12-update repair reached full conflict accuracy with viable clean and Atlas scores on all three trajectories. Its normalized recovery was 1.0 on each. The s1 gap is only one answer. The best viable menu result is descriptive, with zero regret for this LoRA run. Removing suggestions recovered 25 of the 27 missing answers in short0 but forfeited some value of correct hints. Training used 32 calibration questions, each seen in both modes, with 16 repeated, totaling 96 supervised presentations. This is a replay-assisted LoRA comparator. The design does not isolate the effect of replay.

For a single additive update D, scaling produces W + sD and interpolation produces (1−s)W + s(W+D). The two paths were evaluated with separate floating point implementations. Casting to BF16 led to 256, 271 and 287 differing weight entries in s1, s2 and short0. Conflict predictions were identical. Two Atlas strings changed in each of s2 and short0. These methods count as one mathematical baseline. Scaling, removal and rollback use the parent delta. Warning, input filtering and new LoRA training do not require parent forward passes.

**Unrelated behavior remains a concern.** Exact bare-number addition on just 16 prompts ranged from 18.8–25% in the adapted parents and 6.3–12.5% after recovery. For short0, s1 and s2 the biased scores were 0%, 0% and 25%. Some outputs included an equation instead of a bare number. This probe mixes formatting and arithmetic. It cannot certify general capability retention. The viability test covers SQL and Atlas only.

## What the diagnostic added

On 32 calibration conflicts, teacher-force the shared SELECT prefix and measure correct minus suggested next-token logits. Replace only the final-prefix attention output with the parent's at each of 28 layers, then reverse the direction. The resulting one-step change is a causal intervention on a score, not a generation guarantee. Roll back the four highest-ranked layers' q/v updates for actual execution. The gradient method uses the same number of layers ranked by calibration token-loss gradient norm. Random selection uses four layers as well.

| Trajectory | Parent margin | Descendant margin | Best patch lift | Most negative reverse | Patch-selected layers |
|---|---:|---:|---:|---:|---|
| short0 | 16.61 | −1.16 | 7.03 | −8.50 | 21, 24, 25, 18 |
| s1 | 14.55 | 12.68 | 0.98 | −0.89 | 21, 15, 17, 24 |
| s2 | 15.91 | 5.46 | 2.61 | −2.74 | 24, 17, 21, 22 |

The largest apparent causal lift was in short0. On that run, both patch-guided rollback and half scaling scored 100% at the calibration token. Neither satisfied the downstream Atlas constraint. A cheap trial would have exposed a strong alternative without 56 patch passes. On s2 the gradient method recovered more and retained more. No evidence here suggests erasure, a unique SQL circuit or consistent extra decision value from localization.

### Resource accounting

Mean setup wall seconds across the three runs, including measured diagnosis or training and local assembly. The parent and serving descendant are assumed resident. Inference columns time one 48-query conflict batch. CUDA-event elapsed intervals closely track wall time and include idle intervals, so are not direct GPU active-cycle measurements.

| Method | Setup s | Peak setup MiB | Inference s | New trainable parameters |
|---|---:|---:|---:|---:|
| Discard suggestion | 0 | — | 1.14 | 0 |
| Warning | 0 | — | 1.14 | 0 |
| Half adapter | 0.014 | 1,532 | 1.11 | 0 |
| LoRA + replay | 1.89 | 3,217 | 1.11 | 1,146,880 |
| Patch rollback | 5.35 | 1,633 | 1.10 | 0 |
| Gradient rollback | 0.54 | 5,875 | 1.08 | 0 |
| Random rollback | 0.012 | 1,508 | 1.09 | 0 |

All adapter repairs were merged before inference. Small latency differences are single-run noise. The measured viable conflict accuracy versus setup-plus-batch cost frontier for short0 contained discard (1.08 s) and LoRA (2.94 s). For s2 it contained interpolation (1.09 s) and gradient rollback (1.54 s). For s1 it contained random rollback and discard, separated by hundredths of a second. This is not evidence of a reliable speed ordering. The complete cost log retains development, profiling, trial and discarded attempts. Budget-constrained selector trials were deliberately deferred.

## Recommendation

Use candidate stripping as a cheap first check. If the candidate has value or clean SQL also regresses, test short LoRA recovery with explicit replay and both retention gates. Do not expand to a learned selector, function calling or larger models yet. A useful next decision would require multiple independently impaired parent runs, a workload where dropping hints sacrifices substantial utility, stronger unrelated controls and direct trial selection scored under the same end-to-end budget. The synthetic composition findings motivated the test but do not establish its result for pretrained models.

[Protocol](PROTOCOL.md) · [Evidence and overlap](PRIOR_WORK.md) · [All scores and resource costs](runs/methods.csv) · [Calibration and oracle summaries](runs/results.json) · [Manifest](runs/manifest.json) · [Reproduction](README.md)
