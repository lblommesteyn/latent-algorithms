# Forecasting recovery after shortcuts

**The early circuit measurements did not reliably improve prediction.** By update 25, margin, loss, accuracy, drift and the forecast horizon were at least as useful on average on the new arithmetic schedules. The strongest mechanistic result is a separation between models whose computation returns when key variation is removed and models that remain impaired. No test identifies an erased algorithm.

We reused three earlier modulo 53 parents for exploration. Five of eight fresh categorical arithmetic models qualified (607, 613, 631, 641, 643). Seeds 601, 617 and 619 failed and remained in the unconditional analysis. All four fresh permutation models qualified. No circular inputs. A parent needed at least 90% development accuracy on each rule and badge on disagreements. Each seed changes the split, dictionary and initialization together.

## Forecasts locked before fresh test evaluation

Fit on the three old seed groups, using development outcomes only. Predict at step 25 for steps 400 and 800. The forecast estimates a 20 percentage point decline, net gain from a development-selected frozen edge or hidden correction, and the first successful recovery tier. Lower errors are better. One gain error point equals one percentage point of accuracy. The simple model includes horizon, parent and current accuracy, current loss, margin and whole-model drift. The augmented model adds key support, key-averaged accuracy, operand alignment, two effective ranks, a head lesion and gradient agreement. Neither sees schedule labels.

| Cohort | Seeds | Decline Brier, simple → augmented | Gain MAE, points | Tier MAE |
|---|---:|---:|---:|---:|
| New arithmetic schedules |5|.090 → .122|4.65 → 4.82|1.81 → 1.96|
| Familiar arithmetic schedules |5|.128 → .102|5.84 → 6.35|2.09 → 1.93|
| New schedules, still performing at 25 |2|.212 → .301|5.65 → 4.78|3.10 → 3.53|
| Familiar schedules, still performing at 25 |4|.160 → .122|7.53 → 8.27|2.63 → 2.17|
| All arithmetic starts, all schedules |8|.322 → .336|3.47 → 3.67|1.33 → 1.52|
| Permutation transfer |4|.204 → .364|5.92 → 16.83|2.74 → 4.17|

On the primary comparison, paired 95% seed bootstrap intervals for augmented minus simple were −.013 to +.111 Brier, −1.45 to +1.86 gain points and −.49 to +.52 tiers. The constant forecast scored .137, 5.31 and 2.97. Every one of the 20 primary outcomes declined substantially. This permits calibration error measurement but no discrimination between declining and stable cases. Only two seeds still met the early criterion on these schedules. On familiar schedules, 24 of 30 declined and the directional Brier improvement was uncertain. Only three of 40 permutation forecasts involved a substantial decline. Generalization across tasks failed. The small number of independent seeds, related horizons and out-of-range features limit precision. A low expected gain can reflect either stability or inaccessibility.

Familiar settings were .0003 learning rate and .05 decay with perfect or 99% forced agreement, plus .001 with perfect agreement. Unseen settings were .0006 and .35 with perfect or 99.9% forcing. Both held-out settings therefore test one new optimizer combination. All use reliable badges. See [protocol](forecast_protocol.md), [seed errors](../results/forecast/scores.json) and [scored forecasts](../results/forecast/scored.json).

## What differed about 479?

The three original modulo 53 models are exploratory. A new stream of 800 perfectly reliable key updates at learning rate .0003 and decay .05 reproduced the ordering. These figures are development measurements, reversed badge, conflicts only. Margin compares the correct answer with the strongest alternative. Key support measures the extra lookup-over-sum preference attributable to the particular key compared with averaging over keys.

| Seed | Parent margin | Operand effective rank, start → end | Key support, start → end | Total weight drift | Last MLP drift | Final accuracy | Average logits | Average before MLP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|479|3.29|1.97 → 1.28|0.13 → 12.64|4.2%|13.0%|0.1%|34.9%|25.5%|
|487|5.37|4.21 → 4.05|0.19 → 6.76|4.5%|4.4%|68.3%|100%|100%|
|499|5.30|2.85 → 2.99|0.11 → 3.40|9.5%|5.4%|93.4%|100%|100%|

![Onset and key averaging](../results/forecast/onset.png)

479 needed an extension and still missed the original gate before settling. It had less margin to spare. At update 100 key support reached 0.83 and accuracy was 90.5%. At 200 support reached 5.95 and accuracy was 53.2%. Removing the parent’s most important answer-head variation cost 9.37 logits of margin initially and 1.73 at the end, compared with 11.23 → 8.03 for 487 and 13.24 → 11.49 for 499. These effects depend on downstream sensitivity. A small effect cannot distinguish a failed head from failed use of its output. CKA ended at .832, .996 and .998. The largest whole-model drift occurred in the least impaired model. None of these three cases identifies a causal role for rank.

| Matched change to the low-rate branch | 479 | 487 | 499 |
|---|---:|---:|---:|
| Independent key and random badge |95.8%|100%|100%|
| Perfect key, random badge |0.1%|68.4%|94.0%|
| Force agreement 99% of the time |88.7%|99.3%|99.2%|
| Increase decay to .8 |0%|0%|10.0%|
| Increase rate to .001 |0%|0.2%|65.7%|
| Restart AdamW |0%|0.4%|37.8%|
| Use pre-settling parent |0%|3.5%|62.8%|

Randomizing the badge barely mattered here. Keeping about 1% conflicts often mattered greatly. Conditional on computation, dictionary reliability equals one minus conflict frequency by construction. The forcing probability differs from actual reliability because an unforced key agrees with probability 1/n. Restarting AdamW changes moments and bias correction together. Earlier checkpoints change optimizer and weight history together. The matched decay and rate comparisons support sensitivity to the update rule even when the data are fixed.

## Independent controls and recovery

A [supplemental comparison](forecast_falsification.md) kept reliable badges and optimizer settings fixed and changed only whether compute keys were forced to agree. After 800 updates the five qualified arithmetic models averaged 89.63% on independent keys versus 25.45% on perfect keys at the low rate. The paired penalty was 64.2 points (95% seed bootstrap 48.7–81.4). At the intermediate rate the corresponding means were 79.84% versus 0.27% (penalty 79.6 points, interval 63.9–92.1). Some loss occurred even without forced agreement, particularly in 613. Across all eight starts those comparisons were 62.1% versus 17.4% and 53.6% versus 0.5%. With 99% forcing at the low rate the qualified models averaged 64.64%. At the intermediate rate 99.9% forcing still left only 1.30%.

Held-out reversed disagreement percentages at 800 under the low rate. Frozen selects identity, a single edge or a hidden correction. Transplants restore one or more parent components. Retraining takes 64 updates on development examples. These are arithmetic scores; the tier test also checks both badges and lookup.

| Seed | Parent | Independent | Perfect | Frozen | Transplant | Retrain |
|---|---:|---:|---:|---:|---:|---:|
|607|100|100|47.0|48.8|100|90.1|
|613|95.3|63.3|0|0|94.8|54.0|
|631|100|100|59.5|80.4|100|93.0|
|641|100|100|5.0|8.2|99.8|68.1|
|643|89.7|84.8|15.8|34.7|89.7|55.0|

![Recovery curves](../results/forecast/rank.png)

Across 23 qualified arithmetic forks losing at least 20 points at 800, average within each seed first. Reversed accuracy was 12.1% unchanged, 12.9% with the selected edge and 12.4%, 12.7%, 13.2%, 14.1%, 15.0% at ranks 1, 2, 4, 8 and full. Direct logit correction reached 14.8%. Full shuffled and random controls each reached 12.1%. An equal-size parent-state target reached 18.8%. Random directions match training-set correction norm before independent scale selection. The chosen frozen edit gained 3.6 points (95% seed interval 1.3–6.5), with no lookup regressions. No edge or rank cleared the full criterion on these 23 forks. Fifteen cleared it with transplantation and eight remained unresolved. In 15 of 23 the selected swap replaced everything except the readout, substantial imported computation. Retraining averaged 37.4% and lost at least one lookup on five forks. Seed 643 qualified on development but started below the test threshold. A fixed 90% bar penalizes it even for restoration to its parent.

## Mechanistic taxonomy

- **Accessible but competing evidence.** In exploratory 487 and 499 the key-averaged model solves arithmetic. In fresh 631 under the low rate, restoring the input embeddings and positions alone raised accuracy from 59.5% to 100%. The converse swap left the parent at 98.4%. Effects depend on the rest of the network. Across degraded arithmetic forks replacing only the output readout yielded 12.6% versus 12.1%. Simple readout weight change is insufficient.
- **Interface interference.** In exploratory 479, transferring the descendant’s first-block answer into the parent scored 60.2% raw and 94.9% after development alignment. The opposite aligned direction gave 0.2%. In fresh 641 the corresponding figures were 17.7%, 99.4% and 4.9%. These swaps preserved lookup in both examples. They show that the parent can use the early state. Other parent positions still contain operand information, so these tests cannot prove that the donor independently computed the answer.
- **Functional degradation under tested repairs.** For 631 at the intermediate rate even aligned descendant-to-parent transfer reached only 1.3%. A broader parent transplant reached 100%. A linear interface may fail, or downstream functionality may have changed. For old 479, retraining reached 100% on development but 75.1% on previously examined test pairs. Neither rapid fitting nor failed rescue establishes survival or destruction.
- **Reorganization remains unresolved.** Alignment gains are consistent with a changed code. A fitted map can also compensate for lost information by exploiting correlations. No new set of heads was shown to carry out the same causal computation. Gradient cosine also varied in sign before collapse. Its independent forecasting value was not isolated.

## Composition and limits

All four composition models stayed perfect at the low rate. At the intermediate rate the independent-key mean was 99.97% versus 74.03% with forced agreement. Seed 719 fell to 9.6% while its control stayed perfect. The selected frozen edit restored 38.1%, the parent transplant 100%. Both substantially degraded 800-step composition forks belonged to 719. Their mean rose from 21.1% to 48.7% at rank four with no lookup loss, versus 40.4% for direct logits. In a milder failure, 709 under the fast schedule met the criterion at rank one. There is no independent replication of the severe permutation recovery curve.

The results support multiple degrees of access to earlier computation. They do not yield a reliable early warning rule. The most useful next test would vary pretraining strength independently of optimizer state and sample enough intermediate schedules to include both stable and declining cases at matched early margins. See [log and reproduction](forecast_log.md), [trajectories](../results/forecast/trajectories.csv), [endpoints](../results/forecast/endpoints.csv), [group intervals](../results/forecast/groups.json) and [paired controls](../results/forecast/control/scores.json).
