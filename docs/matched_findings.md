# What survives after a transformer stops using an algorithm?

A transformer can lose all observable composition accuracy and still produce an intermediate signal that a working downstream circuit can use. How long it remains usable depends on training after the behavioral failure. This distinction replicated across five fresh, qualified two-stage models. Predicting which block to fine-tune from that signal failed.

## First takeover and prolonged exposure

The task was to compute q[p[i]] from two permutation arrays or retrieve a dictionary answer, according to an instruction. A perfectly reliable key made composition redundant during shortcut training. Five of six new models qualified (901, 902, 904, 905, 906). Seed 903 reached only 68.3% on its weakest development condition and remains in the raw matrix. The earlier 479 case was excluded.

At the first checkpoint with at least 99% copying on development conflicts, held-out reversed computation averaged 0.3%. To test the intermediate, replace only the recipient’s first-block answer vector with a donor’s key-averaged vector, holding all other recipient activations fixed. The target is the recipient’s second permutation applied to the donor’s first answer. Neither original answer can be correct on the retained examples. The donor's original tokens never enter the recipient. Scores measure hybrid answers, not ordinary task accuracy.

| Source and recipient | First takeover | Update 1,600 |
|---|---:|---:|
| Parent into parent, raw | 52.4% | 52.4% |
| Descendant into parent, raw | 30.0% | 19.1% |
| Descendant into parent, dev-aligned | 53.1% | 19.8% |
| Wrong aligned donor | 19.3% | 19.8% |
| Aligned random network | 20.2% | 20.2% |
| Shuffled alignment | 17.8% | 19.8% |
| Descendant into itself, raw | 23.9% | 20.0% |

Development alignment also beat the strongest negative control in each seed at first takeover. The five advantages were 39.6, 20.1, 28.4, 49.2 and 24.9 points. At the nearest severe checkpoints the mean advantage was 32.1 points. Both replication criteria passed. The same-state raw test inside the descendant showed little usable access on average, with variation across seeds. A fitted map and the parent provide considerable help. The comparison supports usable intermediate information without establishing an intact end-to-end circuit. The disappearance of transfer at 1,600 does not establish erasure.

![Permutation survival](../results/matched/survival.png)

## What changed after takeover?

After observing the decline, fork one live checkpoint and AdamW state per qualified seed at the original takeover time. Keep the shortcut, examples and learning rate fixed and change only weight decay. At update 1,600 both conditions had zero held-out composition accuracy in every seed. The parent could use the aligned intermediate at 52.4% with decay .05 versus 19.9% with .8. The raw contrast was 30.9% versus 19.2%. Reinstating independent keys at .8 instead reached 87.9% ordinary accuracy and could teach the algorithm again.

| Seed | First takeover transfer | Continued .8 | Continued .05 |
|---|---:|---:|---:|
|901|60.7%|19.7%|59.3%|
|902|39.9%|19.3%|39.5%|
|904|49.3%|20.3%|48.7%|
|905|69.7%|20.0%|68.5%|
|906|46.0%|20.2%|45.9%|

The paired transfer difference was 32.5 points (95% seed bootstrap interval 24.0 to 41.4). Even without alignment the difference was 11.7 points (4.8 to 20.4). Because the comparison was prompted by the original time course, it is exploratory. The randomized unit for the original duration comparison was a parent. Here the contrast changes only decay after a common branch point.

### Can equally impaired endpoints relearn?

Repeat the shared-state fork and restart AdamW at .0003 with decay .05 on identical, balanced development draws. Every high- and low-decay model started at 0% held-out conflict accuracy. All five lower-decay models improved faster by step 256. Their mean advantage was 78.1 points (paired bootstrap 77.0 to 79.3). This compares the same five seeds again, not five more replications.

| Source | 16 steps | 64 | 128 | 256 | Strict successes at 256 |
|---|---:|---:|---:|---:|---:|
| Continued decay .8 | 0.5% | 0.0% | 5.4% | 16.1% | 0/5 |
| Lowered decay .05 | 3.1% | 15.7% | 57.2% | 94.2% | 3/5 |
| Scratch | 20.7% | 0.6% | 8.1% | 17.5% | 0/5 |

The two lower-decay misses were 901 (two newly incorrect lookup examples) and 905 (below 90% computation). Matched steps and a fresh optimizer rule out continuation of the old moment buffers during repair. Weight decay could also affect plasticity and other stored features. Transfer and relearning moving together does not establish that the transferred signal mediates the effect.

### Can parameter scale explain the difference?

An exploratory falsification test rescaled each learned tensor to the corresponding norm in the other endpoint of its pair, keeping tensor directions fixed. For the high-decay models this lifted aligned transfer from 19.9% to **47.6%**, 27.0 points above the strongest controls on average. Yet after 256 matched updates accuracy remained 16.5%. Even before those updates the intervention reduced lookup from 100% to 86.1%. Scaling the low-decay models in the opposite direction left 26.5% transfer, 16.7% after retraining and 67.4% initial lookup. These are destructive diagnostics, not viable repairs. The norm donor supplies information and a fresh alignment is fitted. One cannot conclude that the original code was erased, that scalar size alone determines learning speed, or that successful transfer guarantees practical recovery.

## Did the surviving signal identify what to repair?

No. At the severe checkpoint, the development transfer rule chose the downstream block in all five seeds. Gradient norm chose the upstream block in all five. These policies train exactly 49,984 parameters with identical 64 batches each. The random baseline averages both choices exactly. Updating the upstream block costs more backward computation. Full and scratch train 102,406 parameters.

| Selection | Composition | Lookup | Seeds passing both rules without lookup regression |
|---|---:|---:|---:|
| Transfer, probe or parameter drift | 31.1% | 96.9% | 0/5 |
| Gradient norm | 62.6% | 98.8% | 0/5 |
| Random, expected | 46.8% | 97.8% | 0/5 |
| Full model | 78.8% | 99.8% | 1/5 |
| Scratch | 0.6% | 98.1% | 0/5 |

All three tied rules selected exactly the same block. Gradient selection won in each seed. Upstream changes can affect both intermediate content and routing. The swap result identifies what an external recipient can use, which does not tell us which parameters can most efficiently change the original network. These findings contradict H4 for this rule and budget.

## Three-stage extension

Two of three categorical models learned r[q[p[i]]] (951 and 953). Seed 952 achieved 21.8% on held-out reversed computation. For 951, the aligned first and second intermediate transfers at takeover reached 70.2% and 54.2%, compared with 71.7% and 63.2% in the original parent. Both fell to about 17% by the end, near their controls. For 953 the first transfer reached 53.1% versus a 51.5% parent baseline. The second-stage parent control itself reached only 6.9%, below the wrong donor. That interface is uninterpretable. Evidence for differential stage vulnerability is limited to one positive-control case.

## Independent arithmetic replication

Eight new modulo 53 parents learned from token IDs. Six qualified before and after settling (801, 804–808). Seed 802 qualified only later, while 803 qualified at neither start. Both remain in the unconditional tables. The balanced randomized additional durations were 800 steps for 801, 803, 805 and 807 and 1,600 for the rest. Each parent produced all four combinations of earlier and later weights and optimizer states under identical shortcut examples.

**H1 received partial support.** After 800 updates, later weights retained 4.4 points more of initial arithmetic on average (95% paired seed bootstrap 0.6 to 8.4). Earlier optimizer history added 2.3 points (0.5 to 4.8). The corresponding all-start effects were 6.3 and 1.7 points. Both effects were positive in four qualified seeds and zero in two. The later-weight effect was 0.0, 2.7, 0.6, 10.6, 0.0 and 12.4 points in seed order. A consistent large preservation effect did not replicate. These are raw proportional retention contrasts, distinct from the earlier study's post-correction scores.

Of 24 qualified forks, 16 never lost half their starting accuracy by 1,200 updates. Only 801 and 806 crossed. Later weights delayed the capped crossing by 6.7 updates on average, with no mean history effect at 20-step resolution. Ceiling and floor effects matter. Treat duration comparisons as low precision, with only three qualified parents per assigned duration.

### Optimizer controls

On late weights, averaging across the same six seeds, test accuracy was 68.01% with late state and 68.82% with early state. Moving the early moments to the late step counter still gave 68.82%. With the early moments and late clock, scaling every realized AdamW displacement to the late-state norm gave 68.64%. Conversely giving late moments the clock-control norms gave 68.20%. The first updates for early and late moments had mean cosine .49. Later gradients adapt to prior changes. Replay matches norm at each step, not the complete direction sequence. Most of the small endpoint difference came from seed 806.

The median ratio of first displacement to gradient norm was .00463 for early moments versus .00328 for late. At the matched late-state norms it was .00328. After 800 updates with late state, the selected arithmetic head's QKV and output weights moved 1.43% relative to their starting norm versus 3.08% for the key head. With early state these figures were 1.44% and 3.03%. Parent heads were identified with development lesions, not parameter size. These can be the same head (807). The retrieval edge is a proxy for shortcut use. The findings permit direction-specific effects but provide little evidence of a broad protective optimizer mechanism.

## Matched damage and recovery

**The primary 50% comparison was inconclusive.** Only one of eight crossing forks fell within five points on the locked grid, yielding no within-parent paired comparison. Refining the crossing interval gave six matches across two seeds and just one seed with a complete weight contrast. The new pressure schedule was motivated by this sparsity. It is exploratory and uses the same six qualified seeds with a different stream, .0006 learning rate and .35 decay. Seed 807 never reached 50% damage in any of its four branches. No censored branch was assigned zero recovery.

![Matched impairment recovery](../results/matched/curves.png)

Refined higher-pressure results, test accuracy in percent. Crossed counts are out of 24. Times are mean selected updates for matched cases, averaged within seed first. Five seeds contribute to each level. Lookup harm counts forks where the frozen intervention lost at least one previously correct answer on either badge.

| Dev loss | Crossed | Matched | Updates | Unedited | Frozen | 64 updates | Scratch | Lookup harm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|10%|20|17|257|88.5|92.6|80.1|0.3|0|
|30%|20|19|310|70.4|81.7|75.7|0.3|0|
|50%|20|19|359|50.4|67.1|71.9|0.3|1|
|70%|20|19|414|29.9|49.4|67.5|0.3|3|
|90%|14|14|469|9.7|27.7|59.6|0.3|1|

At half impairment, later weights took 75.7 extra updates and early history 47.5 extra updates to reach the selected level. Their **incremental frozen recovery** was 2.8 and 1.9 points smaller, respectively. The corresponding 64-update gains differed by +1.6 and +2.5 points with intervals spanning zero. Matching conditions on an outcome of training. These differences cannot identify a causal effect of waiting longer. The frozen effects were also negative without refinement in this supplemental run.

At this level a single edge reached 55.7%, ranks 1/2/4/8 reached 53.5/56.1/60.0/64.2%, and full affine reached 67.3%. The combined development selection reached 67.1%. From 10% to 90% damage, the effect of ablating the parent's arithmetic head fell from 9.55 to 3.42 margin units. Key-averaged operand CKA remained high (.995 to .969). At 90% loss, transferring an aligned descendant answer state into the parent reached 89.2% versus 49.6% in reverse. Other parent positions still carry the operands. These arithmetic swaps are weaker evidence for intermediate computation than the permutation tests.

## Conclusions and scope

- **Replicated in this setting.** H3 passed both two-stage gates. At first takeover the parent could use a donor signal even when the descendant generally could not. A late negative transfer test is sensitive to parameter scaling.
- **Preliminary.** H2 is supported by the post-takeover decay forks and higher-pressure arithmetic results. Protection, external access, and efficient relearning can separate. The paired intervention shows an effect of changing decay under this schedule. It does not prove that a particular intermediate causes faster relearning.
- **Contradicted.** H4's proposed block selection lost to gradient norm and random selection. The stronger claim that a functioning donor state identifies where to fine-tune failed.
- **Unresolved.** The primary arithmetic comparison lacked matched pairs. The second intermediate in the three-stage extension had a valid baseline in only one model. Bootstrap intervals describe a handful of independent synthetic seeds. Repeated forks and donor trials add no independent parents. No forecast model or novelty claim is made.

[Locked protocol](matched_protocol.md) · [Audit, methods and reproduction](matched_log.md) · [Literature](literature.md) · [Primary preservation](../results/matched/preservation.csv) · [Primary matched data](../results/matched/matched.csv) · [Higher pressure](../results/matched/pressure/matched.csv) · [Survival matrix](../results/matched/survival.csv) · [Repair comparisons](../results/matched/repairs.csv) · [Relearning](../results/matched/relearning.csv)
