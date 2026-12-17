# What makes a behaviorally dead model relearn fast?

**Deleting a small leftover signal slowed relearning sharply. Equal-size damage elsewhere did so much less.** Two of five locked predictions passed. All 12 fresh parents (907-918) passed the 90% gate, and none was dropped. Low-decay and high-decay endpoints both start at 0.0% on held-out conflict composition. After 256 updates they reach 89.8% and 15.3%.

| Edit to the low-decay endpoint (12 fresh seeds) | Start | 256 updates | 512 | Aligned transfer |
|---|---:|---:|---:|---:|
| None | 0.0 | 89.8 | 97.5 | 52.9 |
| Delete top 8 signal directions | 2.6 | 31.6 | 71.2 | 42.3 |
| Delete strongest other directions, equal weight change | 3.0 | 77.7 | 96.2 | 53.8 |
| Delete 8 random other directions | 0.1 | 88.6 | 97.3 | 53.0 |
| Noise, equal weight change | 0.0 | 89.3 | 97.2 | 52.9 |
| Import high-decay embeddings | 2.2 | 62.2 | 79.5 | 52.9 |
| Import high-decay block 0 | 3.7 | 17.0 | 22.2 | 15.0 |

## Locked predictions

| | Result | Verdict |
|---|---|---|
| S1 necessity | 53.6 points below controls (40.7 to 65.6), 12/12 seeds. Against the strongest control alone, 46.2 (30.9 to 61.0), 12/12. | Pass |
| S2 readable is not recoverable | Transfer fell 10.6 points on average (0.8 to 21.5), beyond the 5 allowed. | **Fail** |
| S3 dose | 31.6, 50.9, 73.4, 89.8% at 0, 25, 50, 100% of the signal. | Pass |
| S4 location, not distance | Mean gap 45.3 points and embedding swap farther from the parent in 12/12, but only 7/12 seeds reached 30 points. | **Fail** |
| S5 sufficiency | Importing low-decay block 0 added 10.6 points (3.3 to 18.8), under the 15 required. | **Fail** |

The four older parents (902, 904-906), reported separately, gave S1 72.3 points and 4/4.

## Reading the failures

- **S2 depends on the seed.** Transfer dropped by more than 30 points in 910, 917 and 918. In 907, 908, 912, 913 and 915 the parent used this interface and transfer moved under 5 points. Relearning still collapsed in four of those five, but not in 913 (92.8 to 86.1%). Seeing that subset is post hoc.
- **S4.** Where both swaps failed (909, 910, 911, 914, 918), the embeddings also matter or no longer fit the rest of the network. Distance alone still does not order the outcomes.
- **S5.** The signal is needed for fast relearning but is not enough. Block 1 swaps also hurt the low-decay model (22.4%).
- **Slower, not impossible.** Signal-deleted models reached 71.2% by 512 updates. The high-decay endpoint reached 18.1%.

## Limits

The p[i] label is uncertain in 909, 911 and 914. Their parents never passed the transfer test (0 to 3%), yet deletion still hurt. The directions there may carry something else. Deletion also affects every token position and changed starting behavior in some seeds, as did the strongest control (mean lookup 93.1 and 94.9%). These are tiny two-block models on one task, with one decay contrast. No language model was tested.

[Locked protocol](savings_protocol.md) · [Scores](../results/savings/report.txt) · [Curves](../results/savings/curves.csv) · Run: `experiments.savings`, `experiments.savings_parent`, `experiments.savings_report`
