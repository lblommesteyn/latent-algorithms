# What makes a behaviorally dead model relearn fast?

Locked December 16, 2026, after one exploratory pilot (seed 901, results/savings/pilot) and before any fresh parent was trained. The file hash is stored in every result.

Background: at 0% held-out composition, lowered-decay endpoints relearned to 94% in 256 updates, continued high-decay endpoints to 16% (matched_findings.md). Decay changes many things at once. Here the same low-decay endpoint is edited directly.

**Units.** Primary: fresh seeds 907-918, original training procedure and 90% development gate, all reported. Secondary: 902, 904, 905, 906 (endpoints seen before, these edits not). 901 is exploratory and never pooled. Seed means, paired percentile bootstrap.

**Edits to the low-decay endpoint.** Find directions of the first-block answer state that vary with p[i] at fixed query, development split only. Delete the top 8 (or all 20 possible) from the matrices with which block 0 writes to the residual stream. Controls: delete the strongest other write directions to an equal weight change, delete 8 or 20 random other directions (two draws), add Gaussian noise of equal size (two draws). Dose: keep 25%, 50% or 200% of the top 8. Swap embeddings, block 0, block 1 or readout with the high-decay endpoint in both directions. Rescale displacement from the parent to the other endpoint's distance. Match tensor norms.

**Relearning.** Exactly the earlier schedule (fresh AdamW, .0003, decay .05, same draws), extended to 512 updates. Primary score: held-out reversed-badge conflict composition at update 256.

**Predictions.**
- S1 necessity. signal8 is at least 20 points below the mean of its controls (other8, random8, noise8), interval above zero, positive in at least 80% of seeds.
- S2 readable is not recoverable. The aligned transfer score of signal8 stays within 5 points of the unedited endpoint although S1 holds.
- S3 dose. Mean score rises in order across 0, 25, 50 and 100% of the signal.
- S4 location, not distance. Importing the high-decay block 0 costs at least 30 points more than importing the high-decay embeddings, in at least 80% of seeds, although the embedding swap ends farther from the parent.
- S5 sufficiency. Importing the low-decay block 0 raises the high-decay endpoint by at least 15 points, interval above zero.

signal20 tests whether removing all linear p[i] mean information also ends transfer. Swaps and rescalings can change starting behavior, so starting accuracy and lookup are reported beside every score. A failed prediction is reported as failed. Nothing here tests language models.
