# Research log

The original goat-interp environment lacked torch. Reused the desktop 3x3_canbball CUDA runtime read-only. Initial test launch failed before training because a Windows process consumed the configuration command stream. Restored configuration and isolated stdin. Split checks then passed.

The first unconstrained embedding add model fit the batch but scored zero on development at step 2400. Mixed seed 11 showed a similar gap early. Before opening the sealed split, add a separate representation-assisted follow-up. Encode each operand as a point on the unit circle, mapping both through one learned projection. The model must learn composition. Use the same splits and criteria, 1200 steps at 0.001 with 0.05 decay to reduce instability and cost. This changes multiple factors and cannot identify the effect of encoding alone. Analyze both variants, including failures.
