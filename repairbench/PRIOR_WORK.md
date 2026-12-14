# What would count as useful evidence?

This pilot tests whether an internal intervention helps pick a repair beyond removing an unreliable hint, reducing the adapter strength or training on a few counterexamples. It cannot establish priority or generalize across model families.

| Closest comparison | Implication for this experiment |
|---|---|
| [Jain et al., mechanistic analysis of procedural fine-tuning](https://proceedings.iclr.cc/paper_files/paper/2024/hash/29b5de0a8925cb4920d9c64542108335-Abstract-Conference.html) | Fine-tuning can learn an output wrapper and allow rapid revival. Test cue removal and retention separately. Quick recovery alone cannot distinguish bypassing a wrapper from relearning. |
| [Hase et al., Does Localization Inform Editing?](https://arxiv.org/abs/2301.04213) | In factual editing, causal tracing did not reliably identify where to edit. Include an equally sized random intervention and compare the selected repair on actual outputs. |
| [Asiaee, Specialist Mediators](https://arxiv.org/abs/2611.39963) | The overlap is substantial. Specialist-to-base patches and localized adaptation already address whether mediation predicts trainability. Our direction is reversing unwanted copying while retaining a useful interface. A patching plot alone adds little. |
| [Ilharco et al., Task Arithmetic](https://arxiv.org/abs/2212.04089) and [WiSE-FT](https://arxiv.org/abs/2109.01903) | Arithmetic on checkpoint deltas and interpolation already trade off retained and acquired performance. A single additive adapter scaled by s has the same real-valued update as interpolation at s. Check numerical agreement before counting alternatives. |
| [Abro and Tahir, Spectral Unforgetting](https://arxiv.org/abs/2605.20296) | DG-Hard filters singular values of weight differences while attempting to retain adaptation gains. This directly overlaps the eventual spectral library. A deliberately low-rank update may depart from the assumed noise model. Spectral methods are deferred here. |
| [EWC](https://arxiv.org/abs/1612.00796), [GEM](https://arxiv.org/abs/1706.08840) and [Activation Addition](https://arxiv.org/abs/2308.10248) | Prevention during adaptation, constrained updates, and inference-time intervention have different costs and access requirements. Count calibration, parent calls and training separately. |
| [Zhong et al., distilled SQL test suites](https://aclanthology.org/2020.emnlp-main.29/) | Execution on several databases is an established approximation to semantic correctness. These small generated witnesses are checked against independent Python semantics. They do not guarantee logical equivalence. |
| [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B) and [LoRA](https://arxiv.org/abs/2106.09685) | Start with local non-thinking generation and low-rank updates. Track whether a small model can perform the original task first. |

## Decision test

The earlier [synthetic study](../docs/matched_findings.md) separated behavioral failure from intermediate survival but its causal block choice lost to gradient norm in five seeds. The [forecast study](../docs/forecast_findings.md) did not show reliable gains from internal features. Here a mechanistic recommendation must improve the old task with comparable retention and cost relative to cheap behavioral choices. Use independent trajectories as units. A single pilot can reject a particular proposed repair or justify a replication, never certify a selector. No claim of novelty follows from this targeted review.
