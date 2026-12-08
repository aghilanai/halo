# GPT-OSS expert padding

Set `gptoss_expert_unpadding: true` for causal GPT-OSS SFT to skip expert computation on right-padding rows. The [configuration reference](../reference/configuration-reference.md#sftscriptarguments) lists the flag. Prompt tokens with ignored labels still run through every expert selected by the router.

`HALO_GPTOSS_EXPERT_UNPADDING=1` enables the same path without adding a config key. The environment setting overrides the flag at trainer construction; `0` disables it. All eligibility checks below still apply.

The supported path uses BF16 grouped experts, FA4, FSDP sharding of EP1 experts, auxiliary-loss balancing and one microbatch per optimizer step. EP, expert TP, TP, CP and PP sizes must all be one. Packing, padding-free batches, adapters, low-precision expert compute, attention dropout, nonzero dropout modules, label smoothing and custom loss functions retain the original path. Evaluation and calls outside an armed SFT training step also retain it. Missing, nonbinary or left-padded attention masks, trained padding labels, shape mismatches and batches with no padding or no attended rows fall back.

The native router sees the full hidden-state shape and returns its original logits, expert choices and weights. Only expert compute gathers attended rows, then scatters its outputs to the full shape. Routing capture and forced routing retain the original compute path. The auxiliary loss keeps the original attention mask. Padding-inclusive router telemetry can differ at later layers because padded expert outputs are zero; valid-token routing must be checked separately when measuring a change.

The SFT scope binds transient row indices to each expert layer through forward and backward. Halo's checkpoint frame records the original selection, including fallback decisions, and replays it on the autograd worker thread. The scope clears on exceptions and rejects overlapping steps over the same model. No parameter, persistent buffer or checkpoint field is added. Unsupported checkpoint wrappers that recompute without Halo's scope raise instead of borrowing a mask.

Mask validation, device index transfer, gather and scatter are part of training time. Compare identical batches, loss normalization, valid routing, gradients and updates, including checkpoint recomputation and save/resume, before reporting throughput. Changing microbatch size changes GPT-OSS auxiliary-loss statistics and needs a separate comparison.

The owners are `halo/trainers/parallelism/expert_padding.py` and `halo/models/moe/expert_padding.py`; GPT-OSS compacts at its expert-compute boundary in `halo/distributed/expert_parallel/families/gpt_oss.py`.
