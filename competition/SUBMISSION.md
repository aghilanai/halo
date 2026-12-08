# Submission

## Track and status

Track: opt-gpt-oss. Model: openai/gpt-oss-20b. Category: sft-step-time.
Team lead: @aghilanai. No partner tracks or official reference row claimed.
Private progress branch: `halo-perf/gpt-oss-attention-padding`.
Final public branch: pending. `final_review: false`; this package is exploratory evidence, not a completed judged submission.

## What changed and why

Fused gate/up expert-bias gathers and BF16 additions into GPT-OSS clamped GLU, preserving BF16 rounding. Added opt-in expert computation on attention-mask-valid rows while retaining native routing tensors and the auxiliary-loss objective. Only right padding is skipped; ignored prompt tokens remain. Added exact-word FA4 output repadding with the original zero fill and gather backward. Unsupported inputs retain the stock paths. The best local configuration also disables gradient checkpointing where memory permits.

## Exploratory result

On four ARM64 GB200 GPUs, the median paired throughput gain against the original setup is **31.036649529338757%**, ranging from **30.488701903116144% to 31.89590047905235%**. The code-only gain with full checkpointing on both sides is **11.822777203168911%**. These are the local measurements recorded in `extra`, not an official score.

| Configuration | Mean seconds/step | Node non-padding tokens/s |
|---|---:|---:|
| Original code, full checkpointing | 0.6408627255742128 | 71558.33671583475 |
| Current code, full checkpointing | 0.5731067107757554 | 80018.52457848335 |
| Current code, no checkpointing | 0.4886934693281849 | 93841.81920520718 |

BF16, EP1/FSDP2, batch 16 per rank/global 64, accumulation 1, maximum length 1024, seed 42, pinned ragged UltraChat, live frozen sinks. Each arm has three measured runs, timing steps 6–25, plus a discarded warmup. Inputs, labels and normalizers match. Peak allocated memory rises from about 92.014 to 142.811 GiB/GPU without checkpointing. All launch points, slower strategy screens, and unsuccessful precision experiments are retained in the [artifact index](artifacts/arm64-20261204/INDEX.json).

## Reproduction and limits

The [measurement report](artifacts/arm64-20261204/checkpoint-production/RESULT.txt), pinned configurations, launch plan, timing logs and audit reports preserve local provenance. Its absolute paths require the original node; this is not yet a clean-public-image reproduction command. `run.command`, `run.hardware` and official `result` fields remain empty. The eligible x86 rerun and required sequence-length/batch matrix remain pending.

Corrected small-model checks exercise the actual production auxiliary-gradient setup. An earlier diagnostic harness omitted that setup; production Halo did not. Full-model trajectories are not bitwise equal, and short runs do not establish long-run convergence or held-out quality for no checkpointing. Raw traces, tensors and datasets remain local.

## What it builds on and platforms used

Built on the declared Halo base and its existing PyTorch, Triton, FlashAttention and Liger stack. Final reused-work declarations await participant confirmation. Local ARM64 NVIDIA GB200 node; no partner-platform prize claimed. Public writeup pending.

## Acknowledgment

Rules and Terms read and accepted by @aghilanai on 2026-12-01; competition App access on both repositories confirmed. Private progress pushes and this results checkpoint were authorized in the conversation. The updated deadline is December 14 at 07:59 UTC.
