# Submission

Track: `opt-gpt-oss`. Model: `openai/gpt-oss-20b`. Category: `sft-step-time`.
Team lead: @aghilanai. Private branch: `halo-perf/gpt-oss-attention-padding`.
The intended public branch has the same name and is not yet finalized; `final_review: false`. The [technical write-up](WRITEUP.md) is prepared privately. This package is not a completed judged submission.

## Changes

Fuse expert gate/up bias gathers and BF16 additions into clamped GLU, preserving BF16 rounding. Skip right-padding expert rows while retaining full router computation, prompt tokens and the masked auxiliary-loss formula. Padding-only routing telemetry can differ. Scatter FA4 outputs into the padded layout with exact stored bits, zero fill and the original gather backward. Unsupported configurations keep the stock paths. These changes target native BF16 EP1/FSDP2 training; the current EP2 reference layout bypasses them.

## Local result

The median paired code-only throughput gain is 11.822777203168911%, with full checkpointing on both sides. Disabling checkpointing increases the total gain to 31.036649529338757%, with a paired range of 30.488701903116144% to 31.89590047905235%. These are exploratory ARM64 measurements from manifest `extra`.

| Configuration | Mean seconds/step | Node non-padding tokens/s |
|---|---:|---:|
| Original, full checkpointing | 0.6408627255742128 | 71558.33671583475 |
| Candidate, full checkpointing | 0.5731067107757554 | 80018.52457848335 |
| Candidate, no checkpointing | 0.4886934693281849 | 93841.81920520718 |

Four GB200 GPUs; BF16 EP1/FSDP2; batch 16 per rank/global 64; accumulation one; maximum length 1024; seed 42; pinned ragged UltraChat; live frozen sinks. Three measured runs per arm cover steps 6–25, after a discarded warmup. Rows, labels and normalizers match. Peak allocated memory rises from about 92.014 to 142.811 GiB/GPU without checkpointing. The [artifact index](artifacts/arm64-20261204/INDEX.json) retains launch points and unsuccessful experiments.

## Reproduction and limits

The [report and launch records](artifacts/arm64-20261204/checkpoint-production/RESULT.json) preserve the local commands and source pins. The write-up gives the planned common base/candidate command. Clean base and d109 reproduction now pass on eight x86 B200s. A preliminary canonical 1024x1 comparison passed correctness but regressed to 0.9203596474101808× baseline throughput (manifest `extra.modal_preliminary_smoke`). The first full-matrix attempt then failed candidate capacity at 2048×32 and was stopped. A shared documented allocator setting is being validated before a fresh matrix; the official result fields remain empty. Fixed-length reference rows exercise bias fusion but offer no padding-removal opportunity.

Full-model trajectories differ; short runs do not establish long-run convergence. MXFP8, CuTeMoK and newer Qwen prototypes are research artifacts and contribute no claimed GPT-OSS gain.

## Reuse and platforms

Built on Halo and its existing PyTorch, Triton, Transformers, FlashAttention and Liger stack, with OpenAI weights and UltraChat data. The write-up and manifest credit exploratory dependencies separately. The participant confirmed no additional work to credit. Measurements used the local ARM64 GB200 node; Modal is used for submission preparation and planned x86 validation. Modal partner-track finalization is in progress. Sanitized public agent interaction excerpts are included.

## Acknowledgment

Rules and Terms read and accepted by @aghilanai on 2026-12-01; App access on both repositories confirmed. Final submission and public publication were authorized on 2026-12-12. The current cutoff is December 14 at 07:59 UTC.
