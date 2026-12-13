# Submission


**Track:** `opt-gpt-oss` · **Category:** `sft-step-time` · **Partner:** Modal

**Team lead:** [@aghilanai](https://github.com/aghilanai) · [Write-up](https://huggingface.co/spaces/Aghilan/halo-gpt-oss-optimization) · [Source](https://github.com/aghilanai/halo/tree/halo-perf/gpt-oss-attention-padding)

## Canonical result

**1.0139× stock judged throughput (+1.39%)**, on the unchanged `gpt-oss-20b-sft-par-ep1` reference row: eight B200 GPUs, BF16 EP1/FSDP2, full reentrant checkpointing on both sides, seed 42. Model: `unsloth/gpt-oss-20b-BF16@cc89b3e7fd423253264883a80a4fa5abc619649f`, the official row's BF16 mirror of OpenAI GPT-OSS.

| Stock aggregate | Tokens/s/GPU |
|---|---:|
| Baseline geometric mean | 16603.9 |
| Candidate, stock noise-adjusted aggregate | 16834.7 |

The candidate aggregate equals baseline × judged gain; it is not the raw geometric mean of candidate medians.

The [stock report](artifacts/modal-20261212/final-allocator/comparison/report.txt) contains the complete 1024–32768 matrix at per-rank batch one and baseline-max batch within the stock search limits, three repeats per side, checks, slowdowns, fit outcomes and memory/startup figures. The manifest preserves its result block and noise rule.

## Change and scope

Fuse expert gate/up bias into GLU while preserving BF16 rounding and backward. Guarded expert unpadding retains attended prompt tokens, full router computation and masked auxiliary loss; padding-only routing telemetry may differ. Exact-word FA4 repadding preserves zeros and gather backward. Unsupported configurations retain stock behavior.

Canonical rows join conversations into one causal sequence without right padding or document-isolated attention. This result includes bias fusion and enabled dispatch/validation overhead, not padding removal. Loss, optimizer, labels and checkpoint policy stay unchanged. Current EP2 bypasses these optimizations.

## Reproduce

Base: `37fee13f`; measured candidate: `d1099a05`. Use the pinned public Halo 1.3.0 Blackwell image recorded in the manifest and write-up.

```bash
env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
HALO_GPTOSS_EXPERT_UNPADDING=1 HALO_FA4_PADDING_SCATTER=1 HALO_FUSED_GLU=1 \
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-par-ep1 --point 2048x32
```

Run unchanged on clean base and candidate; no installs, private tokens or external logging. Reproduction: both clean revisions completed 25 steps at 2048×32; baseline 243.18996334075928s and candidate 202.70489692687988s; run.minutes=5 per invocation, from the slower wall time. This is reproduction validation, not a speed comparison. Public model/data were pre-staged; prior JIT/page-cache state was uncontrolled. This is not a cold-start benchmark.

## Limits, reuse and platforms

The earlier default-allocator 2048×32 candidate OOM and B200 regression remain documented. The final allocator flag applies to both sides. Numerical-band checks do not establish bitwise trajectories or convergence. Local ARM64 gains, Qwen graphs, MXFP8 and deferred clipping are separate research, not extra entries.

Built on Halo, PyTorch, Triton, Transformers, FA4 and Liger; credit OpenAI, Unsloth and UltraChat. Licenses and Halo supplemental terms remain intact. Modal preparation/comparison usage and Codex/GPT-6 assistance are disclosed in the write-up, with sanitized public-interaction excerpts.

## Acknowledgment

Rules/Terms and App access confirmed 2026-12-01; final publication authorized 2026-12-12. Final public branch: `aghilanai/halo:halo-perf/gpt-oss-attention-padding`. This is the final entry (`final_review: true`). Publication verification: the [public submission receipt](https://huggingface.co/spaces/Aghilan/halo-gpt-oss-optimization/resolve/main/submission-receipt.json).
