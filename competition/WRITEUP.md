# GPT-OSS training: fused expert bias and less padding work


Track: `opt-gpt-oss` · Category: `sft-step-time` · Partner: Modal

Team lead: @aghilanai

[Public source](https://github.com/aghilanai/halo/tree/halo-perf/gpt-oss-attention-padding) · [Public write-up](https://huggingface.co/spaces/Aghilan/halo-gpt-oss-optimization)

## Canonical B200 result

On the unchanged `gpt-oss-20b-sft-par-ep1` reference row, using eight NVIDIA B200 GPUs on one Modal node, the verified result is **1.0139× stock judged throughput (+1.39%)**. Both sides retain full reentrant gradient checkpointing. The headline uses the stock reference report across its required points; it is not the earlier local result obtained partly by removing checkpointing.

| Required point | Baseline median tokens/s/GPU | Candidate median tokens/s/GPU | Stock judged ratio | Status |
|---|---:|---:|---:|---|
| seq 1k, batch 1 | 4296.2 | 4048.5 | 0.9424× | Outside noise |
| seq 1k, largest batch that fits (32) | 25757.1 | 26622.8 | 1.0336× | Outside noise |
| seq 2k, batch 1 | 8185.5 | 8009.8 | 0.9785× | Outside noise |
| seq 2k, largest batch that fits (32) | 25951.0 | 26789.7 | 1.0323× | Outside noise |
| seq 4k, batch 1 | 12897.8 | 13013.1 | 1.0000× | Within noise; counted as 1.0 |
| seq 4k, largest batch that fits (16) | 25355.7 | 26124.5 | 1.0303× | Outside noise |
| seq 8k, batch 1 | 17290.3 | 17668.3 | 1.0219× | Outside noise |
| seq 8k, largest batch that fits (8) | 23976.1 | 24685.5 | 1.0296× | Outside noise |
| seq 16k, batch 1 | 19577.1 | 20180.3 | 1.0308× | Outside noise |
| seq 16k, largest batch that fits (5) | 21447.4 | 22020.9 | 1.0267× | Outside noise |
| seq 32k, batch 1 | 18116.7 | 18575.9 | 1.0253× | Outside noise |
| seq 32k, largest batch that fits (2) | 18112.5 | 18468.3 | 1.0196× | Outside noise |

Rates use the stock result block’s rounding. Ratios are the stock judged values, including its noise adjustment. The exact report retains all unrounded recordings and fit outcomes.

The complete [stock report](artifacts/modal-20261212/final-allocator/comparison/report.txt) includes every required length—1024, 2048, 4096, 8192, 16384 and 32768—at per-rank batch one and the largest per-rank batch selected on the baseline within the stock search limits, with all slowdowns, fit outcomes and repeats. Matrix completeness and numerical checks: **PASS: all 12 required row roles are represented; 12 distinct points fit both sides; three interleaved repeats per side. Checks on every fitting repeat: batch_digests, data, finite_loss, loss_band, loss_mean, order, step1_loss. Fit exclusions: none**. Peak allocated memory and startup cost: **highest per-point peak allocated memory, baseline/candidate: 160.4/160.4 GiB; per-point median time from launch through step 1 ranged 102.0–114.6s on baseline and 99.8–115.5s on candidate. Exact per-point figures remain in the stock result block**.

An earlier independent 1024×1 comparison on the first training allocation passed every stock correctness check but regressed: baseline 4280.889306007675 versus candidate 3939.957772279238 tokens/s/GPU, a 0.9203596474101808× ratio, outside its 0.0253127203662522 relative noise margin. Its [complete result](artifacts/modal-20261212/smoke-1024x1-result.json) and raw launches are retained. We replaced that allocation because the original timeout was too short for the complete matrix; the stock cache identity binds physical GPU IDs, so the new allocation measured the whole matrix afresh. No code or scoring change was made between these runs. The earlier slowdown is not omitted or substituted with a more favorable repeat.

The unchanged report applies its own noise rule: a point's gain counts as 1.0 when it falls inside the larger of 1% and four times the typical relative deviation of repeats. The final gain is the geometric mean of the judged point gains. We do not replace within-noise values, omit slowdowns or select favorable repeats. The manifest's result block is copied unchanged from the eligible stock report, which retains the detailed conditions and per-point memory figures.

An attempted full sweep with the default allocator was stopped after all three baseline runs at 2048×32 fit but all three candidate runs ran out of memory in the stock loss calculation. The failing request was 49.09 GiB for `logits.float()`, with roughly 49–50 GiB reserved but unused. Its [unchanged stock point audit](artifacts/modal-20261212/default-allocator-2048x32-audit.json) and the [complete partial-sweep archive](artifacts/modal-20261212/failed-default-allocator/README.md), including successful points and failed launches, are retained; that partial sweep has no qualifying result block.

The completed comparison uses `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` identically on both revisions. [PyTorch documents this setting](https://docs.pytorch.org/docs/2.11/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf) as a way to reduce unusable memory fragments. The new run verified allocator support, reran the formerly failing configuration, repeated every baseline capacity search and measured the entire matrix afresh. No source, training data, loss or scoring rule changed. The failure statistics motivated the allocator test; they do not alone establish its cause.

## Workload and source identity

| Item | Canonical measurement |
|---|---|
| Reference row | `gpt-oss-20b-sft-par-ep1` |
| Baseline | `37fee13fca39a47b7ee4d3b357ec468f66b514ff` |
| Measured candidate | `d1099a05fbbdb2fff704645a3eeed76978b12589` |
| Source bundle SHA256 | `6df6fc42fc55f8816a74e38346a88de587bf78f741b6a679ecaecef4c8daca0f` |
| Final public branch | `aghilanai/halo:halo-perf/gpt-oss-attention-padding` |
| Model | `unsloth/gpt-oss-20b-BF16@cc89b3e7fd423253264883a80a4fa5abc619649f` |
| Data | `HuggingFaceH4/ultrachat_200k`, `train_sft`, revision `8049631c405ae6576f93f445c6b8166f76f5505a` |
| Hardware/layout | 8 × B200, x86, EP1 with FSDP-sharded experts, BF16 |
| Training | Full reentrant checkpointing, accumulation one, seed 42, stock `adamw_torch_fused`, learning rate 1e-5, stock loss and labels |
| Public image | `public.ecr.aws/whitecircle/halo@sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c` |

The BF16 mirror is the model pinned by this official GPT-OSS row, not a substituted architecture or a separate model track. The final public revision's production-code relationship to the measured candidate is recorded in the [source-path audit](artifacts/modal-20261212/source-equivalence.json) and [final committed-source audit](https://huggingface.co/spaces/Aghilan/halo-gpt-oss-optimization/resolve/main/final-validation.json). The reference kit, row configuration and judging code remain unchanged. Verified source/image/data identity: PASS: base/head and unchanged kit hashes verified; eight B200s, pinned public image, clean source bundle and identical stock data are bound by the [source](artifacts/modal-20261212/final-allocator/source.json), [hardware](artifacts/modal-20261212/final-allocator/hardware.json) and [independent raw audit](artifacts/modal-20261212/final-allocator/cpu-audit-independent-raw-audit.json).

Canonical rows are fixed-length, all-valid token sequences. The reference data builder labels whole conversations using Halo preprocessing, joins them in source order into **one causal sequence**, truncates the last conversation at the row limit and drops its overflow. It rejects rows with fewer than 32 trained labels. This is not block-diagonal, document-isolated packing. Both sides train exactly the same joined rows, with the stock attention behavior and reset attention sinks. We do not change conversation boundaries, masks, label normalization or objective to improve the result.

That distinction matters for attribution. All-valid canonical rows give expert compaction no right-padding rows to skip. The measured result combines the candidate’s active kernel paths with the enabled validation, dispatch and checkpoint-scope overhead; the B200 matrix does not isolate each component’s contribution. Even when no rows are removed, the expert-padding scope still checks the inputs and supported configuration. This is not an isolated bias-fusion ablation, and we do not attribute the preliminary regression to one component without a matched profile. The padding optimizations are separately tested production paths, supported by the exploratory ragged results below; their local gain is not assigned to this canonical benchmark. The current EP2 reference layout bypasses these three optimizations.

## Implementation

| Change | Mechanism and contract |
|---|---|
| Expert bias/GLU fusion | Gather gate/up expert biases and add them inside the clamped-GLU forward kernel. Round each sum to BF16 before evaluating GLU, as the original materialized additions do. Reuse Halo's GLU backward and expert-bias gradient reductions. |
| Expert-row compaction | In the supported unpacked BF16 EP1/ETP1 SFT path, use the attention mask to select attended expert inputs, compute those rows, and restore the padded layout. Prompt tokens with ignored labels are retained. Full router computation/layout and the masked auxiliary-loss formula remain intact; padding-only routing telemetry may differ. |
| Attention repadding | Scatter FA4 outputs using exact stored 32-bit words into the original zero-filled output. Preserve the original gather backward. Restrict dispatch to warmed, supported native GPT-OSS BF16 SM100 attention; unsupported layouts keep the stock path. |

These changes do not replace expert GEMM, FA4, the optimizer, clipping or cross-entropy. The bias kernel uses Halo's native grouped-MM stack; QuACK was a separate exploratory comparison, not a new production GEMM backend. Expert compaction and attention repadding have narrow guards for parallelism, adapters, layout and training mode. Their warmup and fallback behavior are tested. No low-precision recipe or Qwen CUDA-graph prototype is enabled in this entry.

## Reproduction

Inside the pinned public Halo image, use the same command from clean baseline and candidate checkouts:

```bash
env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
HALO_GPTOSS_EXPERT_UNPADDING=1 HALO_FA4_PADDING_SCATTER=1 HALO_FUSED_GLU=1 \
python scripts/benchmarks/reference/compare.py measure \
  gpt-oss-20b-sft-par-ep1 --point 2048x32
```

The command and row exist at the baseline. The baseline ignores the two new Halo feature switches; it uses the same expandable-segments allocator and existing fused-GLU setting. The config is `scripts/benchmarks/reference/configs/gpt-oss-20b-sft-par-ep1.yaml`. Model/data downloads are public; no private credentials, installs or external logging are required. This single point is the short reproduce command, not a replacement for the full matrix report. Its clean-checkout verification and elapsed time: **both clean revisions completed 25 steps at 2048×32; baseline 243.18996334075928s and candidate 202.70489692687988s; run.minutes=5 per invocation, from the slower wall time. This is reproduction validation, not a speed comparison**. Both source checkouts were clean, but public model/data caches were pre-staged and prior JIT, module and page-cache state was not controlled. These wall times are not cold-start or download benchmarks and are not a paired throughput comparison. The manifest reports reproduction minutes as the ceiling of the slower base/head wall time divided by 60.

Measured-window throughput counts steps 6–25 of each 25-step launch. Startup and peak memory are reported separately. The driver interleaves at least three repeats per side; the actual launch count and all fit probes are preserved in the [raw archive index](artifacts/modal-20261212/final-allocator/archive-index.json). The official result must be regenerated from those recordings rather than reconstructed from this prose.

## Correctness and limits

The reference audit checks canonical data/order, per-rank batch digests and stock first-step, per-step and mean-loss bands on every repeat. Its outcome is reported above. Passing those checks does not establish bitwise-identical full-model trajectories, long-run convergence or held-out quality.

Existing kernel tests cover BF16 rounding, outputs and gradients, bias reductions, exact stored-bit copies, padding zeros and fallback guards. Corrected tiny-model audits use the actual production auxiliary-gradient setup: 342 fixed-batch checks, 255 trajectory checks and 156 combined-path checks. These totals include source, structure, coverage and numerical checks. An older diagnostic harness omitted auxiliary-gradient setup; production SFT already installed it. The corrected tests supersede that harness for auxiliary-gradient claims.

The previous feature CPU tests and three GPU suites passed. The broader CPU suite was not entirely green; the remaining failures were also reproduced on the original baseline. A submission-owned path-convention failure was corrected and its focused test passed. The current bias kernel imports Halo’s module-private GLU helpers, which remains an API-cleanup item for integration. These statements are separate from the target-image stock benchmark validation recorded in [the independent raw audit](artifacts/modal-20261212/final-allocator/cpu-audit-independent-raw-audit.json).

## Exploratory appendix: local ARM64 ragged training

These historical results are **not the canonical B200 score**. They used four ARM64 GB200 GPUs, the original `openai/gpt-oss-20b@6cee5e81ee83917806bbde320786a8fb61efebee`, live frozen sinks, batch 16 per rank/global 64, accumulation one and maximum length 1024. Native ragged collation preserved one conversation per row with `packing:false` and `padding_free:false`. The first 4096 raw UltraChat rows produced JSONL SHA256 `63b99773239ca9a5fb177027fb8faea9c65c02ac439cb8991b29819c76a02a13`.

| Historical arm | Mean seconds/step | Node non-padding tokens/s | Peak allocated GiB/GPU, approximately |
|---|---:|---:|---:|
| Original, full checkpointing | 0.6408627255742128 | 71558.33671583475 | 92.014 |
| Candidate, full checkpointing | 0.5731067107757554 | 80018.52457848335 | 92.014 |
| Candidate, no checkpointing | 0.4886934693281849 | 93841.81920520718 | 142.811 |

The median paired same-checkpointing code gain was **11.822777203168911%**. Removing checkpointing from the candidate added **17.060223352934578%**; the combined gain was **31.036649529338757%**, with paired total gains from 30.488701903116144% to 31.89590047905235%. These percentages are not added. Ratios were computed within interleaved triplets, so the median ratio need not equal a ratio of table means. Each arm had a discarded 25-step warmup and three measured 25-step runs, using steps 6–25. Rows, labels and normalizers matched. The [historical result and launch evidence](artifacts/arm64-20261204/checkpoint-production/RESULT.json) bind measured candidate `9631d7fc524046c4230e051975260ffb39f7310e`; d1099a05 subsequently added the baseline-compatible environment opt-in.

The full-model trajectories were not bitwise identical: maximum relative loss difference 0.16952343134172272%, maximum relative gradient-norm difference 6.30797924554254%. Removing checkpointing required about 50.8 GiB/GPU more allocated memory. The local result does not show that no-checkpointing fits the canonical matrix or that it improves long-run quality.

### Profiling and roofline interpretation

On that local workload, [matched diagnostic profiles](artifacts/arm64-20261204/no-gc-profile-9631/analysis/MATCHED-NOGC-REPORT.txt) showed mean expert-GEMM kernel duration 161.107→127.883 ms/step and FA4 duration 24.800→19.773 ms/step after removing checkpointing. Communication-only intervals stayed near 66 ms. These are kernel-duration sums and interval classifications, not additive wall-time shares.

One expert forward replay per layer was removed, reducing useful expert GEMM work by 25%. Median useful expert arithmetic rate was 1322.287 TF/s/GPU with checkpointing and 1235.175 TF/s/GPU without it. The faster training configuration did less work; it did not need a higher GEMM arithmetic rate. Observed GEMM/copy calibration is a reference, not a hard hardware ceiling. Logical tensor bytes are not measured DRAM traffic, and older standalone DRAM/L2 counters are not transferred to the B200 workload or its changed activation lifetime. No individual-kernel speedup is added to the end-to-end result.

## Platforms used

**Modal partner entry.** Modal provided public-image preparation/model-data staging and the eight-B200 canonical comparison described above. The completed measurement app was `ap-umjEn5LVBXo7F7NYNikmkU`; the earlier default-allocator attempt was `ap-FU8o4jQHo3ifttEAGMY8P3`, and the first reproduction/smoke app was `ap-luJ0CjBixw9TezOD5ADrco`; its result and usage records are [Modal usage and resource evidence](artifacts/modal-20261212/final-cleanup/final-usage.json).

Recorded Modal usage: $527.29 as of 2026-12-13T06:37:21.909109+00:00, including reported compute, storage and egress for the dedicated contest environment. This is a timestamped meter, not a settled invoice; it was revised downward from $531.53. Conservative accounting including $10 tail/revision and $2 additional storage allowances totals $543.53, below the $600 cap. All owned apps are stopped with zero tasks. The dedicated Volume was deleted at 2026-12-13T06:37:18.943640+00:00, after independent evidence verification; no owned compute or storage remains.

The authorized total budget was $600. GPU/CPU reservations were spending bounds, not invoices, and are not reported as actual charges. Local ARM64 research ran on the participant's separate four-GB200 node. No other partner entry is claimed.

### Attribution

The implementation extends [Halo](https://github.com/whitecircle/halo/tree/37fee13fca39a47b7ee4d3b357ec468f66b514ff) and its grouped GEMMs, GLU derivatives, routing, FSDP, loss and training loop. It uses the existing [PyTorch](https://github.com/pytorch/pytorch), [Triton](https://github.com/triton-lang/triton), [Transformers](https://github.com/huggingface/transformers), [FlashAttention](https://github.com/Dao-AILab/flash-attention) and [Liger-Kernel](https://github.com/linkedin/Liger-Kernel) stack. The canonical BF16 checkpoint is the [Unsloth mirror of OpenAI GPT-OSS](https://huggingface.co/unsloth/gpt-oss-20b-BF16/tree/cc89b3e7fd423253264883a80a4fa5abc619649f), credited alongside [OpenAI](https://huggingface.co/openai/gpt-oss-20b) and [UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k). Existing licenses and Halo's supplemental terms remain in force.

Separate research used QuACK 0.6.4, TorchAO, NVIDIA cuDNN Frontend/CuTeMoK, CUTLASS DSL and Qwen models; copied exploratory TorchAO sources retain their BSD 3-Clause license. These are not extra eligible entries. Qwen CUDA graphs had a positive local prototype result but are not integrated here. MXFP8 supplied no verified production gain; deferred clipping retained unresolved norm excursions. They contribute no claimed GPT-OSS score.

Codex with GPT-6 assisted implementation, experiments and review. The participant confirmed no additional teammate or reused work beyond the credited sources. Optional [sanitized public-interaction excerpts](trajectories/halo-public-interactions.tar.gz) cover this Halo thread and its three subagents only. They exclude private reasoning, summaries, system/developer messages, personal-source retrieval turns and credential inspections; they are incomplete public excerpts, not private agent reasoning logs.

Rules/Terms acceptance and competition-App access were confirmed on 2026-12-01. The participant authorized final submission and public publication on 2026-12-12. The public source, Space, completed stock result and final-review setting are verified in the [public submission receipt](https://huggingface.co/spaces/Aghilan/halo-gpt-oss-optimization/resolve/main/submission-receipt.json).
