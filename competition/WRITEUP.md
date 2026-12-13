# Reducing GPT-OSS training overhead

Team lead: @aghilanai.
Track: `opt-gpt-oss`, category `sft-step-time`.
Model: `openai/gpt-oss-20b`.

Our GPT-OSS changes improved local training throughput by 11.8% with the same gradient-checkpointing policy. Disabling checkpointing increased the combined gain to 31.0%, at higher memory use. These measurements used four ARM64 GB200 GPUs. They are exploratory results; an eligible x86 B200 rerun and the required sequence-length/batch matrix remain incomplete.

## Method

We reduced work around the existing BF16 expert GEMMs and FlashAttention-4 kernels. The changes preserve the model's routing objective and BF16 arithmetic boundaries.

| Change | Implementation | Work removed |
|---|---|---|
| Expert bias fusion | [GPT-OSS bias GLU](../halo/kernels/gptoss_bias_glu.py) | Separate gate/up bias gathers and additions become part of the clamped GLU forward kernel. |
| Expert unpadding | [Expert padding](../halo/models/moe/expert_padding.py) | Expert computation skips right-padding rows; full router computation/layout and the masked auxiliary-loss formula remain intact. |
| Attention repadding | [Attention padding](../halo/kernels/attention_padding.py) | A scatter kernel writes FA4 outputs back to the padded layout with exact stored bits, zero fill and the original gather backward. |

The bias kernel rounds the gate/up sums to BF16 before evaluating GLU, as the original materialized additions do. Its backward reuses Halo's GLU derivatives and expert-bias reductions. Expert unpadding uses the attention mask, so it retains prompt tokens whose labels are ignored. Skipped expert outputs are zero, so later-layer routing telemetry for padding-only positions can differ. Attention repadding is scoped to supported native GPT-OSS attention, including checkpoint recomputation; unsupported configurations keep the original path.

The measured strategy uses expert-parallel size one and FSDP2 sharding across four GPUs. Each rank executes all experts for its own data, while FSDP shards model state. It does not perform inter-rank expert dispatch through DeepEP. Bias fusion requires expert and expert-tensor parallel sizes of one. The padding paths require the supported unpacked, native BF16 FA4 training configuration. None of these changes accelerates the current EP2 reference layout.

The workload has `packing: false` and `padding_free: false`. Each row is a separate conversation, and native causal attention remains responsible for its mask. This result makes no claim about packed multi-document training. Fixed-length, all-valid reference rows have no padding to remove and primarily test bias fusion.

## Measurements

We compared original Halo `37fee13fca39a47b7ee4d3b357ec468f66b514ff` with measured candidate `9631d7fc524046c4230e051975260ffb39f7310e`. The later production commit `d1099a05fbbdb2fff704645a3eeed76978b12589` adds an environment-variable opt-in for baseline-compatible commands; the recorded performance numbers belong to the earlier measured commit.

All arms used BF16, batch 16 per rank, global batch 64, accumulation one, maximum length 1024 and seed 42. The public model revision was `6cee5e81ee83917806bbde320786a8fb61efebee`. We used the first 4096 raw `train_sft` rows of UltraChat at revision `8049631c405ae6576f93f445c6b8166f76f5505a`, with native conversational preprocessing and ragged collation. The resulting JSONL SHA256 is `63b99773239ca9a5fb177027fb8faea9c65c02ac439cb8991b29819c76a02a13`.

Each arm had one discarded 25-step warmup and three measured 25-step runs, interleaved in different orders. Timing covers steps 6–25. Per-rank rows, labels and loss normalizers matched. The optimizer, cross-entropy, auxiliary loss and metrics stayed unchanged. Attention sinks were live and frozen, unlike the canonical SFT row's reset sinks. No profiler ran during these timing measurements.

| Arm | Mean seconds/step | Node non-padding tokens/s | Approximate peak allocated GiB/GPU |
|---|---:|---:|---:|
| Original, full checkpointing | 0.6408627255742128 | 71558.33671583475 | 92.014 |
| Candidate, full checkpointing | 0.5731067107757554 | 80018.52457848335 | 92.014 |
| Candidate, no checkpointing | 0.4886934693281849 | 93841.81920520718 | 142.811 |

The median paired code-only throughput gain is 11.822777203168911%. The combined gain is 31.036649529338757%, with paired values from 30.488701903116144% to 31.89590047905235%. Removing checkpointing from the candidate adds 17.060223352934578%; these percentages must not be added. Ratios are computed within measured triplets, so the median paired ratio need not equal a ratio of the table's means. All launches, including warmups and unsuccessful strategy screens, are retained in the [artifact index](artifacts/arm64-20261204/INDEX.json).

## Profiling and roofline interpretation

The [matched diagnostic profiles](artifacts/arm64-20261204/no-gc-profile-9631/analysis/MATCHED-NOGC-REPORT.txt) explain why removing recomputation helps. On the same four-GB200 workload, mean expert-GEMM kernel duration fell from 161.107 to 127.883 ms per step. FA4 duration fell from 24.800 to 19.773 ms. Communication-only intervals stayed near 66 ms. Kernel-duration sums can overlap and must not be added as wall-time shares.

Removing checkpointing eliminates one expert forward replay per layer, reducing the useful expert GEMM work count by 25%. Median useful expert throughput was 1322.287 TF/s/GPU with checkpointing and 1235.175 without it. The faster training configuration therefore does not need a higher GEMM TF/s: it executes less work. Those rates are measured arithmetic rates, not proof that every operation reaches its hardware roofline. Earlier DRAM/L2 measurements cannot be transferred to the changed activation lifetime without new counters.

The fusion and padding changes target intermediate memory traffic and unnecessary rows. We report their combined end-to-end effect; the three-arm experiment does not establish an additive speedup for each individual kernel.

## Correctness and limits

Kernel tests cover outputs, gradients, padding zeros, fallback guards and bias reductions. Corrected small-model audits exercise Halo's actual auxiliary-gradient setup, with 342 fixed-batch checks, 255 trajectory checks and 156 combined-native-path checks. These counts include structural, source, coverage and numerical checks. An earlier diagnostic harness omitted that setup; production SFT already installed it.

The full model is not bitwise identical across trajectories. The recorded maximum relative loss difference is 0.16952343134172272%, and the gradient-norm difference is 6.30797924554254%. These short runs do not establish long-run convergence or held-out quality. Larger batches and contexts may require checkpointing and will not necessarily retain the combined gain.

## Reproduction

The [measurement report](artifacts/arm64-20261204/checkpoint-production/RESULT.json) and its [launch plan](artifacts/arm64-20261204/checkpoint-production/three-arm-02/plan.json) preserve the exact historical commands, configs, source hashes and per-rank recordings. Their absolute paths refer to the original node.

For the target-platform rerun, [prepare the pinned public data and shared config](reproduction/prepare_gptoss_ragged.py) outside both clean checkouts. Run this preparation from the candidate checkout inside the Halo image:

```bash
python competition/reproduction/prepare_gptoss_ragged.py --root /submission
```

The [shared config](reproduction/gptoss-ragged-fullgc.yaml) preserves full checkpointing and omits the new `gptoss_expert_unpadding` YAML key. The intended common trainer invocation, run from each checkout, is:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
HALO_GPTOSS_EXPERT_UNPADDING=1 HALO_FA4_PADDING_SCATTER=1 HALO_FUSED_GLU=1 \
torchrun --standalone --nproc_per_node=4 scripts/training/sft.py \
  /submission/gptoss-ragged-fullgc.yaml
```

The original commit ignores the new environment switch; the candidate consumes it. This invocation is a preparation recipe, not yet a verified clean-image reproduce command. The submitted command must be exercised on clean base and candidate checkouts in the public image, with no installs, private tokens or external logging. The custom ragged workload needs all required lengths from 1024 through 32768, at batch one and the largest baseline batch that fits, including slowdowns. A canonical EP1 reference run can separately measure the fusion effect. Official manifest results remain empty until those measurements pass.

## Other experiments

Research artifacts are retained separately and contribute no additional GPT-OSS speedup claim. MXFP8 training has no verified end-to-end gain with the required numerical behavior. Full CuTeMoK training was slower at the tested MoE shapes. Qwen layer CUDA graphs remain an external prototype; dense deferred clipping has unresolved full-model gradient-norm spikes. BF16 cuDNN attention and fused softcap have component results only. None of these experiments is enabled in the GPT-OSS production path described here.

## Third-party materials

The production work extends [Halo](https://github.com/whitecircle/halo/tree/37fee13fca39a47b7ee4d3b357ec468f66b514ff), including its grouped GEMMs, GLU backward, expert routing, FSDP, losses and training loop. It uses the existing [PyTorch](https://github.com/pytorch/pytorch), [Triton](https://github.com/triton-lang/triton), [Transformers](https://github.com/huggingface/transformers), [FlashAttention](https://github.com/Dao-AILab/flash-attention), [QuACK](https://github.com/Dao-AILab/quack) and [Liger-Kernel](https://github.com/linkedin/Liger-Kernel) stack. The local image contains PyTorch `2.11.0+cu130`, Triton `3.6.0+git5d72932fc5.nv26.3`, Transformers `5.24.1` and Liger `0.8.4`. Its immutable image ID is `sha256:6dc97cb23334a740dec46cc5512f06858feb730d49e9daabcfeba2010939b3a4`. Upstream licenses and Halo's supplemental terms remain in force; the new code does not replace them.

The measured BF16 experts use Halo's wrapper around PyTorch's native grouped MM. The separate QuACK GEMM comparison used installed version `0.6.4`. The image also pins CUTLASS DSL `4.6.2` and FlashAttention-4 `4.0.0b37`.

Weights and data come from [OpenAI GPT-OSS](https://huggingface.co/openai/gpt-oss-20b) and [UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) at the revisions above. Exploratory artifacts also use [NVIDIA cuDNN Frontend/CuTeMoK](https://github.com/NVIDIA/cudnn-frontend/tree/e11bc99321d0dda29e37e3b35385912c2e58f755), CUTLASS DSL, Qwen models, and PyTorch's [make_graphed_callables](https://docs.pytorch.org/docs/main/generated/torch.cuda.make_graphed_callables.html). Those external kernels are not part of the claimed GPT-OSS implementation. Codex with GPT-6 assisted implementation, experiments and review. The participant confirmed no additional teammate or third-party work to credit beyond the discussed sources.

## Platforms used

All reported training measurements ran on the local four-GPU ARM64 NVIDIA GB200 node. Modal is being used for submission preparation, public-image model/data staging and the planned eligible x86 B200 validation, under a total $600 authorization. Clean base and d109 reproduction have now passed on eight x86 B200s. An independent canonical 1024x1 comparison passed every stock correctness gate but regressed to 0.9203596474101808× baseline throughput. Its result and raw records are retained under `artifacts/modal-20261212`; the attempted complete matrix was stopped after all three 2048×32 baseline runs fit but all three candidate runs ran out of memory in the stock loss calculation. [Failure evidence](artifacts/modal-20261212/failed-default-allocator/README.md) is preserved. A shared expandable-segments allocator setting is being validated before a fresh matrix. No complete official result block is claimed here. Reservations are spending bounds, not actual charges; the attempt ledger is retained with the preparation artifacts. No partner-platform prize is claimed.

The write-up is prepared in the private branch. Public hosting, an eligible result, the final public branch push and `final_review: true` remain outstanding. The [current competition README](https://github.com/whitecircle/halo/blob/competition/README.md#dates) sets the cutoff at December 13, 11:59 PM Pacific, which is December 14, 02:59 AM Eastern.
