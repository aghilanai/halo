# GPT-OSS capacity screens

`scripts/benchmarks/gptoss_capacity.py` screens which microbatch and checkpointing settings fit
GPT-OSS-20B on two GPUs. Results are exploratory capacity measurements: changing the global batch
changes the workload, and changing microbatch composition changes the Switch router auxiliary loss
even when the global rows and cross-entropy denominator match. Use
[reference benchmarks](reference-benchmarks.md) for a scored comparison.

The harness uses EP1 with FSDP-sharded BF16 experts, FA4, live frozen pretrained attention sinks,
and standard cross-entropy from `examples/sft/gptoss/gptoss-20b-exploratory-2gpu.yaml`. It requires
`CUDA_VISIBLE_DEVICES=2,3`; screen mode starts two torchrun workers. Run the commands from the
checkout root inside a compatible image, with a writable `/runs` mount for artifacts. Record the
actual image digest with `--image`; that option records provenance and does not select a runtime.

## Prepare and screen

Preparation streams the first 2,048 real conversations from the public
`HuggingFaceH4/ultrachat_200k` `train_sft` split at revision
`8049631c405ae6576f93f445c6b8166f76f5505a`. The template pins `openai/gpt-oss-20b` and its tokenizer
to `6cee5e81ee83917806bbde320786a8fb61efebee`. Preparation loads the tokenizer and counts usable
rows through Halo's split, chat rendering and length filter without loading model weights or
initializing CUDA. No rows are repeated or synthesized.

```bash
CUDA_VISIBLE_DEVICES=2,3 python scripts/benchmarks/gptoss_capacity.py prepare \
  --root /runs/gptoss-capacity --rows 2048 --global-batch 64 --steps 10

CUDA_VISIBLE_DEVICES=2,3 python scripts/benchmarks/gptoss_capacity.py screen \
  --root /runs/gptoss-capacity --global-batch 64 --microbatches 8 16 32 \
  --steps 10 --checkpoint off --image '<runtime-image-digest>'

CUDA_VISIBLE_DEVICES=2,3 python scripts/benchmarks/gptoss_capacity.py screen \
  --root /runs/gptoss-capacity --global-batch 64 --microbatches 32 \
  --steps 10 --checkpoint full --image '<runtime-image-digest>'
```

At global batch 64, microbatches 8, 16 and 32 use accumulation 4, 2 and 1 respectively.
For selective checkpointing, use `--checkpoint every_n --every-n-layers 4`; the case name records
the frequency. Each screen requires enough filtered training rows for every complete global-batch
window without crossing an epoch. A stale dataset or template hash requires another `prepare`.

The output retains the source hash, observed ready-row count, resolved configs, launch commands,
raw logs and reference recordings. Each run checks the trainer's dataset size and per-step sample
counts against preparation. It continues to the next case after an OOM and stops on other launch
errors. The reference recorder excludes the first five steps and reports attended input-token
throughput and worst-rank peak memory. A screen has one launch per case; it has no discarded full
warmup launch or repeated paired baseline, so it establishes neither a speedup nor quality parity.

## Numerical limits

The default retains logits for cross-entropy and leaves deferred gradient synchronization disabled.
`--fused-linear-ce` is retained only for reproducing experimental capacity probes; it omits full
logits and entropy, while token accuracy depends on the fused output field. Local FLCE and
deferred-sync probes failed predeclared gradient/update checks. Neither is selected as a validated
optimization. Keep numerical validation at the same microbatch, rows, labels and objective separate
from capacity screening; a small loss or scalar gradient-norm difference does not establish
parameter-update equivalence. See [Liger kernels](liger-kernels.md) for the loss paths.
