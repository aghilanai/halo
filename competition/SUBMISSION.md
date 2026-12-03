# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @aghilanai
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Fused GPT-OSS gate/up expert-bias gathers and BF16 additions into the clamped GLU forward on the EP1/ETP1 BF16 grouped path, preserving the original BF16 rounding. Added opt-in expert computation on attention-mask-valid rows for supported SFT inputs, retaining full native routing tensors and the auxiliary-loss objective. Ignored prompt tokens remain; only right padding is skipped. Added exact-word scatter for mask-unpadded FA4 attention outputs, preserving the original zero fill and gather backward. Added correctness tests and an ARM64 single-node build with timing, profiling and capacity harnesses. Matched runs check rows, labels and loss normalizers, using the pinned GPT-OSS 20B checkpoint with live frozen attention sinks.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

The GB200 measurements use an exploratory image and workload, not an official scored row. Expert unpadding is opt-in and limited to unpacked causal BF16 SFT with FA4, EP1/ETP1 and accumulation one; unsupported inputs retain the original path. Attention scatter is limited to warmed native BF16 SM100 training owners with supported head geometry and parallelism; evaluation and unsupported calls retain stock padding. Padding-inclusive telemetry can change, and changed GEMM dimensions can change floating-point reduction order. Microbatch changes remain separate capacity experiments. Default FA4 trajectories are not bitwise repeatable; deterministic diagnostics and held-out sanity checks are separate from timing. No contest performance result is claimed. Cross-node EFA is unvalidated. Raw measurements and profiles remain local.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @aghilanai, 2026-12-01. Confirmed competition acceptance, Terms/README, deadline, public final code/writeup, App access on both repositories under Only select repositories, recording of private pushes, and team limits. Experimental commits remain local until separately approved.
