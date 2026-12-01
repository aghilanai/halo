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

Enabled a local ARM64 single-node Docker build and added two-GPU timing, profiling and EP1 capacity harnesses. Matched runs check row, label and loss-normalizer evidence; capacity screens check complete optimizer-step batches. Halo training code and dependency pins are unchanged. Experiments use the pinned GPT-OSS 20B checkpoint with live frozen attention sinks.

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

The GB200 measurements use an exploratory image and workload, not an official scored row. Microbatch changes alter the router auxiliary-loss composition and remain separate capacity experiments. No contest performance result is claimed. Cross-node EFA is unvalidated. Raw measurements and profiles remain local.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @aghilanai, 2026-12-01. Confirmed competition acceptance, Terms/README, deadline, public final code/writeup, App access on both repositories under Only select repositories, recording of private pushes, and team limits. Experimental commits remain local until separately approved.
