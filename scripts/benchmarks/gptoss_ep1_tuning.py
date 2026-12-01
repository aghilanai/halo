"""Screen EP1/FSDP2 settings or compare paired launches on physical GPUs 2,3.
Rows, labels and observed token-loss denominators are checked across microbatch shapes.
Changing microbatch composition changes GPT-OSS aux loss: those results remain screening only.
"""

import argparse
import copy
import importlib.metadata
import json
import math
import os
import statistics
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from ruamel.yaml import YAML

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.benchmarks import gptoss_exploratory as common  # noqa: E402

RECORDER = "scripts/benchmarks/gptoss_row_recording.py"
AUX_LIMITATION = "Switch aux loss is nonlinear in microbatch composition; equal global rows do not preserve that term."


def settings(args, *, baseline=False, microbatch=None):
    prefix = "baseline_" if baseline else ""
    return {
        "microbatch": microbatch if microbatch is not None else getattr(args, prefix + "microbatch"),
        "checkpoint": getattr(args, prefix + "checkpoint"),
        "every_n_layers": getattr(args, prefix + "every_n_layers"),
        "fsdp_defer_grad_sync": getattr(args, prefix + "defer_grad_sync"),
        "fsdp_reshard_after_backward": getattr(args, prefix + "reshard_after_backward"),
    }


def make_config(template, data, spec, global_batch, steps, attention):
    micro = spec["microbatch"]
    if micro < 1 or global_batch % (2 * micro):
        raise ValueError("Global batch must be divisible by 2 * microbatch")
    config = copy.deepcopy(template)
    config.update(
        dataset=str(data),
        expert_parallel_size=1,
        expert_tensor_parallel_size=1,
        fsdp_shard_ep1_experts=True,
        fsdp_reshard_after_forward=False,
        fsdp_reshard_after_backward=spec["fsdp_reshard_after_backward"],
        fsdp_defer_grad_sync=spec["fsdp_defer_grad_sync"],
        per_device_train_batch_size=micro,
        gradient_accumulation_steps=global_batch // (2 * micro),
        gradient_checkpointing=spec["checkpoint"] != "off",
        gradient_checkpointing_plan="off",
        attn_implementation=attention,
        max_steps=steps,
        reset_sinks=False,
        train_sinks=False,
        bf16=True,
        lowp_precision="bf16",
        average_tokens_across_devices=True,
        packing=False,
        padding_free=False,
        enable_torch_profiler=False,
    )
    config.pop("gradient_checkpointing_kwargs", None)
    if spec["checkpoint"] != "off":
        every_n = spec["every_n_layers"] if spec["checkpoint"] == "every_n" else 1
        if every_n < 1:
            raise ValueError("every_n_layers must be positive")
        config["gradient_checkpointing_kwargs"] = {"use_reentrant": True, "every_n_layers": every_n}
    return config


def check_evidence(result, ranks, config):
    """Return global per-step row multisets only after proving full windows and CE normalization."""
    steps, micro = config["max_steps"], config["per_device_train_batch_size"]
    accumulation = config["gradient_accumulation_steps"]
    if result["world_size"] != 2 or result["data_parallel_size"] != 2:
        raise ValueError("Expected two independent EP1 data lanes")
    if sorted(rank["rank"] for rank in ranks) != [0, 1] or sorted(rank["data_parallel_rank"] for rank in ranks) != [
        0,
        1,
    ]:
        raise ValueError("Missing or duplicate rank evidence")
    for rank in ranks:
        norm = rank["normalization"]
        if rank["data_parallel_size"] != 2 or len(rank["steps"]) != steps:
            raise ValueError("Incomplete rank evidence")
        if not norm["average_tokens_across_devices"] or not norm["model_accepts_loss_kwargs"]:
            raise ValueError("Global token-loss normalization was not enabled")
        if norm["custom_compute_loss_func"] or not norm["loss_shifts_labels"]:
            raise ValueError("Unexpected loss function or label-shifting convention")
        if norm["gradient_accumulation_steps"] != accumulation or norm["per_device_train_batch_size"] != micro:
            raise ValueError("Observed batching differs from the resolved config")
    canonical, target_counts, padded_counts = [], [], []
    for step in range(steps):
        batches = [batch for rank in ranks for batch in rank["steps"][step]]
        if any(len(rank["steps"][step]) != accumulation for rank in ranks):
            raise ValueError(f"Step {step + 1} has an incomplete accumulation window")
        if any(len(batch["rows"]) != micro for batch in batches):
            raise ValueError(f"Step {step + 1} has an incomplete microbatch")
        rows = [row for batch in batches for row in batch["rows"]]
        targets = sum(row["targets"] for row in rows)
        if targets <= 0 or any(batch["num_items_in_batch"] != targets for batch in batches):
            raise ValueError(f"Step {step + 1}: observed num_items_in_batch differs from global trained-token count")
        if sum(row["attended"] for row in rows) != result["tokens_per_step_list"][step]:
            raise ValueError("Row evidence disagrees with reference attended-token count")
        if len(rows) != result["samples_per_step_list"][step]:
            raise ValueError("Row evidence disagrees with reference sample count")
        canonical.append(sorted((row["tokens"], row["labels"], row["attended"], row["targets"]) for row in rows))
        target_counts.append(targets)
        padded_counts.append(sum(batch["padded_tokens"] for batch in batches))
    return {"global_rows": canonical, "target_tokens_per_step": target_counts, "padded_tokens_per_step": padded_counts}


def launch(config, directory, environment):
    """Use a separate wrapper because the existing launch helper fixes the reference recorder's path."""
    directory.mkdir()
    config = {**config, "output_dir": str(directory / "training")}
    if config["enable_torch_profiler"]:
        config["profiler_output_dir"] = str(directory / "profile")
    with (directory / "resolved.yaml").open("w") as output:
        YAML().dump(config, output)
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=2",
        RECORDER,
        "scripts/training/sft.py",
        str(directory / "resolved.yaml"),
    ]
    (directory / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    print(f"Launching {directory}; log: {directory / 'run.log'}", flush=True)
    with (directory / "run.log").open("w") as log:
        subprocess.run(
            command,
            cwd=common.REPO,
            env={**environment, "REF_OUT": str(directory / "recording.json")},
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    result = json.loads((directory / "recording.json").read_text())
    if result["num_steps"] != config["max_steps"]:
        raise ValueError("Training did not complete all requested steps")
    for key in ("losses", "grad_norms"):
        if len(result[key]) != config["max_steps"] or any(
            value is None or not math.isfinite(value) for value in result[key]
        ):
            raise ValueError(f"Missing or non-finite per-step {key}")
    ranks = [json.loads((directory / f"row-evidence-rank-{rank}.json").read_text()) for rank in (0, 1)]
    evidence = check_evidence(result, ranks, config)
    (directory / "validated-evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return {"result": result, "evidence": evidence, "ranks": ranks, "path": str(directory / "recording.json")}


def compare(a, b, a_spec, b_spec):
    for key in ("global_rows", "target_tokens_per_step"):
        if a["evidence"][key] != b["evidence"][key]:
            raise ValueError(f"Candidate differs in {key}")
    ar, br = a["result"], b["result"]
    for key in (
        "num_steps",
        "measured_from_step",
        "tokens_per_step_list",
        "samples_per_step_list",
        "steady_tokens",
        "steady_samples",
    ):
        if ar[key] != br[key]:
            raise ValueError(f"Candidate differs in {key}")
    same_micro = a_spec["microbatch"] == b_spec["microbatch"]
    if same_micro and ar["batch_digests"] != br["batch_digests"]:
        raise ValueError("Same-microbatch runs changed rank/microbatch composition")
    return {
        "rows_labels_and_ce_normalizers": "exact digest/count match",
        "aux_loss_microbatch_composition_preserved": same_micro,
        "objective_limitation": None if same_micro else AUX_LIMITATION,
        "candidate_over_baseline_throughput": br["tokens_per_second_per_gpu"] / ar["tokens_per_second_per_gpu"],
        "max_relative_loss_delta": max(
            abs(y - x) / max(abs(x), 1e-12) for x, y in zip(ar["losses"], br["losses"], strict=True)
        ),
        "max_relative_grad_norm_delta": max(
            abs(y - x) / max(abs(x), 1e-12) for x, y in zip(ar["grad_norms"], br["grad_norms"], strict=True)
        ),
        "relative_delta_definition": "abs(candidate-baseline)/max(abs(baseline),1e-12)",
        "acceptance_threshold": None,
    }


def summary(records):
    results, paths = [item["result"] for item in records], [item["path"] for item in records]
    if len(records) > 1:
        out = common.summarize_runs(results, paths)
    else:
        out = {
            "tokens_per_second_per_gpu": [results[0]["tokens_per_second_per_gpu"]],
            "peak_allocated_gib_worst_rank": [results[0]["peak_mem_allocated_gib"]],
            "raw_results": paths,
        }
    return {
        **out,
        "status": "exploratory",
        "losses": [result["losses"] for result in results],
        "grad_norms": [result["grad_norms"] for result in results],
        "padded_tokens_per_step": [item["evidence"]["padded_tokens_per_step"] for item in records],
        "trained_target_tokens_per_step": [item["evidence"]["target_tokens_per_step"] for item in records],
    }


def write_report(run, report):
    temporary = run / "summary.json.tmp"
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(run / "summary.json")


def execute(args, run, template, data, environment):
    def config_for(spec):
        return make_config(template, data, spec, args.global_batch, args.max_steps, args.attention)

    report = {
        "status": "screening" if args.mode == "sweep" else "exploratory",
        "capacity_only": args.capacity_only,
        "cases": [],
    }
    if args.mode == "sweep":
        for micro in args.microbatches:
            spec = settings(args, microbatch=micro)
            case = {
                "settings": spec,
                "status": "pending",
                "warmup_directory": str(run / f"micro-{micro}-warmup-discarded"),
                "screen_directory": str(run / f"micro-{micro}-screen"),
            }
            report["cases"].append(case)
            try:
                config = config_for(spec)
                warm = launch(config, run / f"micro-{micro}-warmup-discarded", environment)
                measured = launch(config, run / f"micro-{micro}-screen", environment)
                case.update(
                    status="screened",
                    warmup=warm["path"],
                    comparison_to_own_warmup=compare(warm, measured, spec, spec),
                    summary=summary([measured]),
                )
            except (ValueError, subprocess.CalledProcessError) as error:
                case.update(status="failed", error=str(error))
            write_report(run, report)
        return report
    candidate = settings(args)
    if args.mode == "profile":
        config = config_for(candidate)
        config.update(
            attn_implementation=args.diagnostic_attention,
            enable_torch_profiler=True,
            profiler_ranks="all",
            profiler_wait=5,
            profiler_warmup=1,
            profiler_active=3,
            profiler_record_memory_snapshot=True,
        )
        recorded = launch(config, run / "diagnostic", environment)
        report.update(
            status="diagnostic-only",
            settings=candidate,
            diagnostic_attention=args.diagnostic_attention,
            summary=summary([recorded]),
        )
        return report
    specs = {"baseline": settings(args, baseline=True), "candidate": candidate}
    report["comparison_scope"] = (
        "same-microbatch" if specs["baseline"]["microbatch"] == candidate["microbatch"] else "microbatch-screening"
    )
    configs = {role: config_for(spec) for role, spec in specs.items()}
    warmups = {role: launch(configs[role], run / f"warmup-discarded-{role}", environment) for role in specs}
    report.update(
        settings=specs,
        warmups={role: item["path"] for role, item in warmups.items()},
        warmup_comparison=compare(warmups["baseline"], warmups["candidate"], specs["baseline"], candidate),
        pairs=[],
    )
    records = {role: [] for role in specs}
    for index in range(args.repeats):
        order = ("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")
        current = {}
        for role in order:
            current[role] = launch(configs[role], run / f"round-{index + 1}-{role}", environment)
            compare(warmups[role], current[role], specs[role], specs[role])
            records[role].append(current[role])
        report["pairs"].append(
            {
                "order": list(order),
                "raw_results": {role: item["path"] for role, item in current.items()},
                **compare(current["baseline"], current["candidate"], specs["baseline"], candidate),
            }
        )
        report["summaries"] = {role: summary(items) for role, items in records.items()}
        write_report(run, report)
    report["median_paired_candidate_over_baseline_throughput"] = statistics.median(
        pair["candidate_over_baseline_throughput"] for pair in report["pairs"]
    )
    return report


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("sweep", "compare", "profile"))
    parser.add_argument("--root", type=Path, default=Path("/runs/ep1-tuning"))
    parser.add_argument("--image", required=True)
    parser.add_argument("--global-batch", type=int, choices=(8, 16), default=8)
    parser.add_argument("--microbatches", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--microbatch", type=int, default=1)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--capacity-only", action="store_true", help="Required for global batch 16; at most 12 steps")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--attention", choices=("flash_attention_4", "eager"), default="flash_attention_4")
    parser.add_argument(
        "--diagnostic-attention", choices=("eager",), help="Required explicit backend override for profile"
    )
    for prefix in ("", "baseline-"):
        if prefix:
            parser.add_argument("--baseline-microbatch", type=int, default=1)
        parser.add_argument(f"--{prefix}checkpoint", choices=("off", "full", "every_n"), default="off")
        parser.add_argument(f"--{prefix}every-n-layers", type=int, default=2)
        parser.add_argument(f"--{prefix}defer-grad-sync", action=argparse.BooleanOptionalAction, default=False)
        parser.add_argument(f"--{prefix}reshard-after-backward", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    args.max_steps = (
        args.max_steps if args.max_steps is not None else {"sweep": 10, "compare": 25, "profile": 11}[args.mode]
    )
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "2,3" or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("Run one driver with CUDA_VISIBLE_DEVICES=2,3; it starts its two workers")
    if not args.root.resolve().is_relative_to(Path("/runs")) or args.root.resolve().is_relative_to(common.REPO):
        parser.error("--root must be under /runs and outside the checkout")
    if not 6 <= args.max_steps <= 25 or args.repeats < 3:
        parser.error("Require 6..25 steps and at least three comparison repeats")
    if args.global_batch == 16 and (not args.capacity_only or args.max_steps > 12):
        parser.error("Global batch 16 is capacity screening only: use --capacity-only --max-steps <=12")
    if args.mode == "profile" and (not args.diagnostic_attention or args.max_steps < 10):
        parser.error("Profile requires --diagnostic-attention eager and at least 10 steps")
    if len(set(args.microbatches)) != len(args.microbatches):
        parser.error("Duplicate sweep microbatches")
    return args


def main():
    args = parse_args()
    data = common.prepare_data(args.root.resolve())
    run = args.root.resolve() / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ") + f"-{args.mode}")
    run.mkdir()
    template = YAML(typ="safe").load(common.CONFIG)
    environment = dict(os.environ)
    for name in ("REF_OUT", "REF_CANON", "REF_SIGNALS"):
        environment.pop(name, None)
    environment.update(PYTHONPATH=str(common.REPO), WANDB_MODE="disabled")
    provenance = {
        "status": "exploratory",
        "physical_devices": [2, 3],
        "image_caller_supplied": args.image,
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "commit": common.git_output("rev-parse", "HEAD"),
        "working_tree": common.git_output("status", "--short"),
        "dataset_sha256": common.sha256(data),
        "template_sha256": common.sha256(common.CONFIG),
        "script_sha256": common.sha256(Path(__file__)),
        "row_recorder_sha256": common.sha256(common.REPO / RECORDER),
        "reference_recorder_sha256": common.sha256(common.REPO / "scripts/benchmarks/reference/recording.py"),
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "trl", "datasets")},
        "runtime_environment": {
            key: environment[key]
            for key in (
                "CUDA_VISIBLE_DEVICES",
                "CUDA_DEVICE_ORDER",
                "CUDA_DEVICE_MAX_CONNECTIONS",
                "CUDA_MODULE_LOADING",
                "HALO_FP32_MATMUL_PRECISION",
                "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
                "FLASH_ATTENTION_DETERMINISTIC",
                "NVLINK_DOMAIN_SIZE",
                "NCCL_P2P_LEVEL",
                "NCCL_IB_DISABLE",
                "NCCL_NET_GDR_LEVEL",
            )
            if key in environment
        },
        "objective_limitations": AUX_LIMITATION,
        "measurement": "Reference timing from step 6; row hashing reuses detached host batches after step sync.",
    }
    (run / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    report = execute(args, run, template, data, environment)
    write_report(run, report)
    print(f"Saved {run / 'summary.json'}; exploratory evidence only.", flush=True)


if __name__ == "__main__":
    main()
