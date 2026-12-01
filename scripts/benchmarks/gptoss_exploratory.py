"""Prepare pinned real conversations and record separate two-GPU timing or profiling runs.

Run inside the experimental image with CUDA_VISIBLE_DEVICES=2,3. Results are exploratory,
not official reference-row scores; the immutable reference recorder counts attended tokens.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import statistics
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from datasets import load_dataset
from ruamel.yaml import YAML

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "examples/sft/gptoss/gptoss-20b-exploratory-2gpu.yaml"
DATASET = "HuggingFaceH4/ultrachat_200k"
REVISION = "8049631c405ae6576f93f445c6b8166f76f5505a"
ROWS = 512
LAYOUTS = {"ep1": (1, 1, 1), "ep2": (2, 1, 1), "etp2": (1, 2, 2)}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_data(root: Path) -> Path:
    """Reuse a verified local sample or write the first 512 rows of the pinned source."""
    directory = root / "inputs"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "ultrachat-512.jsonl"
    manifest = directory / "source.json"
    expected = {"dataset": DATASET, "revision": REVISION, "split": "train_sft", "rows": ROWS}
    if path.exists() or manifest.exists():
        if not path.is_file() or not manifest.is_file():
            raise ValueError("Incomplete input sample: use a new --root or inspect its inputs directory.")
        saved = json.loads(manifest.read_text())
        if saved != {**expected, "sha256": sha256(path)}:
            raise ValueError("Input provenance or content differs from the pinned sample.")
        return path
    source = load_dataset(DATASET, revision=REVISION, split="train_sft", streaming=True)
    temporary = path.with_suffix(".jsonl.tmp")
    count = 0
    with temporary.open("w") as output:
        for row in source.take(ROWS):
            output.write(json.dumps({"messages": row["messages"]}, ensure_ascii=False) + "\n")
            count += 1
    if count != ROWS:
        raise ValueError(f"The pinned source supplied {count} rows, expected {ROWS}.")
    temporary.replace(path)
    manifest.write_text(json.dumps({**expected, "sha256": sha256(path)}, indent=2) + "\n")
    return path


def git_output(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()


def run_launch(config: dict, directory: Path, environment: dict) -> dict:
    """Launch exactly two ranks and return the existing reference recorder's measurements."""
    directory.mkdir()
    config = {**config, "output_dir": str(directory / "training")}
    if config.get("enable_torch_profiler"):
        config["profiler_output_dir"] = str(directory / "profile")
    config_path = directory / "resolved.yaml"
    with config_path.open("w") as output:
        YAML().dump(config, output)
    result_path = directory / "recording.json"
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=2",
        "scripts/benchmarks/reference/recording.py",
        "scripts/training/sft.py",
        str(config_path),
    ]
    (directory / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    print(f"Launching {directory.name}; log: {directory / 'run.log'}", flush=True)
    with (directory / "run.log").open("w") as log:
        subprocess.run(
            command,
            cwd=REPO,
            env={**environment, "REF_OUT": str(result_path)},
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    result = json.loads(result_path.read_text())
    if result["num_steps"] != config["max_steps"]:
        raise ValueError("The run did not complete every requested optimizer step.")
    if not result["losses"] or not all(math.isfinite(value) for value in result["losses"]):
        raise ValueError("Missing or non-finite training loss; this run is not a valid baseline.")
    if any(value is not None and not math.isfinite(value) for value in result["grad_norms"]):
        raise ValueError("Non-finite gradient norm; this run is not a valid baseline.")
    if result["world_size"] != 2 or result["data_parallel_size"] != 2 // config["expert_tensor_parallel_size"]:
        raise ValueError("Recorded ranks or data lanes differ from the requested layout.")
    return result


def layout_config(config: dict, layout: str) -> dict:
    ep, etp, accumulation = LAYOUTS[layout]
    return {
        **config,
        "expert_parallel_size": ep,
        "expert_tensor_parallel_size": etp,
        "gradient_accumulation_steps": accumulation,
    }


def global_step_batches(result: dict, layout: str) -> list[list[str]]:
    """One sorted digest multiset per optimizer step, counting ETP partners' shared data once."""
    _, etp, accumulation = LAYOUTS[layout]
    digests = result["batch_digests"]
    steps = result["num_steps"]
    if result["world_size"] != 2 or result["data_parallel_size"] != 2 // etp or set(digests) != {"0", "1"}:
        raise ValueError(f"Recorded ranks or data lanes do not match {layout}")
    if any(len(values) != steps * accumulation for values in digests.values()):
        raise ValueError(f"{layout}: expected {accumulation} micro-batches per rank per optimizer step")
    if etp == 2 and digests["0"] != digests["1"]:
        raise ValueError("ETP partners trained different micro-batches")
    lanes = [digests["0"]] if etp == 2 else [digests["0"], digests["1"]]
    for key in ("tokens_per_step_list", "samples_per_step_list", "losses"):
        if len(result[key]) != steps:
            raise ValueError(f"{layout}: {key} does not contain one entry per optimizer step")
    return [
        sorted(digest for lane in lanes for digest in lane[step * accumulation : (step + 1) * accumulation])
        for step in range(steps)
    ]


def compare_runs(baseline: dict, candidate: dict, baseline_layout: str, candidate_layout: str) -> dict:
    """Require identical global batches/counts; describe loss differences without a pass threshold."""
    if global_step_batches(baseline, baseline_layout) != global_step_batches(candidate, candidate_layout):
        raise ValueError("Layouts trained different global per-step batch digest multisets")
    for key in (
        "num_steps",
        "measured_from_step",
        "tokens_per_step_list",
        "samples_per_step_list",
        "steady_tokens",
        "steady_samples",
    ):
        if baseline[key] != candidate[key]:
            raise ValueError(f"Layouts differ in {key}; their throughput is not comparable")
    if not all(math.isfinite(loss) for result in (baseline, candidate) for loss in result["losses"]):
        raise ValueError("Non-finite loss in layout comparison")
    relative_deltas = [
        abs(c - b) / max(abs(b), 1e-12) for b, c in zip(baseline["losses"], candidate["losses"], strict=True)
    ]
    return {
        "global_per_step_batch_digest_multisets": "exact match",
        "per_step_tokens_and_samples": "exact match",
        "max_relative_loss_delta": max(relative_deltas),
        "relative_loss_delta_definition": "abs(candidate - baseline) / max(abs(baseline), 1e-12)",
        "loss_threshold": None,
        "baseline_first_loss": baseline["losses"][0],
        "candidate_first_loss": candidate["losses"][0],
        "baseline_mean_later_loss": statistics.mean(baseline["losses"][1:]),
        "candidate_mean_later_loss": statistics.mean(candidate["losses"][1:]),
        "later_loss_window": "optimizer steps 2 through the final step",
    }


def summarize_runs(results: list[dict], paths: list[str]) -> dict:
    if any(result["batch_digests"] != results[0]["batch_digests"] for result in results[1:]):
        raise ValueError("Repeats trained different batches; inspect raw results before interpreting throughput.")
    for key in ("tokens_per_step_list", "samples_per_step_list", "num_steps", "measured_from_step"):
        if any(result[key] != results[0][key] for result in results[1:]):
            raise ValueError(f"Repeats differ in {key}")
    rates = [result["tokens_per_second_per_gpu"] for result in results]
    return {
        "status": "exploratory",
        "tokens_per_second_per_gpu": rates,
        "median_tokens_per_second_per_gpu": statistics.median(rates),
        "sample_stddev_tokens_per_second_per_gpu": statistics.stdev(rates),
        "nonpadding_cluster_tokens_per_second": [result["cluster_tokens_per_second"] for result in results],
        "mean_steady_step_seconds": [
            result["steady_wall_s"] / (result["num_steps"] - result["measured_from_step"] + 1) for result in results
        ],
        "peak_allocated_gib_worst_rank": [result["peak_mem_allocated_gib"] for result in results],
        "first_losses": [result["losses"][0] for result in results],
        "mean_later_losses": [statistics.mean(result["losses"][1:]) for result in results],
        "later_loss_window": "optimizer steps 2 through the final step",
        "raw_results": paths,
    }


def paired_timing(
    config: dict, run: Path, environment: dict, baseline_layout: str, candidate_layout: str, repeats: int
):
    layouts = {"baseline": baseline_layout, "candidate": candidate_layout}
    configs = {role: layout_config(config, layout) for role, layout in layouts.items()}
    warmups, results, paths = {}, {role: [] for role in layouts}, {role: [] for role in layouts}
    warmup_paths = {}
    for role, layout in layouts.items():
        directory = run / f"warmup-discarded-{role}-{layout}"
        warmups[role] = run_launch(configs[role], directory, environment)
        warmup_paths[role] = str(directory.relative_to(run) / "recording.json")
    warmup_check = compare_runs(warmups["baseline"], warmups["candidate"], baseline_layout, candidate_layout)
    pairs = []
    for repeat in range(repeats):
        order = ("baseline", "candidate") if repeat % 2 == 0 else ("candidate", "baseline")
        current = {}
        for role in order:
            directory = run / f"round-{repeat + 1}-{role}-{layouts[role]}"
            current[role] = run_launch(configs[role], directory, environment)
            compare_runs(warmups[role], current[role], layouts[role], layouts[role])
            results[role].append(current[role])
            paths[role].append(str(directory.relative_to(run) / "recording.json"))
        comparison = compare_runs(current["baseline"], current["candidate"], baseline_layout, candidate_layout)
        pairs.append(
            {
                "round": repeat + 1,
                "order": list(order),
                "raw_results": {role: paths[role][-1] for role in layouts},
                "candidate_over_baseline_throughput": (
                    current["candidate"]["tokens_per_second_per_gpu"]
                    / current["baseline"]["tokens_per_second_per_gpu"]
                ),
                "candidate_over_baseline_steady_wall": (
                    current["candidate"]["steady_wall_s"] / current["baseline"]["steady_wall_s"]
                ),
                **comparison,
            }
        )
    summaries = {role: summarize_runs(results[role], paths[role]) for role in layouts}
    summary_paths = {role: f"summary-{role}-{layouts[role]}.json" for role in layouts}
    for role in layouts:
        (run / summary_paths[role]).write_text(json.dumps(summaries[role], indent=2) + "\n")
    return {
        "status": "exploratory",
        "layouts": layouts,
        "summaries": summary_paths,
        "warmup_discarded": warmup_paths,
        "warmup_comparison": warmup_check,
        "pairs": pairs,
        "median_paired_candidate_over_baseline_throughput": statistics.median(
            pair["candidate_over_baseline_throughput"] for pair in pairs
        ),
        "max_relative_loss_delta": max(pair["max_relative_loss_delta"] for pair in pairs),
        "loss_threshold": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "time", "profile"])
    parser.add_argument("--root", type=Path, default=Path("/runs/halo-exploratory"))
    parser.add_argument("--image", help="Exact experimental image tag or digest, recorded as supplied by the caller")
    parser.add_argument("--layout", choices=LAYOUTS, default="ep2")
    parser.add_argument(
        "--baseline-layout", choices=LAYOUTS, help="Time --layout against this layout in alternating pairs"
    )
    parser.add_argument("--attention", choices=["flash_attention_4", "eager"], default="flash_attention_4")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "2,3":
        parser.error("CUDA_VISIBLE_DEVICES must be exactly 2,3; other physical GPUs are not authorized.")
    root = args.root.resolve()
    if not root.is_relative_to(Path("/runs")) or root.is_relative_to(REPO):
        parser.error("--root must resolve under /runs and outside the checkout.")
    if args.mode != "prepare" and not args.image:
        parser.error("--image is required to record the runtime provenance.")
    if args.repeats < 3:
        parser.error("Timing requires at least three repeats.")
    if args.baseline_layout and (args.mode != "time" or args.baseline_layout == args.layout):
        parser.error("--baseline-layout requires time mode and a different --layout")
    if args.mode == "profile" and args.attention == "flash_attention_4":
        parser.error("EP+FA4 has a documented CUPTI hang; select --attention eager for a separate diagnostic run.")
    data = prepare_data(root)
    if args.mode == "prepare":
        print(data)
        return
    config = YAML(typ="safe").load(CONFIG)
    config = layout_config(config, args.layout)
    config.update(
        dataset=str(data),
        attn_implementation=args.attention,
    )
    if args.mode == "profile":
        config.update(
            enable_torch_profiler=True,
            profiler_ranks="all",
            profiler_wait=5,
            profiler_warmup=1,
            profiler_active=3,
            profiler_record_memory_snapshot=True,
            max_steps=11,
        )
    comparison_suffix = f"-vs-{args.baseline_layout}" if args.baseline_layout else ""
    run = root / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ") + f"-{args.layout}{comparison_suffix}-{args.mode}")
    run.mkdir()
    environment = dict(os.environ)
    environment.pop("REF_CANON", None)
    environment.pop("REF_SIGNALS", None)
    environment["PYTHONPATH"] = str(REPO)
    environment["WANDB_MODE"] = "disabled"
    provenance = {
        "status": "exploratory",
        "commit": git_output("rev-parse", "HEAD"),
        "working_tree": git_output("status", "--short"),
        "image_caller_supplied": args.image,
        "tracked_diff_sha256": hashlib.sha256(git_output("diff", "HEAD").encode()).hexdigest(),
        "physical_devices": [2, 3],
        "mode": args.mode,
        "layout": args.layout,
        "baseline_layout": args.baseline_layout,
        "runtime_environment": {
            name: value
            for name, value in environment.items()
            if name
            in {
                "CUDA_VISIBLE_DEVICES": None,
                "CUDA_DEVICE_ORDER": None,
                "CUDA_DEVICE_MAX_CONNECTIONS": None,
                "CUDA_MODULE_LOADING": None,
                "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": None,
                "HALO_FP32_MATMUL_PRECISION": None,
                "FLASH_ATTENTION_DETERMINISTIC": None,
                "CUTE_DSL_ENABLE_TVM_FFI": None,
                "FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED": None,
                "NVLINK_DOMAIN_SIZE": None,
                "NCCL_P2P_LEVEL": None,
                "NCCL_IB_DISABLE": None,
                "NCCL_NET_GDR_LEVEL": None,
                "EP_SUPPRESS_NCCL_CHECK": None,
            }
        },
        "attention": args.attention,
        "dataset_sha256": sha256(data),
        "template_sha256": sha256(CONFIG),
        "launcher_sha256": sha256(Path(__file__)),
        "recorder_sha256": sha256(REPO / "scripts/benchmarks/reference/recording.py"),
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "trl", "datasets")},
        "measurement": "Reference recorder; attended tokens, steps 6 onward; timing discards one warm-up launch per layout.",
        "limitation": "Variable-length UltraChat subset and live sinks differ from official reference rows.",
    }
    (run / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    if args.mode == "profile":
        run_launch(config, run / "diagnostic", environment)
        print(f"Diagnostic only; exclude profiler throughput from speed claims: {run}")
        return
    if args.baseline_layout:
        summary = paired_timing(config, run, environment, args.baseline_layout, args.layout, args.repeats)
    else:
        run_launch(config, run / "warmup-discarded", environment)
        results = [run_launch(config, run / f"repeat-{index + 1}", environment) for index in range(args.repeats)]
        summary = summarize_runs(results, [f"repeat-{index + 1}/recording.json" for index in range(args.repeats)])
    (run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
