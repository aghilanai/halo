"""Prepare a pinned larger real-data sample and optionally screen EP1 capacity.
Preparation is CPU-only. Screen mode launches GPUs 2,3 and is capacity-only at a new global batch.
"""

import argparse
import dataclasses
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from datasets import load_dataset
from ruamel.yaml import YAML
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from halo.configs.sft import SFTScriptArguments
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_chat_row_processor, text_render_kwargs
from halo.data.sources.loading import load_datasets_auto
from halo.data.turn_markers import resolve_eos_token_ids
from halo.model_loading.tokenizer_setup import configure_run_tokenizer
from scripts.benchmarks import gptoss_exploratory as common


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def prepare_sample(directory, count):
    path, manifest_path = directory / f"ultrachat-first-{count}.jsonl", directory / "source.json"
    expected = {"dataset": common.DATASET, "revision": common.REVISION, "split": "train_sft", "raw_rows": count}
    if path.exists() or manifest_path.exists():
        if not path.is_file() or not manifest_path.is_file():
            raise ValueError("Incomplete existing sample")
        if json.loads(manifest_path.read_text()) != {**expected, "sha256": common.sha256(path)}:
            raise ValueError("Pinned sample manifest/hash mismatch")
        return path
    dataset = load_dataset(common.DATASET, revision=common.REVISION, split="train_sft", streaming=True)
    temporary = path.with_suffix(".jsonl.tmp")
    seen = 0
    with temporary.open("w") as handle:
        for row in dataset.take(count):
            handle.write(json.dumps({"messages": row["messages"]}, ensure_ascii=False) + "\n")
            seen += 1
    if seen != count:
        raise ValueError(f"Source supplied {seen} rows, requested {count}")
    temporary.replace(path)
    write_json(manifest_path, {**expected, "sha256": common.sha256(path)})
    return path


def count_ready(path, template):
    values = {**template, "dataset": str(path)}
    fields = {field.name for field in dataclasses.fields(SFTScriptArguments)}
    args = SFTScriptArguments(**{key: value for key, value in values.items() if key in fields})
    model, revision = template["model_name_or_path"], template["model_revision"]
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    tokenizer = configure_run_tokenizer(
        args, None, tokenizer, template["max_length"], embeddings_sharded=lambda _: False
    )
    model_config = AutoConfig.from_pretrained(model, revision=revision)
    generation_config = GenerationConfig.from_pretrained(model, revision=revision)
    eos = resolve_eos_token_ids(tokenizer, model_config, generation_config)
    processor = build_chat_row_processor(
        tokenizer, template["max_length"], eos_token_ids=eos, **text_render_kwargs(args)
    )
    splits, preprocessed = load_datasets_auto(
        str(path),
        template["test_size"],
        args.dataset_ratio,
        conversation_field=args.conversation_field,
        seed=template["data_seed"],
        data_parallel_size=2,
    )
    if preprocessed:
        raise ValueError("Expected raw pinned conversation rows")
    counts = {}
    for split, rows in splits.items():
        kept, tokens = 0, 0
        digest = hashlib.sha256()
        for row in rows:
            processed = processor(row)
            if is_valid_example(processed):
                kept += 1
                tokens += len(processed["input_ids"])
                digest.update(json.dumps(processed["input_ids"], separators=(",", ":")).encode() + b"\n")
        counts[split] = {
            "before_length_filter": len(rows),
            "ready_rows": kept,
            "attended_tokens": tokens,
            "token_ids_sha256": digest.hexdigest(),
        }
    return {
        "method": "Halo raw loader/schema/split + configured pinned tokenizer + build_chat_row_processor/is_valid_example; no model",
        "dataset_sha256": common.sha256(path),
        "template_sha256": common.sha256(common.CONFIG),
        "model": model,
        "model_revision": revision,
        "max_length": template["max_length"],
        "test_size": template["test_size"],
        "data_seed": template["data_seed"],
        "splits": counts,
        "cuda_initialized": torch.cuda.is_initialized(),
    }


def configs(args, data, template):
    output = {}
    for micro in args.microbatches:
        if micro < 1 or args.global_batch % (2 * micro):
            raise ValueError(f"Invalid global batch {args.global_batch} for microbatch {micro}")
        accumulation = args.global_batch // (2 * micro)
        config = {
            **template,
            "dataset": str(data),
            "expert_parallel_size": 1,
            "expert_tensor_parallel_size": 1,
            "per_device_train_batch_size": micro,
            "gradient_accumulation_steps": accumulation,
            "max_steps": args.steps,
            "gradient_checkpointing": args.checkpoint != "off",
            "fsdp_shard_ep1_experts": True,
            "fsdp_reshard_after_forward": False,
            "fsdp_reshard_after_backward": True,
            "fsdp_defer_grad_sync": False,
            "enable_torch_profiler": False,
        }
        config.pop("gradient_checkpointing_kwargs", None)
        if args.checkpoint != "off":
            config["gradient_checkpointing_kwargs"] = {
                "use_reentrant": True,
                "every_n_layers": args.every_n_layers if args.checkpoint == "every_n" else 1,
            }
        if args.fused_linear_ce:
            config["use_liger_kernel"] = True
            config["liger_kernel_config"] = {"cross_entropy": False, "fused_linear_cross_entropy": True}
        checkpoint_name = f"every_n{args.every_n_layers}" if args.checkpoint == "every_n" else args.checkpoint
        suffix = "-flce" if args.fused_linear_ce else ""
        output[f"g{args.global_batch}-b{micro}-a{accumulation}-{checkpoint_name}{suffix}"] = config
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "screen"))
    parser.add_argument("--root", type=Path, default=Path("/runs/ep1-tuning"))
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--global-batch", type=int, default=64)
    parser.add_argument("--microbatches", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--checkpoint", choices=("off", "every_n", "full"), default="off")
    parser.add_argument("--every-n-layers", type=int, default=2)
    parser.add_argument(
        "--fused-linear-ce", action="store_true", help="Fuse lm_head + cross-entropy; omit full logits/entropy"
    )
    parser.add_argument("--image", default="halo:arm64-blackwell-dev")
    args = parser.parse_args()
    if args.rows < 1 or args.global_batch < 2 or args.steps < 6 or args.every_n_layers < 1:
        parser.error("Positive row/global-batch/checkpoint counts and at least six steps are required")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "2,3":
        parser.error("CUDA_VISIBLE_DEVICES must be exactly 2,3 (prepare still launches no GPU)")
    root = args.root.resolve()
    if not root.is_relative_to(Path("/runs")):
        parser.error("Root must be under /runs")
    directory = root / f"capacity-data-{args.rows}"
    directory.mkdir(parents=True, exist_ok=True)
    template = YAML(typ="safe").load(common.CONFIG)
    data = prepare_sample(directory, args.rows)
    readiness_path = directory / "readiness.json"
    if args.mode == "prepare":
        readiness = count_ready(data, template)
        write_json(readiness_path, readiness)
        print(json.dumps(readiness, indent=2), flush=True)
    else:
        readiness = json.loads(readiness_path.read_text())
    if readiness["dataset_sha256"] != common.sha256(data) or readiness["template_sha256"] != common.sha256(
        common.CONFIG
    ):
        raise ValueError("Readiness evidence is stale: rerun prepare")
    needed = args.global_batch * args.steps
    available = readiness["splits"]["train"]["ready_rows"]
    if available < needed:
        raise ValueError(f"Only {available} ready training rows; need {needed} for full windows without another epoch")
    plans = configs(args, data, template)
    config_dir = directory / "configs"
    config_dir.mkdir(exist_ok=True)
    for name, config in plans.items():
        with (config_dir / f"{name}.yaml").open("w") as handle:
            YAML().dump(config, handle)
    print(f"Observed {available} ready training rows; need {needed}. Configs: {config_dir}", flush=True)
    if args.mode == "prepare":
        return
    run = root / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ") + "-capacity")
    run.mkdir()
    report = {
        "status": "capacity-only",
        "comparison_to_global_batch_8": "not comparable: global batch and dataset changed",
        "image_caller_supplied": args.image,
        "global_batch": args.global_batch,
        "ready_train_rows_cpu": available,
        "data_sha256": common.sha256(data),
        "script_sha256": common.sha256(Path(__file__)),
        "fused_linear_cross_entropy": args.fused_linear_ce,
        "metric_limitations": (
            "Training omits full logits and entropy; token accuracy is available only through the fused output field."
            if args.fused_linear_ce
            else None
        ),
        "equivalence_validation": "Not established by capacity screens; compare loss and gradients at identical microbatch/data/settings.",
        "cases": [],
    }
    environment = {**os.environ, "PYTHONPATH": str(common.REPO), "WANDB_MODE": "disabled"}
    for key in ("REF_CANON", "REF_SIGNALS", "REF_OUT"):
        environment.pop(key, None)
    for name, config in plans.items():
        case_dir = run / name
        case = {"name": name, "directory": str(case_dir)}
        report["cases"].append(case)
        try:
            result = common.run_launch(config, case_dir, environment)
            logged_counts = [
                int(value.replace(",", ""))
                for value in re.findall(r"Num examples\s*=\s*([\d,]+)", (case_dir / "run.log").read_text())
            ]
            if not logged_counts or any(value != available for value in logged_counts):
                raise ValueError(f"Trainer Num examples {logged_counts} differs from CPU readiness {available}")
            if result["samples_per_step_list"] != [args.global_batch] * args.steps:
                raise ValueError("An optimizer step did not consume the complete global batch")
            case.update(status="fit", ready_train_rows_trainer=logged_counts, result=result)
        except subprocess.CalledProcessError as error:
            log = (case_dir / "run.log").read_text()
            case.update(
                status="oom" if re.search(r"out of memory|OutOfMemoryError", log, re.I) else "failed", error=str(error)
            )
            write_json(run / "summary.json", report)
            if case["status"] != "oom":
                raise
        write_json(run / "summary.json", report)
    print(f"Saved capacity-only report {run / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
