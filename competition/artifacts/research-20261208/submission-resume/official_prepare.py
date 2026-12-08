"""CPU-only preparation through the unchanged base reference CLI; no GPU/cloud jobs.
Defaults to the two requested GPT-OSS SFT layouts; supports all nine without editing the kit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
BASE = "37fee13fca39a47b7ee4d3b357ec468f66b514ff"
PREFIX = "gpt-oss-20b-sft-"
ROWS = tuple(
    PREFIX + suffix
    for suffix in (
        "ep2",
        "ep8",
        "ep8-cp8",
        "par-ep1",
        "par-ep2",
        "par-ep8",
        "par-ep8-tp2",
        "par-ep8-cp2",
        "par-ep4-etp2",
    )
)
DEFAULT_ROWS = (PREFIX + "par-ep1", PREFIX + "ep2")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def git(checkout, *args):
    return subprocess.check_output(
        ["git", "-c", f"safe.directory={checkout}", "-C", str(checkout), *args], text=True
    ).strip()


def context(args):
    checkout = Path(args.checkout).resolve()
    if git(checkout, "rev-parse", "HEAD") != BASE:
        raise ValueError("Preparation must use the exact declared base37fee checkout")
    if git(checkout, "status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("Source checkout is dirty")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.chdir(checkout)
    sys.path.insert(0, str(checkout))
    import yaml

    from scripts.benchmarks.reference.provenance import KIT_FILES
    from scripts.benchmarks.reference.rows import load_rows, resolve_largest_batch

    rows = load_rows()
    selected = list(ROWS if args.all_rows else args.rows or DEFAULT_ROWS)
    if len(selected) != len(set(selected)) or any(row not in ROWS for row in selected):
        raise ValueError("Duplicate or unsupported GPT-OSS row")
    output = []
    models = {}
    for name in selected:
        row = rows[name]
        config = yaml.safe_load((checkout / row["config"]).read_text())
        available = sorted({p["seq"] for p in row["points"]})
        lengths = available if args.all_lengths else sorted(set(args.seq or (1024, 4096)))
        if set(lengths) - set(available):
            raise ValueError(f"{name} has no requested length: {lengths}")
        if row["method"] != "sft" or row["status"] != "ready":
            raise ValueError("Only ready stock SFT rows supported")
        accumulation = config.get("gradient_accumulation_steps", 1)
        points = []
        for length in lengths:
            batch = resolve_largest_batch(row, length)
            count = row["steps"] * row["dp"] * accumulation * batch
            points.append(
                {
                    "seq": length,
                    "canonical_rows": count,
                    "search_cap_batch": batch,
                    "canonical_tokens": count * length,
                    "batch1_rows_consumed": row["steps"] * row["dp"] * accumulation,
                }
            )
        output.append(
            {
                "id": name,
                "ranks": row["nproc"],
                "data_parallel_size": row["dp"],
                "expert_parallel_size": config.get("expert_parallel_size", 1),
                "expert_tensor_parallel_size": config.get("expert_tensor_parallel_size", 1),
                "tensor_parallel_size": config.get("tensor_parallel_size", 1),
                "context_parallel_size": config.get("context_parallel_size", 1),
                "gradient_checkpointing": config["gradient_checkpointing"],
                "model": row["model"],
                "dataset": row["dataset"],
                "config_sha256": digest(checkout / row["config"]),
                "steps": row["steps"],
                "points": points,
            }
        )
        models[row["model"]["id"]] = row["model"]["revision"]
    total = sum(point["canonical_tokens"] for row in output for point in row["points"])
    return (
        checkout,
        rows,
        {
            "base_commit": BASE,
            "base_tree": git(checkout, "rev-parse", "HEAD^{tree}"),
            "script_sha256": digest(__file__),
            "kit_sha256": {name: digest(checkout / name) for name in KIT_FILES},
            "rows": output,
            "models": models,
            "total_canonical_tokens": total,
            "logical_ids_labels_int32_bytes": 8 * total,
            "size_note": "Logical token/label bytes only; canonical JSON, Arrow masks/metadata, HF caches and weights are additional.",
            "protocol_note": "Official data size is the complete search-cap dataset even for measure batch1. No prefix truncation, row edits or custom sharding.",
        },
    )


def completed(root, row, lengths):
    from scripts.benchmarks.reference.provenance import require_data
    from scripts.benchmarks.reference.rows import data_dir

    # Canonical files alone are insufficient: require each published native dataset and build record too.
    hashes = require_data(root, row, lengths)
    output = {}
    for seq in lengths:
        directory = data_dir(root, row["id"], seq)
        build = json.loads((directory / "build.json").read_text())
        if not (directory / "halo").is_dir() or build["row"] != row["id"] or build["data_parallel_size"] != row["dp"]:
            raise ValueError("Incomplete/wrong native dataset export")
        files = [p for p in directory.rglob("*") if p.is_file()]
        output[str(seq)] = {
            "canonical_sha256": hashes[str(seq)],
            "build": build,
            "files": len(files),
            "bytes": sum(p.stat().st_size for p in files),
        }
    return output


def stop(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def prepare(args, checkout, rows, plan):
    root = Path(args.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    report_path = Path(args.report).resolve() if args.report else root / "official-preparation.json"
    previous = json.loads(report_path.read_text()) if report_path.exists() else None
    if previous and previous["plan"] != plan:
        raise ValueError("Preparation plan changed; retain previous report and choose a fresh --report path")
    report = previous or {"plan": plan, "prepared": {}, "complete": False, "started": time.time()}
    write(report_path, report)
    deadline = args.deadline_epoch or time.time() + args.timeout
    for record in plan["rows"]:
        name = record["id"]
        lengths = [p["seq"] for p in record["points"]]
        try:
            result = completed(root, rows[name], lengths)
        except FileNotFoundError:
            result = None
        if result is None:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise TimeoutError("CPU preparation deadline reached before next row")
            log = root / "preparation-logs" / f"{name}-{time.time_ns()}.log"
            log.parent.mkdir(exist_ok=True)
            command = [
                sys.executable,
                "-B",
                "scripts/benchmarks/reference/compare.py",
                "data",
                name,
                "--root",
                str(root),
                *[arg for seq in lengths for arg in ("--seq", str(seq))],
            ]
            record_path = log.with_suffix(".json")
            launch = {"command": command, "cwd": str(checkout), "CUDA_VISIBLE_DEVICES": "", "started": time.time()}
            write(record_path, launch)
            with log.open("w") as out:
                process = subprocess.Popen(
                    command,
                    cwd=checkout,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"},
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    code = process.wait(timeout=min(args.timeout, remaining))
                except (subprocess.TimeoutExpired, KeyboardInterrupt):
                    stop(process)
                    write(record_path, {**launch, "status": "interrupted_or_timeout", "finished": time.time()})
                    raise
            write(record_path, {**launch, "returncode": code, "finished": time.time(), "log_sha256": digest(log)})
            if code:
                raise RuntimeError(f"Official data builder failed ({code}); preserved {log}")
            result = completed(root, rows[name], lengths)
        for point in record["points"]:
            actual = result[str(point["seq"])]["build"]
            if actual["rows"] != point["canonical_rows"] or actual["seq"] != point["seq"]:
                raise ValueError("Generated canonical rows differ from unchanged row requirements")
        report["prepared"][name] = result
        write(report_path, report)
        sys.stdout.write(json.dumps({"prepared": name, "lengths": lengths}) + "\n")
        sys.stdout.flush()
    if git(checkout, "status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("Data preparation changed the checkout")
    report.update(complete=True, finished=time.time())
    write(report_path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "prepare", "cache-models"))
    parser.add_argument("--checkout", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--report")
    parser.add_argument("--rows", nargs="+", choices=ROWS)
    parser.add_argument("--all-rows", action="store_true")
    parser.add_argument("--seq", type=int, action="append")
    parser.add_argument("--all-lengths", action="store_true")
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--deadline-epoch", type=float)
    args = parser.parse_args()
    if (args.all_rows and args.rows) or (args.all_lengths and args.seq):
        parser.error("Choose explicit rows/lengths or all, not both")

    def interrupted(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    checkout, rows, plan = context(args)
    if args.mode == "plan":
        sys.stdout.write(json.dumps(plan, indent=2) + "\n")
        if args.report:
            write(args.report, plan)
    elif args.mode == "prepare":
        prepare(args, checkout, rows, plan)
    else:
        from huggingface_hub import snapshot_download

        downloads = {}
        for model, revision in plan["models"].items():
            path = snapshot_download(
                model,
                revision=revision,
                allow_patterns=[
                    "*.safetensors",
                    "*.json",
                    "*.jinja",
                    "*.tiktoken",
                    "*.model",
                    "*.txt",
                    "*.py",
                    "*.vocab",
                    "*.merges",
                ],
            )
            downloads[model] = {"revision": revision, "path": path}
        result = {"plan": plan, "models": downloads, "finished": time.time()}
        write(args.report or Path(args.root) / "official-model-cache.json", result)
        sys.stdout.write(json.dumps(downloads, indent=2) + "\n")


if __name__ == "__main__":
    main()
