"""Host-only dual-checkout driver. Prepare is CPU-only; run explicitly launches eight serialized GPU jobs."""

# ruff: noqa: T201 -- command-line progress and CPU probe results.

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path("/root/halo-runs/four-gpu/total-combined")
RUNS = Path("/root/halo-runs")
GIT = Path("/root/repos/tax/halo-private/.git")
IMAGE = "sha256:6dc97cb23334a740dec46cc5512f06858feb730d49e9daabcfeba2010939b3a4"
CHECKOUTS = {
    "baseline": Path("/root/repos/tax/halo-original-baseline"),
    "candidate": Path("/root/repos/tax/halo-attention-padding"),
}
COMMITS = {
    "baseline": "37fee13fca39a47b7ee4d3b357ec468f66b514ff",
    "candidate": "9631d7fc524046c4230e051975260ffb39f7310e",
}
DATA = RUNS / "ep1-tuning/capacity-data-4096/ultrachat-first-4096.jsonl"
DATA_SHA = "63b99773239ca9a5fb177027fb8faea9c65c02ac439cb8991b29819c76a02a13"
EXTERNAL = ("compare_checkouts.py", "validate_run.py", "checkout_probe.py", "total_combined_training.py")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def capture(command, cwd=None):
    return subprocess.run(command, cwd=cwd, text=True, capture_output=True, check=True).stdout.strip()


def container_path(path):
    return str(Path("/runs") / Path(path).resolve().relative_to(RUNS))


def sequence():
    launches = [(f"warmup-discarded-{role}", role, True) for role in COMMITS]
    for index in range(1, 4):
        order = ("baseline", "candidate") if index % 2 else ("candidate", "baseline")
        launches.extend((f"round-{index}-{role}", role, False) for role in order)
    return launches


def docker(role, command, *, gpu=False, environment=None):
    args = ["docker", "run", "--rm", "--init"]
    if gpu:
        args += ["--gpus", "all", "--ipc=host", "--ulimit", "memlock=-1", "--ulimit", "stack=67108864"]
    env = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": "/workspace",
        "HF_HOME": "/runs/hf",
        "HF_DATASETS_CACHE": "/runs/hf/datasets",
        "HALO_DATA_ROOT": "/runs",
        "WANDB_MODE": "disabled",
        "OMP_NUM_THREADS": "8",
        "RUFF_CACHE_DIR": "/tmp/ruff",
        **(environment or {}),
    }
    for key, value in sorted(env.items()):
        args += ["-e", f"{key}={value}"]
    args += [
        "-v",
        f"{CHECKOUTS[role]}:/workspace:ro",
        "-v",
        f"{GIT}:{GIT}:ro",
        "-v",
        f"{RUNS}:/runs",
        "-w",
        "/workspace",
        "--entrypoint",
        command[0],
        IMAGE,
        *command[1:],
    ]
    return args


def source_state():
    observed = {}
    for role, checkout in CHECKOUTS.items():
        commit = capture(["git", "rev-parse", "HEAD"], checkout)
        if commit != COMMITS[role] or capture(["git", "status", "--porcelain"], checkout):
            raise ValueError(f"{role} checkout must be clean at {COMMITS[role]}")
        observed[role] = {
            "path": str(checkout),
            "commit": commit,
            "tree": capture(["git", "rev-parse", "HEAD^{tree}"], checkout),
        }
    if capture(["docker", "image", "inspect", IMAGE, "--format", "{{.Id}}"]) != IMAGE:
        raise ValueError("Pinned image identity mismatch")
    if sha(DATA) != DATA_SHA:
        raise ValueError("Pinned dataset changed")
    sources = {str(ROOT / name): sha(ROOT / name) for name in EXTERNAL}
    for path in (
        RUNS / "four-gpu/row_recording.py",
        RUNS / "four-gpu/validation/compare_four_gpu.py",
        CHECKOUTS["candidate"] / "scripts/benchmarks/gptoss_ep1_tuning.py",
        CHECKOUTS["candidate"] / "scripts/benchmarks/gptoss_exploratory.py",
    ):
        sources[str(path)] = sha(path)
    return {
        "checkouts": observed,
        "image": IMAGE,
        "dataset": str(DATA),
        "dataset_sha256": DATA_SHA,
        "sources_sha256": sources,
    }


def cpu(command, log):
    with Path(log).open("w") as handle:
        subprocess.run(
            docker("candidate", ["python", container_path(ROOT / "validate_run.py"), *command]),
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=True,
        )


def prepare(root):
    root.mkdir(parents=True, exist_ok=False)
    state = source_state()
    cpu(
        ["prepare", container_path(root), "--template", "/runs/four-gpu/configs/b16-combined-full.yaml"],
        root / "prepare.log",
    )
    for role in COMMITS:
        probe = docker(
            role,
            [
                "python",
                container_path(ROOT / "checkout_probe.py"),
                role,
                container_path(root / f"{role}-config.json"),
                container_path(root / f"{role}-probe.json"),
            ],
        )
        write(root / f"{role}-probe-command.json", probe)
        with (root / f"{role}-probe.log").open("w") as log:
            subprocess.run(probe, stdout=log, stderr=subprocess.STDOUT, check=True)
    probes = {role: read(root / f"{role}-probe.json") for role in COMMITS}
    if probes["baseline"]["source_hashes"] != probes["candidate"]["source_hashes"]:
        raise ValueError("Shared wrapper/own reference kit/dependencies/chat template hashes differ")
    snapshots = {}
    for source, digest in state["sources_sha256"].items():
        name = f"source-{len(snapshots):02d}-{Path(source).name}"
        shutil.copyfile(source, root / name)
        snapshots[source] = {"snapshot": str(root / name), "sha256": digest}
    plan = {
        "scope": "custom local original-source versus combined-source comparison; not an official score",
        "official_reference_result": False,
        "provenance": state,
        "snapshots": snapshots,
        "config_hashes": {role: sha(root / f"{role}-config.json") for role in COMMITS},
        "sequence": [{"name": name, "role": role, "discarded_warmup": warm} for name, role, warm in sequence()],
        "launch_timeout_seconds": 600,
        "termination_grace_seconds": 30,
        "steps": 25,
        "measured_from_step": 6,
        "world_size": 4,
        "microbatch": 16,
        "usable_train_rows": 1829,
        "needed_unique_rows": 1600,
        "normalization": "identical global/rank rows, labels, padding, auxiliary-loss microbatch composition and token denominator required",
        "numerical_acceptance_threshold": None,
        "runtime_environment": {
            "CUDA_VISIBLE_DEVICES": "0,1,2,3",
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "FLASH_ATTENTION_DETERMINISTIC": "0",
            "HALO_FUSED_GLU": "1",
        },
    }
    write(root / "plan.json", plan)
    write(
        root / "summary.json",
        {
            "status": "prepared",
            "official_reference_result": False,
            "plan": str(root / "plan.json"),
            "launches": [],
            "comparison": None,
        },
    )
    print(f"Prepared CPU-only plan: {root}", flush=True)


def verify_plan(root, plan):
    if source_state() != plan["provenance"]:
        raise ValueError("Source/image/data identity changed since preparation")
    for role, digest in plan["config_hashes"].items():
        if sha(root / f"{role}-config.json") != digest:
            raise ValueError("Prepared config changed")
    if plan["sequence"] != [{"name": n, "role": r, "discarded_warmup": w} for n, r, w in sequence()]:
        raise ValueError("The fixed eight-launch ordering changed")


def hardware():
    query = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,pci.bus_id,driver_version,memory.total",
        "--format=csv,noheader",
    ]
    rows = capture(query).splitlines()
    if len(rows) != 4 or {row.split(",", 1)[0].strip() for row in rows} != {"0", "1", "2", "3"}:
        raise ValueError("Require exactly four visible physical GPUs")
    return rows


def aggregate(root, report):
    cpu(["aggregate", container_path(root)], root / "aggregate.log")
    report["comparison"] = read(root / "comparison.json")
    write(root / "summary.json", report)


def run(root):
    plan, report = read(root / "plan.json"), read(root / "summary.json")
    if report["status"] != "prepared" or report["launches"]:
        raise ValueError("Use a fresh prepared plan; partial GPU runs are retained, never silently resumed")
    verify_plan(root, plan)
    report["hardware"] = hardware()
    report["status"] = "running"
    write(root / "summary.json", report)
    try:
        for name, role, warmup in sequence():
            verify_plan(root, plan)
            if hardware() != report["hardware"]:
                raise ValueError("GPU identities/driver/memory changed between launches")
            directory = root / name
            directory.mkdir()
            config = read(root / f"{role}-config.json")
            config["output_dir"] = container_path(directory / "training")
            write(directory / "resolved.yaml", config)  # JSON is a YAML subset, preserving parsed types exactly.
            env = {
                **plan["runtime_environment"],
                "HALO_BENCH_TOTAL_ROLE": role,
                "HALO_FA4_PADDING_SCATTER": str(int(role == "candidate")),
                "REF_OUT": container_path(directory / "recording.json"),
            }
            command = docker(
                role,
                [
                    "timeout",
                    "--signal=TERM",
                    "--kill-after=30s",
                    "600s",
                    "torchrun",
                    "--standalone",
                    "--nnodes=1",
                    "--nproc_per_node=4",
                    container_path(ROOT / "total_combined_training.py"),
                    "scripts/training/sft.py",
                    container_path(directory / "resolved.yaml"),
                ],
                gpu=True,
                environment=env,
            )
            write(directory / "command.json", command)
            entry = {
                "name": name,
                "role": role,
                "discarded_warmup": warmup,
                "status": "running",
                "directory": str(directory),
                "recording": str(directory / "recording.json"),
                "config_sha256": sha(directory / "resolved.yaml"),
                "observed_source_commit": COMMITS[role],
            }
            report["launches"].append(entry)
            write(root / "summary.json", report)
            print(f"Launching {name}; log {directory / 'run.log'}", flush=True)
            start = time.monotonic()
            with (directory / "run.log").open("w") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            entry["whole_launch_seconds"] = time.monotonic() - start
            cpu(["validate", container_path(directory), "--role", role], directory / "validation.log")
            validated = read(directory / "validated-run.json")
            r = validated["result"]
            entry.update(
                status="validated",
                metrics={
                    k: r[k]
                    for k in (
                        "cluster_tokens_per_second",
                        "tokens_per_second_per_gpu",
                        "peak_mem_allocated_gib",
                        "peak_mem_reserved_gib",
                        "steady_wall_s",
                        "steady_tokens",
                        "time_to_first_step_s",
                        "losses",
                        "grad_norms",
                    )
                },
            )
            write(root / "summary.json", report)
            aggregate(root, report)
        if report["comparison"]["complete_measured_pairs"] != 3:
            raise ValueError("Incomplete measured pair set")
        report["status"] = "completed-custom-local-paired"
    except BaseException as exc:
        if report["launches"] and report["launches"][-1]["status"] == "running":
            report["launches"][-1].update(status="failed", error=f"{type(exc).__name__}: {exc}")
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write(root / "summary.json", report)
    print(root, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "audit"))
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    root = (args.run_dir or ROOT / (datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-original-vs-combined")).resolve()
    root.relative_to(ROOT)
    if args.mode == "prepare":
        prepare(root)
    elif args.mode == "run":
        run(root)
    else:
        report = read(root / "summary.json")
        aggregate(root, report)
        print(root / "comparison.json")


if __name__ == "__main__":
    main()
