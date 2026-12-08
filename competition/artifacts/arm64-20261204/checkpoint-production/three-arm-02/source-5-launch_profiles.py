"""Host stdlib launcher: prepare is CPU-only; run launches one bounded four-GPU diagnostic."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path("/root/halo-runs/four-gpu/step-profile-9631")
RUNS = Path("/root/halo-runs")
CHECKOUT = Path("/root/repos/tax/halo-attention-padding")
GIT = Path("/root/repos/tax/halo-private/.git")
COMMIT = "9631d7fc524046c4230e051975260ffb39f7310e"
IMAGE = "sha256:6dc97cb23334a740dec46cc5512f06858feb730d49e9daabcfeba2010939b3a4"
FILES = [
    "launch_profiles.py",
    "profile_training.py",
    "production_observation.py",
    "prepare_configs.py",
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mapped(path):
    return str(Path("/runs") / Path(path).resolve().relative_to(RUNS))


def capture(command):
    return subprocess.check_output(command, text=True).strip()


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + "\n")


def provenance():
    commit = capture(["git", "-C", str(CHECKOUT), "rev-parse", "HEAD"])
    if commit != COMMIT or capture(
        ["git", "-C", str(CHECKOUT), "status", "--porcelain"]
    ):
        raise ValueError("Require clean pinned production checkout")
    if capture(["docker", "image", "inspect", IMAGE, "--format", "{{.Id}}"]) != IMAGE:
        raise ValueError("Pinned image identity mismatch")
    paths = [ROOT / name for name in FILES] + [RUNS / "four-gpu/row_recording.py"]
    return {
        "commit": commit,
        "tree": capture(["git", "-C", str(CHECKOUT), "rev-parse", "HEAD^{tree}"]),
        "image": IMAGE,
        "source_sha256": {str(p): sha(p) for p in paths},
    }


def docker(command, env=None, gpu=False, name=None):
    args = ["docker", "run", "--rm", "--init"]
    if name:
        args += ["--name", name]
    if gpu:
        args += [
            "--gpus",
            "all",
            "--ipc=host",
            "--ulimit",
            "memlock=-1",
            "--ulimit",
            "stack=67108864",
        ]
    values = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": "/workspace:" + mapped(ROOT),
        "HF_HOME": "/runs/hf",
        "HF_DATASETS_CACHE": "/runs/hf/datasets",
        "HALO_DATA_ROOT": "/runs",
        "WANDB_MODE": "disabled",
        "OMP_NUM_THREADS": "8",
        "RUFF_CACHE_DIR": "/tmp/ruff",
        **(env or {}),
    }
    for key, value in sorted(values.items()):
        args += ["-e", f"{key}={value}"]
    args += [
        "-v",
        f"{CHECKOUT}:/workspace:ro",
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


def command(root, batch):
    target = root / f"b{batch}"
    env = {
        "CUDA_VISIBLE_DEVICES": "0,1,2,3",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "HALO_FA4_PADDING_SCATTER": "1",
        "HALO_FUSED_GLU": "1",
        "FLASH_ATTENTION_DETERMINISTIC": "0",
        "REF_OUT": mapped(target / "recording.json"),
    }
    if batch == 64:
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    name = "halo-profile-" + hashlib.sha256(str(target).encode()).hexdigest()[:12]
    args = docker(
        [
            "timeout",
            "--signal=TERM",
            "--kill-after=30s",
            "1200s",
            "torchrun",
            "--standalone",
            "--nnodes=1",
            "--nproc_per_node=4",
            mapped(ROOT / "profile_training.py"),
            "scripts/training/sft.py",
            mapped(target / "config.yaml"),
        ],
        env,
        gpu=True,
        name=name,
    )
    return {"command": args, "container_name": name, "environment": env}


def prepare(root):
    state = provenance()
    root.mkdir(parents=True, exist_ok=False)
    with (root / "prepare.log").open("w") as log:
        subprocess.run(
            docker(["python", mapped(ROOT / "prepare_configs.py"), mapped(root)]),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=240,
        )
    snapshots = {}
    for index, (source, digest) in enumerate(state["source_sha256"].items()):
        dst = root / f"source-{index:02d}-{Path(source).name}"
        shutil.copyfile(source, dst)
        snapshots[source] = {"path": str(dst), "sha256": digest}
    cases = {
        str(batch): {
            **command(root, batch),
            "config_sha256": sha(root / f"b{batch}/config.yaml"),
        }
        for batch in [16, 64]
    }
    plan = {
        "status": "prepared",
        "scope": "local CUDA-only diagnostic, not speed comparison or official score",
        "timing_eligible": False,
        "provenance": state,
        "snapshots": snapshots,
        "cases": cases,
        "steps": 12,
        "active_steps": [7, 8, 9],
        "post_window_rank0_counts_step": 10,
        "timeout_seconds": 1200,
    }
    write(root / "plan.json", plan)
    print(str(root / "plan.json"))


def run(root, batch):
    plan = json.loads((root / "plan.json").read_text())
    if plan["provenance"] != provenance():
        raise ValueError("Frozen source/image provenance changed")
    case = plan["cases"][str(batch)]
    target = root / f"b{batch}"
    if case["config_sha256"] != sha(target / "config.yaml"):
        raise ValueError("Config changed")
    if (target / "run.log").exists():
        raise ValueError("Case already launched; prepare a fresh root")
    result = {"status": "started", "timing_eligible": False}
    write(target / "launch.json", result)
    try:
        with (target / "run.log").open("w") as log:
            completed = subprocess.run(
                case["command"], stdout=log, stderr=subprocess.STDOUT, timeout=1260
            )
        result["returncode"] = completed.returncode
        if completed.returncode:
            raise RuntimeError("GPU diagnostic failed; inspect run.log")
        for rank in range(4):
            data = json.loads((target / f"profile-rank{rank:02d}.json").read_text())
            if data["status"] != "completed" or not all(
                data["coverage_checks"].values()
            ):
                raise RuntimeError("Incomplete profile coverage")
            traces = list((target / "profile").glob(f"*-rank{rank:02d}.trace.json.gz"))
            if len(traces) != 1:
                raise RuntimeError("Expected one trace per rank")
        result["status"] = "completed"
    except BaseException as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        subprocess.run(
            ["docker", "rm", "-f", case["container_name"]],
            capture_output=True,
            timeout=45,
            check=False,
        )
        raise
    finally:
        write(target / "launch.json", result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "run"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=[16, 64])
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root.resolve())
    elif args.batch is None:
        parser.error("run requires --batch")
    else:
        run(args.root.resolve(), args.batch)


if __name__ == "__main__":
    main()
