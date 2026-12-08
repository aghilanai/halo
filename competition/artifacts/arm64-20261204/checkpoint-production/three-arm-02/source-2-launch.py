"""Host-only serialized fullGC/noGC timing; parent explicitly launches each job."""

import argparse
import hashlib
import json
import math
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/root/halo-runs/four-gpu/step-profile-9631")
import launch_profiles as pinned

sys.path.insert(0, "/root/halo-runs/four-gpu/total-combined")
import compare_checkouts as dual

ROOT = Path(__file__).resolve().parent
FILES = [ROOT / n for n in ["training.py", "prepare.py", "launch.py"]] + [
    Path("/root/halo-runs/four-gpu/row_recording.py"),
    Path("/root/halo-runs/four-gpu/step-profile-9631/production_observation.py"),
    Path(pinned.__file__),
    Path(dual.__file__),
]


def read(p):
    return json.loads(Path(p).read_text())


def write(p, x):
    Path(p).write_text(json.dumps(x, indent=2) + "\n")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def mapped(p):
    return pinned.mapped(p)


def source_hashes():
    return {str(p): sha(p) for p in FILES}


def command(root, case):
    target = root / case
    role = case.rsplit("-", 1)[-1]
    env = {
        "PYTHONPATH": "/workspace:" + mapped(ROOT),
        "CUDA_VISIBLE_DEVICES": "0,1,2,3",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "NVLINK_DOMAIN_SIZE": "4",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "HALO_FUSED_GLU": "1",
        "HALO_FA4_PADDING_SCATTER": "0" if role == "original" else "1",
        "HALO_GC_CASE": role,
        "FLASH_ATTENTION_DETERMINISTIC": "0",
        "REF_OUT": mapped(target / "recording.json"),
    }
    name = "halo-gc-policy-" + hashlib.sha256(str(target).encode()).hexdigest()[:12]
    cmd = dual.docker(
        "baseline" if role == "original" else "candidate",
        [
            "timeout",
            "--signal=TERM",
            "--kill-after=30s",
            "900s",
            "torchrun",
            "--standalone",
            "--nnodes=1",
            "--nproc_per_node=4",
            mapped(ROOT / "training.py"),
            "scripts/training/sft.py",
            mapped(target / "config.yaml"),
        ],
        environment=env,
        gpu=True,
    )
    cmd[2:2] = ["--name", name]
    return {"command": cmd, "environment": env, "container_name": name, "config_sha256": sha(target / "config.yaml")}


def prepare(root):
    state = dual.source_state()
    root.mkdir(parents=True, exist_ok=False)
    cmd = dual.docker(
        "candidate",
        ["python", mapped(ROOT / "prepare.py"), mapped(root)],
        environment={"PYTHONPATH": "/workspace:" + mapped(ROOT), "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"},
    )
    with (root / "prepare.log").open("w") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=180)
    cases = read(root / "preparation.json")["cases"]
    for i, p in enumerate(FILES):
        shutil.copyfile(p, root / f"source-{i}-{p.name}")
    plan = {
        "scope": "Three actual-source arms: original37fee/fullGC, current9631/all3/fullGC, current9631/all3/noGC. Production SFT entrypoint and real aux-carrier setup in allarms. Same b16/global64 raggedrows,livefrozensinks,stockCE. Not official score.",
        "production": state,
        "sources_sha256": source_hashes(),
        "case_order": cases,
        "cases": {c: command(root, c) for c in cases},
        "prerequisite": "Corrected production-setup tiny fullGC/noGC parity must pass before promotion; parent owns launches.",
        "protocol": "Three discarded25stepwarmups;3interleavedtriplets original/full/off,off/full/original,full/original/off;first5 excluded everypoint.",
        "failure_policy": "Stop onOOM/timeout/nonfinite/missingauxcarrier/helpercoverage/inputnormalizer/source mismatch; no automatic retry.",
        "quality_claim": False,
    }
    write(root / "plan.json", plan)
    print(root / "plan.json")


def validate(root, case):
    target = root / case
    plan = read(root / "plan.json")
    r = read(target / "recording.json")
    role = case.rsplit("-", 1)[-1]
    checkout_role = "baseline" if role == "original" else "candidate"
    assert r["halo_commit"] == plan["production"]["checkouts"][checkout_role]["commit"] and r["config_sha256"] == plan[
        "cases"
    ][case]["config_sha256"] == sha(target / "config.yaml")
    assert (
        r["world_size"] == r["data_parallel_size"] == 4
        and r["num_steps"] == 25
        and r["measured_from_step"] == 6
        and r["samples_per_step_list"] == [64] * 25
    )
    assert all(
        len(r[k]) == 25 and all(isinstance(x, (int, float)) and math.isfinite(x) for x in r[k])
        for k in ["losses", "grad_norms", "step_times_s"]
    )
    rows = []
    for rank in range(4):
        s = read(target / f"checkpoint-rank{rank:02d}.json")
        assert (
            s["status"] == "completed"
            and all(s["checks"].values())
            and s["gradient_checkpointing"] == (role != "off")
            and s["role"] == role
        )
        assert s["original_loss_shifts_labels"] == [True] and s["lifecycle"] == {
            "train_entries": 1,
            "installs": 1,
            "completed": 1,
            "restores": 1,
        }
        row = read(target / f"row-evidence-rank-{rank}.json")
        assert row["normalization"] == {
            "average_tokens_across_devices": True,
            "model_accepts_loss_kwargs": True,
            "custom_compute_loss_func": False,
            "loss_shifts_labels": True,
            "gradient_accumulation_steps": 1,
            "per_device_train_batch_size": 16,
        }
        assert len(row["steps"]) == 25
        rows.append(row["steps"])
    for step in range(25):
        assert all(len(rank[step]) == 1 and len(rank[step][0]["rows"]) == 16 for rank in rows)
        targets = sum(rank[step][0]["target_tokens"] for rank in rows)
        assert all(rank[step][0]["num_items_in_batch"] == targets for rank in rows)
        assert sum(v["attended"] for rank in rows for v in rank[step][0]["rows"]) == r["tokens_per_step_list"][step]
    assert math.isclose(
        r["cluster_tokens_per_second"], sum(r["tokens_per_step_list"][5:]) / sum(r["step_times_s"][5:]), rel_tol=1e-12
    )
    return r, rows


def run(root, case):
    plan = read(root / "plan.json")
    now = dual.source_state()
    assert plan["sources_sha256"] == source_hashes() and plan["production"] == now
    target = root / case
    item = plan["cases"][case]
    assert sha(target / "config.yaml") == item["config_sha256"]
    if (target / "run.log").exists():
        raise ValueError("Fresh case required")
    with (target / "run.log").open("w") as log:
        try:
            code = subprocess.run(item["command"], stdout=log, stderr=subprocess.STDOUT, timeout=960).returncode
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "rm", "-f", item["container_name"]], check=False)
            code = 124
    write(target / "exit.json", {"returncode": code})
    if code:
        raise SystemExit(code)
    r, _ = validate(root, case)
    result = {
        "passed": True,
        "mean_step_s": sum(r["step_times_s"][5:]) / 20,
        "cluster_tokens_per_second": r["cluster_tokens_per_second"],
        "peak_allocated_gib": r["peak_mem_allocated_gib"],
    }
    write(target / "validation.json", result)
    print(json.dumps(result))


def audit(root):
    plan = read(root / "plan.json")
    reference = None
    points = {}
    records = {}
    for case in plan["case_order"]:
        if not (root / case / "exit.json").exists():
            continue
        assert read(root / case / "exit.json")["returncode"] == 0
        r, rows = validate(root, case)
        if reference is None:
            reference = (r, rows)
        assert rows == reference[1]
        assert all(
            r[k] == reference[0][k]
            for k in ["batch_digests", "layout_digests", "tokens_per_step_list", "samples_per_step_list"]
        )
        points[case] = {
            "discarded_warmup": case.startswith("warmup"),
            "mean_step_s": sum(r["step_times_s"][5:]) / 20,
            "cluster_tokens_per_second": r["cluster_tokens_per_second"],
            "peak_allocated_gib": r["peak_mem_allocated_gib"],
            "losses": r["losses"],
            "grad_norms": r["grad_norms"],
        }
        records[case] = r
    pairs = {}
    for n in [1, 2, 3]:
        for a_role, b_role, label in [
            ("original", "full", "three_native_opts"),
            ("full", "off", "checkpoint_increment"),
            ("original", "off", "total_vs_original"),
        ]:
            a, b = f"round-{n}-{a_role}", f"round-{n}-{b_role}"
            if a in points and b in points:
                pairs[f"{n}/{label}"] = {
                    "throughput_ratio": points[b]["cluster_tokens_per_second"]
                    / points[a]["cluster_tokens_per_second"],
                    "max_loss_relative_delta": max(
                        abs(x - y) / max(abs(x), 1e-30) for x, y in zip(records[a]["losses"], records[b]["losses"])
                    ),
                    "max_gradnorm_relative_delta": max(
                        abs(x - y) / max(abs(x), 1e-30)
                        for x, y in zip(records[a]["grad_norms"], records[b]["grad_norms"])
                    ),
                }
    result = {
        "matched_inputs_normalizers": True,
        "complete": len(points) == 12,
        "points": points,
        "pairs": pairs,
        "quality_claim": False,
    }
    write(root / "audit.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "points"}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "run", "audit"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--case")
    a = p.parse_args()
    if a.action == "prepare":
        prepare(a.root)
    elif a.action == "run":
        run(a.root, a.case)
    else:
        audit(a.root)
