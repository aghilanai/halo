"""Read-only final GPT-OSS submission audit; run in the pinned Halo image.

Requires the latest template, copied raw comparison tree, and finished manifest.
Network/publication identity and secret scanning remain separate checks.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tarfile
from urllib.parse import unquote

import yaml

BASE = "37fee13fca39a47b7ee4d3b357ec468f66b514ff"
MEASURED = "d1099a05fbbdb2fff704645a3eeed76978b12589"
TEMPLATE_SHA = "97b0fac80410dac4aa63e314fd2c485a48e465e94c89e629bd668a3467c733e9"
ROW = "gpt-oss-20b-sft-par-ep1"
MODEL = "unsloth/gpt-oss-20b-BF16"
REVISION = "cc89b3e7fd423253264883a80a4fa5abc619649f"
CONFIG = f"scripts/benchmarks/reference/configs/{ROW}.yaml"
COMMAND = (
    "env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
    "HALO_GPTOSS_EXPERT_UNPADDING=1 HALO_FA4_PADDING_SCATTER=1 HALO_FUSED_GLU=1 "
    f"python scripts/benchmarks/reference/compare.py measure {ROW} --point 2048x32"
)
LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768)
RUNTIME_PATHS = (
    "halo", "scripts/training", "scripts/benchmarks/reference", "tests/common",
    "jinja-templates", "pyproject.toml", "uv.lock", "Dockerfile",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("/workspace"))
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, help="Comparison tree containing point/base-N and head-N directories")
    parser.add_argument("--archive-index", type=Path, help="Committed JSON binding extracted raw files to one or more committed tar archives")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    result_path = args.result.resolve()
    raw_root = (args.raw_root or result_path.parent).resolve()
    checks, details = {}, {}

    def check(name, condition, detail=None):
        checks[name] = bool(condition)
        if detail is not None:
            details[name] = detail

    def git(*arguments):
        return subprocess.check_output(["git", "-C", str(repo), *arguments])

    def schema(actual, template, path="manifest"):
        if path == "manifest.extra":
            check(path, isinstance(actual, dict) and all(isinstance(v, str) for v in actual.values()))
        elif template is None:
            integer = path in ("manifest.result.repeats", "manifest.result.seed")
            numeric = type(actual) is int if integer else type(actual) in (int, float)
            check(path, numeric and math.isfinite(actual))
        elif isinstance(template, dict):
            check(path + ".keys", isinstance(actual, dict) and set(actual) == set(template))
            if isinstance(actual, dict):
                for key in set(actual) & set(template):
                    schema(actual[key], template[key], path + "." + key)
        else:
            check(path + ".type", type(actual) is type(template))

    try:
        template_bytes = args.template.read_bytes()
        check("template_pin", hashlib.sha256(template_bytes).hexdigest() == TEMPLATE_SHA)
        manifest_text = (repo / "competition/submission.yaml").read_text()
        manifest = yaml.safe_load(manifest_text)
        template = yaml.safe_load(template_bytes)
        schema(manifest, template)
        # Reject duplicate keys; safe_load alone silently accepts them.
        def inspect_node(node, path="manifest"):
            if isinstance(node, yaml.MappingNode):
                names = [key.value for key, _ in node.value]
                check(path + ".unique_keys", len(names) == len(set(names)))
                for key, value in node.value:
                    if path == "manifest.extra":
                        check(path + ".quoted." + key.value, value.tag.endswith(":str") and value.style in ("'", '"'))
                    inspect_node(value, path + "." + key.value)
            elif isinstance(node, yaml.SequenceNode):
                for index, value in enumerate(node.value):
                    inspect_node(value, path + f"[{index}]")
        inspect_node(yaml.compose(manifest_text))
        check("final_review", manifest["final_review"] is True)
        check("track", manifest["track"] == "opt-gpt-oss")
        check("base", manifest["base_commit"] == BASE)
        check("model", manifest["extra"].get("model") == MODEL)
        check("revision", manifest["extra"].get("model_revision") == REVISION)
        check("reference_row", manifest["extra"].get("reference_row") == ROW)
        check("command", manifest["run"]["command"] == COMMAND)
        check("allocator_disclosed", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" in manifest["extra"].get("launch_environment", ""))
        check("config", manifest["run"]["config"] == CONFIG)
        check("hardware", manifest["run"]["hardware"] == "B200" and manifest["run"]["gpus"] == 8)
        check("minutes", type(manifest["run"]["minutes"]) in (int, float) and 0 < manifest["run"]["minutes"] <= 30)
        check("category", manifest["optimization"]["category"] == "sft-step-time")
        check("dataset", manifest["optimization"]["dataset"] == "HuggingFaceH4/ultrachat_200k")
        check("dataset_explanation", bool(manifest["optimization"]["subset"] and manifest["optimization"]["dataset_reason"]))
        check("public_writeup_url", manifest["writeup"].startswith(("https://huggingface.co/spaces/", "https://")) and len(manifest["writeup"]) > 12)
        check("modal_entry", "modal" in manifest["partner_tracks"] and bool(manifest["partner"]["used"]))
        check("description", bool(manifest["title"] and manifest["description"] and manifest["builds_on"] and manifest["agents"]))
        for name in ("WRITEUP.md", "SUBMISSION.md"):
            path = repo / "competition" / name
            text = path.read_text()
            check("document_nonempty/" + name, bool(text.strip()))
            for link in re.findall(r"\]\(([^)]+)\)", text):
                target = unquote(link.strip("<>").split("#", 1)[0])
                if target and "://" not in target and not target.startswith("mailto:"):
                    check("local_link/" + name + "/" + target, (path.parent / target).exists())
        writeup = (repo / "competition/WRITEUP.md").read_text()
        check("writeup_disclosures", "Platforms used" in writeup and "Team lead:" in writeup and "Modal" in writeup)
        check("runtime_unchanged", not git("diff", MEASURED, "HEAD", "--", *RUNTIME_PATHS).strip())
        check("working_tree_clean", not git("status", "--porcelain").strip())
        details["publication_head"] = git("rev-parse", "HEAD").decode().strip()
        # Imported from this checkout only: never substitute a newer judge.
        sys.path.insert(0, str(repo))
        from scripts.benchmarks.reference import judging
        from scripts.benchmarks.reference.rows import Point, load_rows
        check("judge_owner", Path(judging.__file__).resolve().is_relative_to(repo))
        result = json.loads(result_path.read_text())
        if (raw_root / "result.json").is_file():
            check("archived_report_identity", json.loads((raw_root / "result.json").read_text()) == result)
        row = load_rows()[ROW]
        check("recorded_identity", result["base_commit"] == BASE and result["head_commit"] == MEASURED)
        check("recorded_model", result["model"] == {"id": MODEL, "revision": REVISION})
        check("recorded_protocol", result["row"] == ROW and result["steps"] == 25 and result["seed"] == 42 and result["repeats"] >= 3)
        check("recorded_hardware", result["world_size"] == 8 and "B200" in result["gpu_name"])
        expected = {f"{length}x{batch}" for length in LENGTHS for batch in (1, "max")}
        keys = [point["key"] for point in result["row_points"]]
        check("full_matrix", len(keys) == 12 and set(keys) == expected and result["points_complete"] is True and not result["points_missing"] and not result["points_outside_row"])
        check("immutable_run", not result["head_changed_during_run"] and not result["kit_modified"])
        check("stock_report_gate", not judging.result_block_problems(result), judging.result_block_problems(result))
        check("stock_verdict", result["verdict"]["pass"] is True and not result["verdict"]["failed"])
        emitted = yaml.safe_load(judging.build_result_block(result))["result"]
        check("manifest_result_equals_stock", manifest["result"] == emitted)
        for name, digests in result["kit"].items():
            actual = hashlib.sha256((repo / name).read_bytes()).hexdigest()
            baseline = hashlib.sha256(git("show", f"{BASE}:{name}")).hexdigest()
            check("kit/" + name, actual == baseline == digests["base"] == digests["head"])
        recomputed = []
        for point in result["points"]:
            arms = {}
            for side in ("base", "head"):
                recordings = []
                for repeat in range(1, result["repeats"] + 1):
                    launch = raw_root / point["key"] / f"{side}-{repeat}"
                    label = f"{point['key']}/{side}-{repeat}"
                    for filename in ("launch.json", "launch.log", "config.yaml"):
                        check("raw/" + label + "/" + filename, (launch / filename).is_file())
                    record = json.loads((launch / "launch.json").read_text())
                    check("outcome/" + label, record["outcome"] in ("fits", "does not fit"))
                    if record["outcome"] == "fits":
                        recording = json.loads((launch / "recording.json").read_text())
                        check("steps/" + label, recording["num_steps"] == 25 and recording["world_size"] == 8 and recording["data_parallel_size"] == 8 and recording["measured_from_step"] == 6)
                        check("commit/" + label, recording["halo_commit"] == (MEASURED if side == "head" else None))
                        check("config_hash/" + label, recording["config_sha256"] == hashlib.sha256((launch / "config.yaml").read_bytes()).hexdigest())
                        wall = sum(recording["step_times_s"][5:])
                        rate = sum(recording["tokens_per_step_list"][5:]) / wall / 8
                        check("rate/" + label, math.isclose(rate, recording["tokens_per_second_per_gpu"], rel_tol=1e-12, abs_tol=0))
                        original_dir = point[f"{side}_launches"][repeat - 1]["dir"]
                        check("original_dir/" + label, str(original_dir).endswith("/" + label))
                        # Paths are relocated during archival. Restore only the recorded
                        # path for byte-for-byte stock verdict comparison, not any metric.
                        recording["launch_dir"] = original_dir
                        recordings.append(recording)
                    else:
                        recordings.append(None)
                arms[side] = recordings
            seq, batch = point["key"].split("x")
            fresh = judging.judge_point(Point(int(seq), int(batch)), arms["base"], arms["head"], row["checks"], row["unit"])
            check("raw_rejudge/" + point["key"], fresh == point)
            recomputed.append(fresh)
        check("raw_row_rejudge", judging.judge_row(recomputed) == result["verdict"])
        tracked = set(git("ls-files", "-z").decode().split("\0"))
        artifact_roots = [(repo / value).resolve() for value in manifest["artifacts"]]
        if args.archive_index:
            index_path = args.archive_index.resolve()
            index_rel = index_path.relative_to(repo).as_posix()
            check("archive_index_tracked", index_rel in tracked)
            check("archive_index_declared", any(index_path.is_relative_to(path) for path in artifact_roots))
            index = json.loads(index_path.read_text())
            archive_paths = [item["path"] for item in index["archives"]]
            raw_paths = [item["path"] for item in index["files"]]
            check("archive_index_unique", len(archive_paths) == len(set(archive_paths)) and len(raw_paths) == len(set(raw_paths)))
            check("archive_index_nonempty", bool(archive_paths) and bool(raw_paths))
            actual_raw = {path.relative_to(raw_root).as_posix() for path in raw_root.rglob("*") if path.is_file()}
            check("extracted_exact_file_set", actual_raw == set(raw_paths))
            members = {}
            for item in index["files"]:
                file = (raw_root / item["path"]).resolve()
                check("extracted_safe/" + item["path"], file.is_relative_to(raw_root) and not (raw_root / item["path"]).is_symlink())
                data = file.read_bytes()
                check("extracted_hash/" + item["path"], len(data) == item["bytes"] and hashlib.sha256(data).hexdigest() == item["sha256"])
                key = (item["archive"], item["member"])
                check("archive_member_unique/" + item["path"], key not in members and item["archive"] in archive_paths)
                members[key] = item
            for archive in index["archives"]:
                relative = archive["path"]
                path = (repo / relative).resolve()
                check("archive_tracked/" + relative, path.is_relative_to(repo) and relative in tracked)
                check("archive_declared/" + relative, any(path.is_relative_to(root) for root in artifact_roots))
                check("archive_sha256/" + relative, hashlib.sha256(path.read_bytes()).hexdigest() == archive["sha256"])
                observed = set()
                with tarfile.open(path, "r:*") as container:
                    for member in container:
                        if member.isdir():
                            continue
                        key = (relative, member.name)
                        check("archive_member_safe/" + relative + "/" + member.name, member.isfile() and key in members and member.name not in observed)
                        if not member.isfile() or key not in members:
                            continue
                        expected_member = members[key]
                        handle = container.extractfile(member)
                        digest = hashlib.file_digest(handle, "sha256").hexdigest()
                        check("archive_member_hash/" + relative + "/" + member.name, member.size == expected_member["bytes"] and digest == expected_member["sha256"])
                        observed.add(member.name)
                check("archive_exact_member_set/" + relative, observed == {name for name_archive, name in members if name_archive == relative})
            details["archive_index_sha256"] = hashlib.sha256(index_path.read_bytes()).hexdigest()
        else:
            check("raw_artifacts_declared", any(raw_root.is_relative_to(path) for path in artifact_roots))
        for path in artifact_roots:
            check("artifact_exists/" + str(path), path.exists() and path.is_relative_to(repo))
            for file in path.rglob("*") if path.is_dir() else [path]:
                if file.is_file():
                    rel = file.relative_to(repo).as_posix()
                    check("artifact_tracked/" + rel, rel in tracked)
                    check("artifact_size/" + rel, file.stat().st_size <= 10_000_000)
        for entry in manifest["trajectories"]:
            check("trajectory/" + entry, entry.startswith("https://huggingface.co/") or (entry in tracked and (repo / entry).is_file()))
        # Unique newly introduced blobs include versions deleted in later commits.
        object_ids = [line.split()[0] for line in git("rev-list", "--objects", f"{BASE}..HEAD").decode().splitlines()]
        output = subprocess.check_output(["git", "-C", str(repo), "cat-file", "--batch-check=%(objecttype) %(objectsize)"], input=("\n".join(object_ids) + "\n").encode()).decode()
        sizes = [int(size) for line in output.splitlines() for kind, size in [line.split()] if kind == "blob"]
        check("history_total_under_100MB", sum(sizes) < 100_000_000, sum(sizes))
        check("history_each_under_10MB", all(size <= 10_000_000 for size in sizes), max(sizes, default=0))
        modes = git("diff", "--raw", BASE, "HEAD").decode().splitlines()
        check("no_new_symlinks_submodules", all(line.split()[1] not in ("120000", "160000") for line in modes))
        details["result_sha256"] = hashlib.sha256(result_path.read_bytes()).hexdigest()
        details["gain"] = result["verdict"]["gain"]
    except Exception as error:
        check("audit_completed", False, f"{type(error).__name__}: {error}")
    report = {"passed": bool(checks) and all(checks.values()), "checks": checks, "failed": [name for name, passed in checks.items() if not passed], "details": details, "scope": "Local schema, stock raw rejudging, source identity and committed artifact coverage. Network URLs, public HEAD, billing and secret scan verified separately."}
    if args.output.resolve().is_relative_to(repo):
        raise ValueError("Audit output must be outside the submission checkout")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"passed": report["passed"], "checks": len(checks), "failed": report["failed"]}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
