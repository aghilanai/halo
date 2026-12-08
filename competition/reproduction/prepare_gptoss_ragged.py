"""Stage the pinned public ragged workload and common base/candidate config."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from datasets import load_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/submission"))
    args = parser.parse_args()
    root = args.root.resolve()
    data = root / "gptoss-ragged" / "ultrachat-first-4096.jsonl"
    data.parent.mkdir(parents=True, exist_ok=True)
    expected = "63b99773239ca9a5fb177027fb8faea9c65c02ac439cb8991b29819c76a02a13"
    if not data.exists():
        source = load_dataset(
            "HuggingFaceH4/ultrachat_200k",
            revision="8049631c405ae6576f93f445c6b8166f76f5505a",
            split="train_sft",
            streaming=True,
        )
        temporary = data.with_suffix(".jsonl.tmp")
        with temporary.open("x", encoding="utf-8") as handle:
            for row in source.take(4096):
                handle.write(json.dumps({"messages": row["messages"]}, ensure_ascii=False) + "\n")
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
            raise ValueError("Downloaded rows do not match the measured dataset; temporary file retained")
        temporary.replace(data)
    if hashlib.sha256(data.read_bytes()).hexdigest() != expected:
        raise ValueError("Existing dataset does not match the measured dataset; file left unchanged")
    config = Path(__file__).with_name("gptoss-ragged-fullgc.yaml").read_text()
    config = config.replace("/submission/", root.as_posix() + "/")
    target = root / "gptoss-ragged-fullgc.yaml"
    if target.exists() and target.read_text() != config:
        raise ValueError("Existing config differs from the prepared workload; choose a fresh root")
    target.write_text(config)
    sys.stdout.write(json.dumps({"dataset": str(data), "sha256": expected, "config": str(target)}) + "\n")


if __name__ == "__main__":
    main()
