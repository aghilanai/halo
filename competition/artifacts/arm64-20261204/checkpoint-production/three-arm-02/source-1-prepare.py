"""Prepare identical b16 data/objective configs differing only in checkpoint policy."""

import json
import os
import sys
from pathlib import Path
import torch
from ruamel.yaml import YAML
from training import validate

root = Path(sys.argv[1])
original = YAML(typ="safe").load(Path("/runs/four-gpu/configs/b16-combined-full.yaml").read_text())
cases = ["warmup-" + r for r in ["original", "full", "off"]] + [
    f"round-{i}-{r}"
    for i, order in enumerate(
        [["original", "full", "off"], ["off", "full", "original"], ["full", "original", "off"]], 1
    )
    for r in order
]
env = {
    "WORLD_SIZE": "4",
    "CUDA_VISIBLE_DEVICES": "0,1,2,3",
    "HALO_FUSED_GLU": "1",
    "HALO_FA4_PADDING_SCATTER": "1",
    "FLASH_ATTENTION_DETERMINISTIC": "0",
}
values = {}
for case in cases:
    target = root / case
    target.mkdir()
    cfg = dict(original)
    role = case.rsplit("-", 1)[-1]
    cfg["gradient_checkpointing"] = role != "off"
    if role == "original":
        cfg.pop("gptoss_expert_unpadding")
    env.update(HALO_GC_CASE=role, HALO_FA4_PADDING_SCATTER="0" if role == "original" else "1")
    if not cfg["gradient_checkpointing"]:
        cfg.pop("gradient_checkpointing_kwargs")
    cfg["output_dir"] = str(target / "output")
    validate(cfg, env)
    with (target / "config.yaml").open("w") as handle:
        YAML().dump(cfg, handle)
    values[case] = cfg
for case, cfg in values.items():
    omitted = {"output_dir", "gradient_checkpointing", "gradient_checkpointing_kwargs", "gptoss_expert_unpadding"}
    assert {k: v for k, v in cfg.items() if k not in omitted} == {
        k: v for k, v in original.items() if k not in omitted
    }
assert not torch.cuda.is_initialized()
(root / "preparation.json").write_text(
    json.dumps(
        {
            "passed": True,
            "cases": cases,
            "only_changes": [
                "output_dir",
                "gradient_checkpointing",
                "gradient_checkpointing_kwargs",
                "gptoss_expert_unpadding(original omitted)",
            ],
            "cuda_initialized": False,
            "global_batch": 64,
            "microbatch": 16,
            "steps": 25,
        },
        indent=2,
    )
    + "\n"
)
