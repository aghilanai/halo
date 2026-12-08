"""Production fullGC/noGC comparison with native helper and actual aux-carrier coverage."""

import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path[:0] = ["/workspace", "/runs/four-gpu", "/runs/four-gpu/step-profile-9631"]
import torch
from ruamel.yaml import YAML
import row_recording
import production_observation as framework
from halo.models.moe import router_aux_gradient as aux

GC = True
ROLE = "full"
DATA_SHA = "63b99773239ca9a5fb177027fb8faea9c65c02ac439cb8991b29819c76a02a13"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(config, env):
    role = env.get("HALO_GC_CASE")
    if role not in ["original", "full", "off"]:
        raise ValueError("Explicit original/full/off arm required")
    gc = config.get("gradient_checkpointing")
    if gc != (role != "off"):
        raise ValueError("Checkpoint policy disagrees with arm")
    if role == "original" and "gptoss_expert_unpadding" in config:
        raise ValueError("Original source must omit new config key")
    if role != "original" and config.get("gptoss_expert_unpadding") is not True:
        raise ValueError("Current arms require native unpadding")
    if type(gc) is not bool:
        raise ValueError("Explicit checkpoint boolean required")
    expected = {
        "per_device_train_batch_size": 16,
        "gradient_accumulation_steps": 1,
        "max_steps": 25,
        "max_length": 1024,
        "expert_parallel_size": 1,
        "expert_tensor_parallel_size": 1,
        "fsdp_shard_ep1_experts": True,
        "use_grouped_gemm": True,
        "bf16": True,
        "lowp_precision": "bf16",
        "packing": False,
        "padding_free": False,
        "reset_sinks": False,
        "train_sinks": False,
        "use_peft": False,
        "use_liger_kernel": True,
        "moe_balancing": "aux_loss",
        "attn_implementation": "flash_attention_4",
        "average_tokens_across_devices": True,
        "seed": 42,
        "data_seed": 42,
    }
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("Pinned b16global64 native workload required")
    if config.get("gradient_checkpointing_kwargs") != ({"use_reentrant": True, "every_n_layers": 1} if gc else None):
        raise ValueError("Only fullGC or noGC admitted")
    if config.get("model_init_kwargs") != {"output_router_logits": True, "router_aux_loss_coef": 0.001}:
        raise ValueError("Live model-owned aux required")
    if (
        config.get("enable_torch_profiler", False)
        or config.get("eval_on_start", False)
        or str(config.get("eval_strategy", "no")) != "no"
    ):
        raise ValueError("No profiling/evaluation")
    if config.get("liger_kernel_config", {}).get("fused_linear_cross_entropy", False):
        raise ValueError("Ordinary CE only")
    if sha(config["dataset"]) != DATA_SHA:
        raise ValueError("Pinned4096 raw rows required")
    required = {
        "WORLD_SIZE": "4",
        "CUDA_VISIBLE_DEVICES": "0,1,2,3",
        "HALO_FUSED_GLU": "1",
        "HALO_FA4_PADDING_SCATTER": "0" if role == "original" else "1",
        "FLASH_ATTENTION_DETERMINISTIC": "0",
    }
    if any(env.get(k) != v for k, v in required.items()) or any(k.startswith("HALO_BENCH_") for k in env):
        raise ValueError("Allnative production flags, four ranks, no prototype toggles")
    return gc


class GCObservation(framework.Observation):
    def __init__(self, role):
        super().__init__(role)
        self.aux_calls = Counter()
        self.aux_steps = Counter()
        self.carriers = []
        self.sinks = []
        self.sink_before = []
        self.sinks_unchanged = False

    def sink_hashes(self):
        result = []
        for name, p in self.sinks:
            value = p.to_local() if hasattr(p, "to_local") else p
            result.append(
                {
                    "name": name,
                    "dtype": str(value.dtype),
                    "sha256": hashlib.sha256(
                        value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
                    ).hexdigest(),
                }
            )
        return result

    def bind(self, model):
        super().bind(model)
        self.carriers = [
            getattr(m, "_router_aux_gradient")
            for m in model.modules()
            if getattr(m, "_router_aux_gradient", None) is not None
        ]
        if len(self.carriers) != 1 or not isinstance(self.carriers[0], aux._RouterAuxGradient):
            raise RuntimeError("Production configure_moe_balancing did not install actual aux carrier")
        self.sinks = [(n, p) for n, p in model.named_parameters() if n.endswith("sinks")]
        if len(self.sinks) != 24 or any(p.requires_grad for _, p in self.sinks):
            raise RuntimeError("Expected24 frozen live sinks")
        self.sink_before = self.sink_hashes()

    def install(self):
        super().install()
        original_keep = aux._RouterAuxGradient.keep
        original_take = aux._RouterAuxGradient._take

        def count(keeper, name):
            if keeper not in self.carriers or self.current_step is None:
                raise RuntimeError("Aux capture outside expected model/step")
            self.aux_calls[name] += 1
            self.aux_steps[(self.current_step, name)] += 1

        def keep(keeper, record, router, gradient):
            count(keeper, "keep")
            return original_keep(keeper, record, router, gradient)

        def take(keeper, router):
            result = original_take(keeper, router)
            if result is not None:
                count(keeper, "take")
            return result

        self.patch(aux._RouterAuxGradient, "keep", keep)
        self.patch(aux._RouterAuxGradient, "_take", take)

    def restore(self):
        try:
            super().restore()
        finally:
            self.sinks_unchanged = self.sink_hashes() == self.sink_before

    def checks(self, steps):
        checks = super().checks(steps)
        operations = ["compute", "ffn", "padding"] + (
            ["unpadding_helper", "bias_helper", "scatter_helper"] if self.enabled else []
        )
        phases = ["grad_enabled", "no_grad"] if GC else ["grad_enabled"]
        checks["per_step_exact"] = dict(self.per_step) == {
            (s, op, phase): 24 for s in range(1, steps + 1) for op in operations for phase in phases
        }
        checks["calls_exact"] = dict(self.calls) == {op: 24 * steps * len(phases) for op in operations}
        checks["aux_carrier_present"] = len(self.carriers) == 1
        checks["aux_keep_take_actual"] = dict(self.aux_steps) == (
            {(s, k): 24 for s in range(1, steps + 1) for k in ["keep", "take"]} if GC else {}
        )
        checks["frozen_live_sinks_unchanged"] = self.sinks_unchanged and len(self.sink_before) == 24
        return checks

    def summary(self):
        return {
            **super().summary(),
            "gradient_checkpointing": GC,
            "aux_carriers": len(self.carriers),
            "aux_calls": dict(self.aux_calls),
            "aux_per_step": [
                {"step": s, "operation": op, "calls": n} for (s, op), n in sorted(self.aux_steps.items())
            ],
            "sinks": self.sink_before,
            "sinks_unchanged": self.sinks_unchanged,
        }


def main():
    global GC, ROLE
    config_path = Path(sys.argv[2])
    config = YAML(typ="safe").load(config_path.read_text())
    GC = validate(config, os.environ)
    ROLE = os.environ["HALO_GC_CASE"]
    out = Path(os.environ["REF_OUT"]).parent / f"checkpoint-rank{int(os.environ['RANK']):02d}.json"
    paths = [
        Path(__file__),
        Path(framework.__file__),
        Path(row_recording.__file__),
        Path(aux.__file__),
        Path("/workspace/halo/callbacks/balancing.py"),
        Path("/workspace/halo/entrypoints/script.py"),
    ]
    report = {
        "status": "failed",
        "role": ROLE,
        "gradient_checkpointing": GC,
        "config_sha256": sha(config_path),
        "source_sha256": {str(p): sha(p) for p in paths},
        "scope": "Production entrypoint unchanged; observes actual native helper and aux-carrier keep/take, no tensor reads inside measured step.",
    }
    factory = framework.Observation
    framework.Observation = GCObservation
    observation = framework.TrainingObservation("baseline" if ROLE == "original" else "candidate")
    try:
        observation.install()
        row_recording.main()
        checks = observation.observer.checks(25)
        report["checks"] = checks
        if not all(checks.values()):
            raise RuntimeError("Checkpoint production coverage failed")
        report["status"] = "completed"
    finally:
        observation.restore()
        framework.Observation = factory
        report["observation"] = observation.observer.summary() if observation.observer else None
        report["lifecycle"] = dict(observation.lifecycle)
        report["original_loss_shifts_labels"] = observation.guards
        out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
