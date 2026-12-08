"""Frozen total-combined V2 observation, extended only to admit b64 profiling."""

import hashlib
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/runs/four-gpu")
sys.path.insert(0, "/workspace")
import torch
from transformers import modeling_flash_attention_utils as flash
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssAttention
from halo.distributed.expert_parallel.families import gpt_oss
from halo.trainers.sft import DistributedSFTTrainer

LAYER = gpt_oss.EPGptOssMoELayer
NATIVE_HASHES = {
    "halo/kernels/attention_padding.py": "7b69124da5b19e95d8baae9b79228890960806d2063a8d73a08c60145d3249f2",
    "halo/models/attention/padding.py": "07ca8a59e85f2be63de8ca0d1ca97c1342282e226749e7b36a6776157d6a2a19",
    "halo/model_loading/parallel/loader.py": "e1151e788d6783821ed94bffe579bd773c6ee7e4bfd91f6d106b28a180e0f0c8",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Observation:
    """Common original calls plus actual candidate helpers; no tensor copies or dispatch overrides."""

    def __init__(self, role):
        self.role = role
        self.enabled = role == "candidate"
        self.calls, self.phases, self.per_step, self.shapes = (
            Counter(),
            Counter(),
            Counter(),
            Counter(),
        )
        self.layers = set()
        self.current_step = None
        self.warmup_depth = 0
        self.warmup_calls, self.warmup_phases, self.warmup_steps = (
            Counter(),
            Counter(),
            Counter(),
        )
        self.step_caches = []
        self.patches = []
        self.native = self.kernel = self.bias_kernel = None
        self.bias_cache_before = None
        self.ready_count = self.cache_before = self.device = None
        self.owner_code = flash._flash_attention_forward.__code__
        self.alias_before = None
        self.pad_wrapper = None
        if self.enabled:
            from halo.models.attention import padding
            from halo.kernels import attention_padding, gptoss_bias_glu

            self.native, self.kernel, self.bias_kernel = (
                padding,
                attention_padding,
                gptoss_bias_glu,
            )
            for rel, digest in NATIVE_HASHES.items():
                if sha(Path("/workspace") / rel) != digest:
                    raise RuntimeError(f"Candidate source pin mismatch: {rel}")
            if not hasattr(LAYER, "_compute_experts_without_padding") or not hasattr(
                gpt_oss, "fused_gptoss_bias_glu"
            ):
                raise RuntimeError("Candidate production helpers missing")
        elif any(
            hasattr(LAYER, name)
            for name in ("_compute_experts_without_padding", "_can_fuse_expert_bias")
        ) or hasattr(gpt_oss, "fused_gptoss_bias_glu"):
            raise RuntimeError(
                "Baseline must be original source, not disabled current source"
            )

    def bind(self, model):
        owners = [m for m in model.modules() if type(m) is GptOssAttention]
        experts = [m for m in model.modules() if isinstance(m, LAYER)]
        if (
            len(owners) != 24
            or len(experts) != 24
            or any(
                (m.config.num_attention_heads, m.head_dim) != (64, 64) for m in owners
            )
        ):
            raise RuntimeError("Expected24 native GPTOSS20B attention/expert owners")
        if self.enabled:
            self.ready_count = sum(m in self.native.ready_owners for m in owners)
            if self.ready_count != 24:
                raise RuntimeError(
                    "Natural loader did not ready all24 attention owners"
                )
            self.device = owners[0].q_proj.weight.device.index
            self.cache_before = self.cache_entries()
            self.bias_cache_before = self.bias_cache_entries()
            if not self.cache_before:
                raise RuntimeError("Natural loader did not warm scatter")
        else:
            self.ready_count = 0

    def cache_entries(self):
        if self.kernel is None or self.device is None:
            return None
        return len(self.kernel._scatter_words.device_caches[self.device][0])

    def bias_cache_entries(self):
        if self.bias_kernel is None or self.device is None:
            return None
        return len(self.bias_kernel._bias_glu_fwd.device_caches[self.device][0])

    def count(self, name):
        if self.current_step is None:
            self.calls["outside_step"] += 1
            raise RuntimeError("Observed training operation outside step")
        phase = "grad_enabled" if torch.is_grad_enabled() else "no_grad"
        if self.warmup_depth:
            self.warmup_calls[name] += 1
            self.warmup_phases[(name, phase)] += 1
            self.warmup_steps[(self.current_step, name, phase)] += 1
        else:
            self.calls[name] += 1
            self.phases[(name, phase)] += 1
            self.per_step[(self.current_step, name, phase)] += 1

    def patch(self, owner, name, replacement):
        original = getattr(owner, name)
        owned = name in vars(owner)
        self.patches.append((owner, name, original, owned, replacement))
        setattr(owner, name, replacement)

    def counted(self, name, original):
        def call(*args, **kwargs):
            self.count(name)
            return original(*args, **kwargs)

        return call

    def install(self):
        if self.patches:
            raise RuntimeError("Observer already installed")
        original_warm = LAYER._warm_expert_gemm

        def warm(layer, *args, **kwargs):
            self.warmup_depth += 1
            try:
                self.count("expert_warmup")
                return original_warm(layer, *args, **kwargs)
            finally:
                self.warmup_depth -= 1

        self.patch(LAYER, "_warm_expert_gemm", warm)
        if self.enabled:
            for owner, name, counter in (
                (LAYER, "_compute_experts_without_padding", "unpadding_helper"),
                (gpt_oss, "fused_gptoss_bias_glu", "bias_helper"),
                (self.kernel, "pad_mask_rows", "scatter_helper"),
                (self.bias_kernel, "_unfused", "bias_fallback"),
            ):
                self.patch(owner, name, self.counted(counter, getattr(owner, name)))
        for method, counter, helper in (
            ("_compute_experts", "compute", "unpadding_helper"),
            ("_grouped_expert_ffn", "ffn", "bias_helper"),
        ):
            original = getattr(LAYER, method)

            def operation(
                layer,
                *args,
                _original=original,
                _counter=counter,
                _helper=helper,
                **kwargs,
            ):
                self.count(_counter)
                if not self.warmup_depth:
                    self.layers.add(id(layer))
                before = self.calls[_helper]
                result = _original(layer, *args, **kwargs)
                if not self.warmup_depth and self.calls[_helper] - before != int(
                    self.enabled
                ):
                    raise RuntimeError(f"Unexpected actual {_helper} count")
                return result

            self.patch(LAYER, method, operation)
        original = flash._pad_input

        def pad(hidden, indices, batch, seqlen):
            if (
                sys._getframe(1).f_code is not self.owner_code
                or getattr(flash, "_loaded_implementation", None) != "flash_attention_4"
            ):
                self.calls["unrelated_padding"] += 1
                return original(hidden, indices, batch, seqlen)
            self.count("padding")
            if (
                tuple(hidden.shape[1:]) != (64, 64)
                or hidden.dtype != torch.bfloat16
                or batch not in (16, 64)
            ):
                raise RuntimeError("Unexpected attention padding geometry")
            self.shapes[(hidden.shape[0], batch, seqlen)] += 1
            before = self.calls["scatter_helper"]
            result = original(hidden, indices, batch, seqlen)
            if self.calls["scatter_helper"] - before != int(self.enabled):
                raise RuntimeError("Unexpected actual scatter helper count")
            return result

        self.pad_wrapper = pad
        self.patch(flash, "_pad_input", pad)
        # Backend cache may already be initialized or lazily take our observed helper later.
        self.alias_before = getattr(flash, "_pad_fn", None)
        if self.alias_before is original:
            flash._pad_fn = pad
        self.original_pad = original

    def restore(self):
        if (
            self.pad_wrapper is not None
            and getattr(flash, "_pad_fn", None) is self.pad_wrapper
        ):
            flash._pad_fn = self.original_pad
        while self.patches:
            owner, name, original, owned, replacement = self.patches.pop()
            if getattr(owner, name) is not replacement:
                raise RuntimeError(f"Observer ownership changed: {name}")
            if owned:
                setattr(owner, name, original)
            else:
                delattr(owner, name)

    def summary(self):
        return {
            "role": self.role,
            "calls": dict(self.calls),
            "layers_seen": len(self.layers),
            "phases": [
                {"operation": op, "phase": p, "calls": c}
                for (op, p), c in sorted(self.phases.items())
            ],
            "per_step": [
                {"step": s, "operation": op, "phase": p, "calls": c}
                for (s, op, p), c in sorted(self.per_step.items())
            ],
            "padding_shapes": [
                {"compact_rows": n, "batch": b, "seqlen": s, "calls": c}
                for (n, b, s), c in sorted(self.shapes.items())
            ],
            "warmup_calls": dict(self.warmup_calls),
            "warmup_phases": [
                {"operation": op, "phase": p, "calls": c}
                for (op, p), c in sorted(self.warmup_phases.items())
            ],
            "warmup_per_step": [
                {"step": s, "operation": op, "phase": p, "calls": c}
                for (s, op, p), c in sorted(self.warmup_steps.items())
            ],
            "step_caches": self.step_caches,
            "ready_owners_after_loader": self.ready_count,
            "scatter_cache_before": self.cache_before,
            "scatter_cache_after": self.cache_entries(),
            "bias_cache_before": self.bias_cache_before,
            "bias_cache_after": self.bias_cache_entries(),
            "installed": bool(self.patches),
            "step_cleared": self.current_step is None,
            "native_context_cleared": self.native is None
            or self.native.active_padding.get() is None,
        }

    def checks(self, steps):
        operations = ["compute", "ffn", "padding"] + (
            ["unpadding_helper", "bias_helper", "scatter_helper"]
            if self.enabled
            else []
        )
        expected = {
            (s, op, p): 24
            for s in range(1, steps + 1)
            for op in operations
            for p in ["grad_enabled", "no_grad"]
        }
        expected_warm = {
            (1, "expert_warmup", "grad_enabled"): 24,
            (1, "ffn", "grad_enabled"): 48,
        }
        if self.enabled:
            expected_warm.update(
                {
                    (1, "bias_helper", "grad_enabled"): 72,
                    (1, "bias_helper", "no_grad"): 24,
                }
            )
        return {
            "per_step_exact": dict(self.per_step) == expected,
            "calls_exact": dict(self.calls) == {op: 48 * steps for op in operations},
            "layers24": len(self.layers) == 24,
            "ready24_or_absent": self.ready_count == (24 if self.enabled else 0),
            "cache_stable_or_absent": self.cache_before == self.cache_entries()
            and (not self.enabled or bool(self.cache_before)),
            "bias_cache_warm_by_step5_and_stable": len(self.step_caches) == steps
            and (
                not self.enabled
                or (
                    bool(self.step_caches[4]["bias"])
                    and all(
                        c["bias"] == self.step_caches[4]["bias"]
                        for c in self.step_caches[4:]
                    )
                )
            ),
            "natural_warmup_exact": dict(self.warmup_steps) == expected_warm,
            "warmup_only_in_excluded_steps": all(
                s <= 5 for s, _, _ in self.warmup_steps
            ),
            "scope_restored": not self.patches
            and not self.warmup_depth
            and self.current_step is None
            and (self.native is None or self.native.active_padding.get() is None),
        }


class TrainingObservation:
    def __init__(self, role, cls=DistributedSFTTrainer):
        self.role, self.cls = role, cls
        self.observer = None
        self.lifecycle = Counter()
        self.guards = []
        self.installed = False
        self.step_installed = False

    def install(self):
        if self.installed:
            raise RuntimeError("Trainer observer already installed")
        self.original_train = self.cls.train
        self.had_train = "train" in vars(self.cls)

        def train(trainer, *args, **kwargs):
            self.lifecycle["train_entries"] += 1
            if (
                self.lifecycle["train_entries"] != 1
                or trainer._loss_shifts_labels is not True
            ):
                raise RuntimeError(
                    "Expected one train entry with unchanged causal guard"
                )
            self.guards.append(True)
            self.observer = Observation(self.role)
            self.observer.bind(trainer.model)
            # reference.main installs its mixin recorder AFTER this train hook is installed.
            # Resolve the step only now, preserving both inherited baseline recording and
            # the candidate's owned override that calls the recorded mixin through super().
            self.original_step = self.cls.training_step
            self.had_step = "training_step" in vars(self.cls)
            self.cls.training_step = self.step
            self.step_installed = True
            try:
                self.observer.install()
                self.lifecycle["installs"] += 1
                result = self.original_train(trainer, *args, **kwargs)
                self.lifecycle["completed"] += 1
                return result
            finally:
                try:
                    self.restore_step()
                finally:
                    self.observer.restore()
                    self.lifecycle["restores"] += 1

        def step(trainer, model, inputs, num_items_in_batch=None):
            obs = self.observer
            if (
                obs is None
                or obs.current_step is not None
                or trainer._loss_shifts_labels is not True
            ):
                raise RuntimeError("Invalid observed step/causal guard")
            obs.current_step = int(trainer.state.global_step) + 1
            try:
                return self.original_step(trainer, model, inputs, num_items_in_batch)
            finally:
                obs.step_caches.append(
                    {
                        "step": obs.current_step,
                        "bias": obs.bias_cache_entries(),
                        "scatter": obs.cache_entries(),
                    }
                )
                obs.current_step = None

        self.train, self.step = train, step
        self.cls.train = train
        self.installed = True

    def restore_step(self):
        if not self.step_installed:
            return
        if self.cls.training_step is not self.step:
            raise RuntimeError("Trainer step observer ownership changed")
        if self.had_step:
            self.cls.training_step = self.original_step
        else:
            delattr(self.cls, "training_step")
        self.step_installed = False

    def restore(self):
        if not self.installed:
            return
        self.restore_step()
        if self.cls.train is not self.train:
            raise RuntimeError("Trainer train observer ownership changed")
        if self.had_train:
            self.cls.train = self.original_train
        else:
            delattr(self.cls, "train")
        self.installed = False
