"""The opt-in GPT-OSS SFT expert-padding scope, covering the inherited step's forward and backward."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch

from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.models.attention.selection import effective_attn_implementation
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.introspection.unwrapping import base_transformers_model, find_peft_model
from halo.models.moe.expert_padding import attended_expert_rows, bind_expert_padding
from halo.models.peft_adapters import has_adapter_layers


def supports_expert_padding(trainer, model, inputs: dict) -> bool:
    config = trainer.parallelism_config
    if any(getattr(config, axis) != 1 for axis in ("ep_size", "expert_tp_size", "tp_size", "cp_size", "pp_size")):
        return False
    if not config.fsdp_shard_ep1_experts or not config.use_grouped_gemm:
        return False
    if trainer.args.gradient_accumulation_steps != 1 or not trainer.args.bf16:
        return False
    if trainer.args.packing or trainer.args.padding_free:
        return False
    if trainer._pp_runner is not None or trainer._moe_balancing != "aux_loss" or not trainer._loss_shifts_labels:
        return False
    if trainer.compute_loss_func is not None or trainer.label_smoother is not None:
        return False
    if any(key in inputs for key in (TREE_ATTENTION_KEY, "shift_labels", "cu_seq_lens_q", "seq_lengths")):
        return False
    if find_peft_model(model) is not None or has_adapter_layers(model):
        return False
    model_config = base_transformers_model(model).config
    if getattr(model_config, "attention_dropout", 0) != 0 or any(
        isinstance(module, torch.nn.modules.dropout._DropoutNd) and module.p != 0 for module in model.modules()
    ):
        return False
    return model_config.model_type == "gpt_oss" and effective_attn_implementation(model_config) == "flash_attention_4"


@contextmanager
def sft_expert_padding_scope(trainer, model, inputs: dict) -> Iterator[None]:
    """Arm only supported SFT inputs; other model calls and unsupported configurations retain their original path."""
    layers = trainer._ep_layers()
    if not layers or not all(isinstance(layer, EPGptOssMoELayer) for layer in layers):
        yield
        return
    if not trainer._gptoss_expert_unpadding:
        if any(hasattr(layer, "_expert_padding_rows") for layer in layers):
            raise RuntimeError("Expert padding requires non-overlapping training steps on each model")
        yield
        return
    supported = supports_expert_padding(trainer, model, inputs)
    rows = attended_expert_rows(inputs) if supported else None
    # Even a disabled nested call must not borrow the outer call's row selection.
    with bind_expert_padding(layers, rows):
        yield
