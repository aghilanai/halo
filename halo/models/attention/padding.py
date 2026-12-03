"""GPT-OSS FA4 mask-padding ownership and load-time readiness for exact-word scatter."""

from __future__ import annotations

import functools
import logging
import weakref
from contextvars import ContextVar
from dataclasses import dataclass

import torch
from transformers import modeling_flash_attention_utils as flash_utils
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssAttention

from halo.env import env_flag
from halo.kernels import attention_padding
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_ROW_SHAPE = (64, 64)
_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
_MARKER = "_halo_mask_padding"


@dataclass(frozen=True)
class PaddingSignature:
    """Transient warmed device and geometry; the model reference does not keep an owner alive."""

    device: torch.device
    model: weakref.ReferenceType
    dtype: torch.dtype = torch.bfloat16
    row_shape: tuple[int, int] = _ROW_SHAPE


ready_owners: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
active_padding: ContextVar[PaddingSignature | None] = ContextVar("halo_attention_padding", default=None)
original_pad_input = flash_utils._pad_input
_original_attention_forward = GptOssAttention.forward


def _has_native_projections(owner: GptOssAttention) -> bool:
    return all(
        type(projection := getattr(owner, name)) is torch.nn.Linear
        and getattr(projection.forward, "__func__", None) is torch.nn.Linear.forward
        for name in _PROJECTIONS
    )


def _dispatch_signature(owner: GptOssAttention) -> PaddingSignature | None:
    signature = ready_owners.get(owner)
    if signature is None or not owner.training or owner.config._attn_implementation != "flash_attention_4":
        return None
    model = signature.model()
    # PEFT is injected after model load, including adapters that leave attention's projections untouched.
    if model is None or getattr(model, "peft_config", None) or not _has_native_projections(owner):
        return None
    if owner.q_proj.weight.device != signature.device or owner.q_proj.weight.dtype != signature.dtype:
        return None
    return signature


def _pad_input(hidden_states, indices, batch, seqlen):
    signature = active_padding.get()
    if (
        signature is not None
        and getattr(flash_utils, "_loaded_implementation", None) == "flash_attention_4"
        and hidden_states.is_cuda
        and hidden_states.device == signature.device
        and hidden_states.dtype == signature.dtype
        and tuple(hidden_states.shape[1:]) == signature.row_shape
        and attention_padding.supports_mask_rows(hidden_states, indices, batch, seqlen)
    ):
        return attention_padding.pad_mask_rows(hidden_states, indices, batch, seqlen)
    return original_pad_input(hidden_states, indices, batch, seqlen)


@functools.wraps(_original_attention_forward)
def _attention_forward(self, *args, **kwargs):
    # An ineligible nested owner shadows its caller, and recomputation establishes its own worker-local scope.
    token = active_padding.set(_dispatch_signature(self))
    try:
        return _original_attention_forward(self, *args, **kwargs)
    finally:
        active_padding.reset(token)


def install_gptoss_padding_scatter() -> None:
    """Install the native attention scope and HF helper, retaining foreign or lazily initialized backend caches."""
    if not getattr(flash_utils._pad_input, _MARKER, False):
        if flash_utils._pad_input is not original_pad_input:
            raise RuntimeError(
                "HF _pad_input was replaced before GPT-OSS padding setup; disable HALO_FA4_PADDING_SCATTER."
            )
        functools.update_wrapper(_pad_input, original_pad_input)
        setattr(_pad_input, _MARKER, True)
        flash_utils._pad_input = _pad_input
        if getattr(flash_utils, "_pad_fn", None) is original_pad_input:
            flash_utils._pad_fn = _pad_input
    if not getattr(GptOssAttention.forward, _MARKER, False):
        if GptOssAttention.forward is not _original_attention_forward:
            raise RuntimeError(
                "GptOssAttention.forward was replaced before padding setup; disable HALO_FA4_PADDING_SCATTER."
            )
        setattr(_attention_forward, _MARKER, True)
        patch_layer_forward(GptOssAttention, _attention_forward)


def _warm_signature(device: torch.device) -> None:
    # Neither random draws nor model training/eval state are changed by warming this pure copy.
    with torch.inference_mode(False), torch.enable_grad(), torch.cuda.device(device):
        for rows in (17, 33):
            hidden = torch.zeros((rows, *_ROW_SHAPE), device=device, dtype=torch.bfloat16, requires_grad=True)
            indices = torch.arange(rows, device=device, dtype=torch.int64) * 2
            with torch.no_grad():
                attention_padding.pad_mask_rows(hidden, indices, 2, rows)
            output = attention_padding.pad_mask_rows(hidden, indices, 2, rows)
            torch.autograd.grad(output, hidden, torch.ones_like(output))
        torch.cuda.synchronize(device)


def configure_gptoss_padding_scatter(model, *, dtype: torch.dtype, parallelism_supported: bool) -> None:
    """Warm admitted GPT-OSS owners even in eval mode; clear stale readiness when disabled or unsupported.
    The distributed loader fences this rank-local operation and supplies the parallelism verdict."""
    owners = [module for module in model.modules() if type(module) is GptOssAttention]
    for owner in owners:
        ready_owners.pop(owner, None)
    if (
        not parallelism_supported
        or dtype != torch.bfloat16
        or not env_flag("HALO_FA4_PADDING_SCATTER", True)
        or getattr(model, "peft_config", None)
    ):
        return
    eligible = [
        owner
        for owner in owners
        if owner.config._attn_implementation == "flash_attention_4"
        and (owner.config.num_attention_heads, owner.head_dim) == _ROW_SHAPE
        and _has_native_projections(owner)
        and owner.q_proj.weight.is_cuda
        and owner.q_proj.weight.dtype == dtype
        and torch.cuda.get_device_capability(owner.q_proj.weight.device) == (10, 0)
    ]
    if not eligible:
        return
    install_gptoss_padding_scatter()
    devices = {owner.q_proj.weight.device for owner in eligible}
    for device in devices:
        _warm_signature(device)
    # Publish only after every local signature warms successfully; failure leaves every owner on the stock helper.
    for owner in eligible:
        ready_owners[owner] = PaddingSignature(owner.q_proj.weight.device, weakref.ref(model))

    if is_global_main_process():
        logger.info("Warmed exact-word FA4 padding for %d GPT-OSS attention layers", len(eligible))
