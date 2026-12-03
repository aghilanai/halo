"""Mask-padding ownership, lazy HF caches, and readiness survive checkpoint and model lifecycle changes."""

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import GptOssConfig
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssAttention

from halo.kernels import attention_padding as kernel
from halo.models.attention import padding


@pytest.fixture(autouse=True)
def isolated_patch(monkeypatch):
    monkeypatch.setattr(padding, "ready_owners", weakref.WeakKeyDictionary())
    monkeypatch.setattr(GptOssAttention, "forward", padding._original_attention_forward)
    monkeypatch.setattr(padding.flash_utils, "_pad_input", padding.original_pad_input)
    monkeypatch.setattr(padding.flash_utils, "_pad_fn", padding.original_pad_input)
    yield
    assert padding.active_padding.get() is None


def build_attention():
    config = GptOssConfig(
        hidden_size=64,
        num_attention_heads=64,
        num_key_value_heads=2,
        head_dim=64,
        num_hidden_layers=1,
        intermediate_size=64,
        num_local_experts=4,
        num_experts_per_tok=2,
    )
    config._attn_implementation = "flash_attention_4"
    return GptOssAttention(config, 0).to(dtype=torch.bfloat16)


def test_mask_metadata_and_view_guards():
    x = torch.zeros(3, 2, 3, dtype=torch.bfloat16)
    indices = torch.tensor([0, 2, 4])
    assert kernel.supports_mask_rows(x, indices, 2, 3)
    assert kernel.supports_mask_rows(x[:0], indices[:0], 2, 3)
    for bad in (x.transpose(1, 2), torch._neg_view(x), torch.zeros(3, 3, dtype=torch.bfloat16)):
        assert not kernel.supports_mask_rows(bad, indices, 2, 3)
    offset = torch.zeros(x.numel() + 2, dtype=x.dtype)[2:].view_as(x)
    assert offset.is_contiguous() and offset.data_ptr() % 16 == 4
    assert not kernel.supports_mask_rows(offset, indices, 2, 3)
    assert not kernel.supports_mask_rows(x, torch.arange(4)[1:], 2, 3)
    assert not kernel.supports_mask_rows(x, torch._neg_view(indices), 2, 3)
    assert not kernel.supports_mask_rows(x, indices.int(), 2, 3)
    assert not kernel.supports_mask_rows(x, indices, 0, 0)
    assert not kernel.supports_mask_rows(x, indices[:2], 2, 3)
    assert not kernel.supports_mask_rows(torch.zeros(3, 0), indices, 2, 3)
    assert not kernel.supports_mask_rows(x, indices, -1, 3)
    assert not kernel.supports_mask_rows(x.to(torch.complex64).conj(), indices, 2, 3)


def test_owned_and_foreign_preloaded_cache(monkeypatch):
    padding.install_gptoss_padding_scatter()
    assert padding.flash_utils._pad_fn is padding._pad_input
    first = GptOssAttention.forward
    padding.install_gptoss_padding_scatter()
    assert GptOssAttention.forward is first

    def foreign(*args):
        return None

    monkeypatch.setattr(padding.flash_utils, "_pad_input", padding.original_pad_input)
    monkeypatch.setattr(padding.flash_utils, "_pad_fn", foreign)
    padding.install_gptoss_padding_scatter()
    assert padding.flash_utils._pad_fn is foreign


def test_lazy_fa4_cache_uses_installed_helper(monkeypatch):
    flash = padding.flash_utils
    padding.install_gptoss_padding_scatter()
    # Exercise the actual HF importer; importing optional functions must not initialize a CUDA context.
    monkeypatch.setattr(flash, "_loaded_implementation", None)
    monkeypatch.setattr(flash, "_pad_fn", None)
    for name in (
        "_flash_fn",
        "_flash_varlen_fn",
        "_flash_with_kvcache_fn",
        "_unpad_fn",
        "_process_flash_kwargs_fn",
        "_process_with_kvcache_kwargs_fn",
    ):
        monkeypatch.setattr(flash, name, getattr(flash, name))
    flash.lazy_import_flash_attention("flash_attention_4")
    assert flash._pad_fn is padding._pad_input
    assert not torch.cuda.is_initialized()


def test_late_adapters_eval_backend_and_cast_disable_dispatch():
    owner = build_attention()
    padding.ready_owners[owner] = padding.PaddingSignature(torch.device("cpu"), weakref.ref(owner))
    assert padding._dispatch_signature(owner) is not None
    owner.eval()
    assert padding._dispatch_signature(owner) is None
    owner.train()
    owner.peft_config = {"late": object()}
    assert padding._dispatch_signature(owner) is None
    del owner.peft_config
    original = owner.q_proj
    owner.q_proj = torch.nn.Sequential(original)
    assert padding._dispatch_signature(owner) is None
    owner.q_proj = original
    owner.config._attn_implementation = "sdpa"
    assert padding._dispatch_signature(owner) is None
    owner.config._attn_implementation = "flash_attention_4"
    owner.float()
    assert padding._dispatch_signature(owner) is None


def test_actual_attention_owner_checkpoint_and_worker_scope(monkeypatch):
    flash = padding.flash_utils
    calls = []
    for name, value in {
        "_loaded_implementation": "flash_attention_4",
        "_flash_fn": lambda q, k, v, **kw: q,
        "_flash_varlen_fn": lambda q, k, v, **kw: q,
        "_flash_with_kvcache_fn": None,
        "_unpad_fn": flash._unpad_input,
        "_process_flash_kwargs_fn": lambda **kw: {},
        "_process_with_kvcache_kwargs_fn": lambda **kw: {},
    }.items():
        monkeypatch.setattr(flash, name, value)
    owner = build_attention()
    padding.ready_owners[owner] = padding.PaddingSignature(torch.device("cpu"), weakref.ref(owner))
    padding.install_gptoss_padding_scatter()
    original = padding.original_pad_input

    def observe(hidden, indices, batch, seqlen):
        calls.append((padding.active_padding.get(), torch.is_grad_enabled()))
        return original(hidden, indices, batch, seqlen)

    monkeypatch.setattr(padding, "original_pad_input", observe)
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
    cos, sin = torch.ones(2, 3, 32), torch.zeros(2, 3, 32)

    def forward(x):
        return owner(x, (cos.to(x.dtype), sin.to(x.dtype)), mask)[0]

    x = torch.randn(2, 3, 64, dtype=torch.bfloat16, requires_grad=True)
    reference = forward(x)
    expected = torch.autograd.grad(reference.sum(), x)[0]
    calls.clear()
    result = checkpoint(forward, x, use_reentrant=True)
    # Backward is initiated on a different thread; recompute must bind its own active owner.
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(result.sum().backward).result()
    assert torch.equal(result, reference)
    assert torch.equal(x.grad, expected)
    assert [grad for _, grad in calls] == [False, True]
    assert all(signature is padding.ready_owners[owner] for signature, _ in calls)
    assert padding.active_padding.get() is None
    # Direct helper calls remain stock, even with indices outside the trusted mask contract.
    calls.clear()
    flash._pad_input(torch.ones(2, 64, 64), torch.tensor([0, -1]), 1, 2)
    assert calls == [(None, True)]


def test_ineligible_nested_owner_and_exception_reset(monkeypatch):
    outer, inner = build_attention(), build_attention().eval()
    signature = padding.PaddingSignature(torch.device("cpu"), weakref.ref(outer))
    padding.ready_owners[outer] = signature
    padding.ready_owners[inner] = padding.PaddingSignature(torch.device("cpu"), weakref.ref(inner))
    seen = []

    def body(self):
        seen.append(padding.active_padding.get())
        if self is outer:
            padding._attention_forward(inner)
        raise ValueError("test cleanup")

    monkeypatch.setattr(padding, "_original_attention_forward", body)
    with pytest.raises(ValueError, match="test cleanup"):
        padding._attention_forward(outer)
    assert seen == [signature, None]
    assert padding.active_padding.get() is None


@pytest.mark.parametrize("failure", [False, True])
def test_eval_load_warms_then_disable_clears(monkeypatch, failure):
    owner = build_attention().eval()
    seen = []
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 0))

    def warm(device):
        seen.append((device, owner.training))
        if failure:
            raise RuntimeError("warm failed")

    monkeypatch.setattr(padding, "_warm_signature", warm)
    if failure:
        with pytest.raises(RuntimeError, match="warm failed"):
            padding.configure_gptoss_padding_scatter(owner, dtype=torch.bfloat16, parallelism_supported=True)
        assert owner not in padding.ready_owners
        return
    padding.configure_gptoss_padding_scatter(owner, dtype=torch.bfloat16, parallelism_supported=True)
    assert seen == [(torch.device("cpu"), False)]
    assert owner in padding.ready_owners
    assert padding._dispatch_signature(owner) is None
    owner.train()
    assert padding._dispatch_signature(owner) is not None
    keys = tuple(owner.state_dict())
    assert not any("padding" in name for name in keys)
    monkeypatch.setenv("HALO_FA4_PADDING_SCATTER", "0")
    padding.configure_gptoss_padding_scatter(owner, dtype=torch.bfloat16, parallelism_supported=True)
    assert owner not in padding.ready_owners
    monkeypatch.setenv("HALO_FA4_PADDING_SCATTER", "1")
    padding.configure_gptoss_padding_scatter(owner, dtype=torch.bfloat16, parallelism_supported=True)
    padding.configure_gptoss_padding_scatter(owner, dtype=torch.bfloat16, parallelism_supported=False)
    assert owner not in padding.ready_owners


def test_readiness_does_not_retain_model():
    owner = build_attention()
    ref = weakref.ref(owner)
    padding.ready_owners[owner] = padding.PaddingSignature(torch.device("cpu"), weakref.ref(owner))
    del owner
    gc.collect()
    assert ref() is None
    assert not padding.ready_owners


def test_late_peft_on_other_module_is_seen_on_original_root():
    owner = build_attention()
    model = torch.nn.ModuleDict({"attention": owner, "other": torch.nn.Linear(64, 64)})
    padding.ready_owners[owner] = padding.PaddingSignature(torch.device("cpu"), weakref.ref(model))
    assert padding._dispatch_signature(owner) is not None
    adapted = get_peft_model(model, LoraConfig(r=2, target_modules=["other"]))
    assert adapted.base_model.model is model
    assert model.peft_config
    assert padding._has_native_projections(owner)
    assert padding._dispatch_signature(owner) is None


def test_disabling_one_model_preserves_other_readiness(monkeypatch):
    first, second = build_attention(), build_attention()
    for owner in (first, second):
        padding.ready_owners[owner] = padding.PaddingSignature(torch.device("cpu"), weakref.ref(owner))
    monkeypatch.setenv("HALO_FA4_PADDING_SCATTER", "0")
    padding.configure_gptoss_padding_scatter(first, dtype=torch.bfloat16, parallelism_supported=True)
    assert first not in padding.ready_owners
    assert second in padding.ready_owners


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
