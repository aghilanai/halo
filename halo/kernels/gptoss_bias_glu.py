"""GPT-OSS expert-bias gather and BF16 add fused into the clamped GLU forward.
Rounded inputs feed the existing GLU backward and atomic-free expert-bias reductions.
"""

import torch
import triton
import triton.language as tl

from halo.kernels.fused_glu import GluCombine, _clamped_glu_terms, _glu_backward, _glu_launch, fused_glu_enabled
from halo.kernels.moe_permute import MoEExpertBiasGather, expert_bias_grad


@triton.jit(do_not_specialize=["n_rows"])
def _bias_glu_fwd(
    gate_ptr,
    up_ptr,
    gate_bias,
    up_bias,
    eids,
    out_ptr,
    rounded_gate,
    rounded_up,
    n_rows,
    width,
    stride_gate,
    stride_up,
    alpha,
    limit,
    SAVE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = (row < n_rows) & (cols < width)
        expert = tl.load(eids + row, mask=row < n_rows, other=0).to(tl.int64)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0).to(tl.float32)
        gb = tl.load(gate_bias + expert * width + cols, mask=mask, other=0).to(tl.float32)
        ub = tl.load(up_bias + expert * width + cols, mask=mask, other=0).to(tl.float32)
        # Preserve the materialized BF16 add boundary before any FP32 GLU arithmetic.
        gate_bf16 = (gate + gb).to(tl.bfloat16)
        up_bf16 = (up + ub).to(tl.bfloat16)
        gate, up = gate_bf16.to(tl.float32), up_bf16.to(tl.float32)
        activated, up_g, _, _, _ = _clamped_glu_terms(gate, up, alpha, limit, False, True)
        tl.store(out_ptr + row * width + cols, activated * up_g, mask=mask)
        if SAVE:
            tl.store(rounded_gate + row * width + cols, gate_bf16, mask=mask)
            tl.store(rounded_up + row * width + cols, up_bf16, mask=mask)


def _supported(gate, up, gb, ub, eids):
    return (
        gate.is_cuda
        and not any(x.is_neg() or x.is_conj() for x in (gate, up, gb, ub, eids))
        and gate.dtype == up.dtype == gb.dtype == ub.dtype == torch.bfloat16
        and gate.ndim == up.ndim == gb.ndim == ub.ndim == 2
        and gate.shape == up.shape
        and gb.shape == ub.shape
        and gate.shape[1] == gb.shape[1]
        and gate.stride(-1) == up.stride(-1) == 1
        and gb.is_contiguous()
        and ub.is_contiguous()
        and eids.ndim == 1
        and eids.numel() == gate.shape[0]
        and eids.dtype == torch.int64
        and eids.is_contiguous()
        and all(x.device == gate.device for x in (up, gb, ub, eids))
    )


def _unfused(gate, up, gb, ub, eids, combine):
    gate = gate + MoEExpertBiasGather.apply(gb, eids)
    up = up + MoEExpertBiasGather.apply(ub, eids)
    # The production dispatcher skips an empty expert workload; retain its zero-gradient contract here.
    return gate * up if gate.shape[0] == 0 else combine(gate, up)


def _launch_forward(gate, up, gb, ub, eids, combine, save):
    rows, width = gate.shape
    out = torch.empty((rows, width), dtype=gate.dtype, device=gate.device)
    rg, ru = (torch.empty_like(out), torch.empty_like(out)) if save else (out, out)
    if rows:
        grid, tile = _glu_launch(rows, width)
        _bias_glu_fwd[grid](
            gate,
            up,
            gb,
            ub,
            eids,
            out,
            rg,
            ru,
            rows,
            width,
            gate.stride(0),
            up.stride(0),
            combine.alpha,
            combine.limit,
            SAVE=save,
            **tile,
        )
    return out, rg, ru


class _BiasGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up, gb, ub, eids, combine, save):
        out, rg, ru = _launch_forward(gate, up, gb, ub, eids, combine, save)
        if save:
            ctx.save_for_backward(rg, ru, eids)
            ctx.combine, ctx.experts = combine, gb.shape[0]
        return out

    @staticmethod
    def backward(ctx, dy):
        gate, up, eids = ctx.saved_tensors
        dg, du = torch.empty_like(gate), torch.empty_like(up)
        if gate.shape[0]:
            _glu_backward(gate, up, dy, dg, du, ctx.combine)
        dgb = expert_bias_grad(dg, eids, ctx.experts) if ctx.needs_input_grad[2] else None
        dub = expert_bias_grad(du, eids, ctx.experts) if ctx.needs_input_grad[3] else None
        return (
            dg if ctx.needs_input_grad[0] else None,
            du if ctx.needs_input_grad[1] else None,
            dgb,
            dub,
            None,
            None,
            None,
        )


def fused_gptoss_bias_glu(gate, up, gb, ub, eids, combine):
    """Gather expert biases, round each add to BF16, then combine; unsupported layouts use the original path."""
    if (
        not fused_glu_enabled()
        or not _supported(gate, up, gb, ub, eids)
        or combine != GluCombine.gptoss(combine.alpha, combine.limit)
    ):
        return _unfused(gate, up, gb, ub, eids, combine)
    # Custom Function.forward itself always runs with grad disabled; inspect the caller here.
    save = torch.is_grad_enabled() and any(x.requires_grad for x in (gate, up, gb, ub))
    return _BiasGLU.apply(gate, up, gb, ub, eids, combine, save)
