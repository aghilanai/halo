"""Exact-word scatter of mask-unpadded attention rows, with the native advanced-gather backward."""

import math

import torch
import triton
import triton.language as tl

BLOCK_WORDS = 2048


@triton.jit
def _scatter_words(src, indices, dst, ROW_WORDS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    destination = tl.load(indices + row).to(tl.int64)
    words = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(src + row * ROW_WORDS + words, words < ROW_WORDS, other=0)
    tl.store(dst + destination * ROW_WORDS + words, value, words < ROW_WORDS)


def supports_mask_rows(hidden: torch.Tensor, indices: torch.Tensor, batch: int, seqlen: int) -> bool:
    """Check metadata only; the owning mask-unpad operation must supply unique, in-bounds indices."""
    return (
        isinstance(batch, int)
        and isinstance(seqlen, int)
        and batch >= 0
        and seqlen >= 0
        and hidden.ndim >= 2
        and hidden.dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64)
        and hidden.is_contiguous()
        and not hidden.is_neg()
        and not hidden.is_conj()
        and indices.ndim == 1
        and indices.dtype == torch.int64
        and indices.is_contiguous()
        and not indices.is_neg()
        and not indices.is_conj()
        and hidden.device == indices.device
        and hidden.shape[0] == indices.numel()
        and indices.numel() <= batch * seqlen
        and math.prod(hidden.shape[1:]) > 0
        and math.prod(hidden.shape[1:]) * hidden.element_size() % 4 == 0
        # Offset pointers would select an alignment variant the load-time warm-up has not compiled.
        and hidden.data_ptr() % 16 == 0
        and indices.data_ptr() % 16 == 0
    )


class _PadMaskRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, indices, batch, seqlen):
        ctx.save_for_backward(indices)
        ctx.full_shape = (batch * seqlen, *hidden.shape[1:])
        output = torch.zeros(ctx.full_shape, device=hidden.device, dtype=hidden.dtype)
        if hidden.shape[0]:
            row_words = math.prod(hidden.shape[1:]) * hidden.element_size() // 4
            _scatter_words[(hidden.shape[0], triton.cdiv(row_words, BLOCK_WORDS))](
                hidden.view(-1).view(torch.int32),
                indices,
                output.view(-1).view(torch.int32),
                ROW_WORDS=row_words,
                BLOCK=BLOCK_WORDS,
                num_warps=4,
            )
        return output.view(batch, seqlen, *hidden.shape[1:])

    @staticmethod
    def backward(ctx, grad_output):
        (indices,) = ctx.saved_tensors
        return grad_output.reshape(ctx.full_shape)[indices], None, None, None


def pad_mask_rows(hidden: torch.Tensor, indices: torch.Tensor, batch: int, seqlen: int) -> torch.Tensor:
    """Pad CUDA rows from unchanged mask-derived indices; requires ``supports_mask_rows`` and a warmed signature."""
    return _PadMaskRows.apply(hidden, indices, batch, seqlen)
