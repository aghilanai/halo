#!/usr/bin/env python
"""Mask-padding scatter preserves output bits and the native gather gradient across shapes and checkpointing."""

import torch
from torch.utils.checkpoint import checkpoint

from halo.kernels import attention_padding
from halo.models.attention.padding import original_pad_input
from tests.common.harness import gpu_test_main


def assert_bits(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


def check_case(device, dtype, rows, shape, mode):
    hidden = torch.randn((rows, *shape), device=device, dtype=dtype)
    if hidden.numel():
        hidden.flatten()[:5] = torch.tensor(
            [0.0, -0.0, float("inf"), -float("inf"), float("nan")], device=device, dtype=dtype
        )
    hidden.requires_grad_()
    indices = torch.arange(rows, device=device, dtype=torch.int64) * 2
    seqlen = max(rows, 1)
    assert attention_padding.supports_mask_rows(hidden, indices, 2, seqlen)
    reference = original_pad_input(hidden, indices, 2, seqlen)
    if mode == "no_grad":
        with torch.no_grad():
            actual = attention_padding.pad_mask_rows(hidden, indices, 2, seqlen)
    elif mode == "checkpoint":
        actual = checkpoint(attention_padding.pad_mask_rows, hidden, indices, 2, seqlen, use_reentrant=True)
    else:
        actual = attention_padding.pad_mask_rows(hidden, indices, 2, seqlen)
    assert_bits(actual, reference)
    if mode != "no_grad":
        # Expanded and transposed gradients exercise the original reshape+advanced gather contract.
        for gradient in (
            torch.ones((), device=device, dtype=dtype).expand_as(actual),
            torch.randn_like(actual).transpose(0, 1).contiguous().transpose(0, 1),
        ):
            expected = torch.autograd.grad(reference, hidden, gradient, retain_graph=True)[0]
            if mode == "checkpoint":
                hidden.grad = None
                actual.backward(gradient, retain_graph=True)
                observed = hidden.grad
            else:
                observed = torch.autograd.grad(actual, hidden, gradient, retain_graph=True)[0]
            assert_bits(observed, expected)


@gpu_test_main(exact_world_size=1, prefix="attention_padding", partial_state=False)
def run(ctx):
    count = 0
    for dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        for rows, shape in ((0, (64, 64)), (1, (64, 64)), (33, (64, 64)), (7, (2, 3))):
            for mode in ("grad", "no_grad", "checkpoint"):
                check_case(ctx.device, dtype, rows, shape, mode)
                count += 1
    # The pure gather derivative remains differentiable, including duplicate source values.
    hidden = torch.randn(3, 2, 3, device=ctx.device, dtype=torch.float64, requires_grad=True)
    indices = torch.tensor([0, 2, 5], device=ctx.device)
    output = attention_padding.pad_mask_rows(hidden, indices, 2, 3)
    gradient = torch.randn_like(output, requires_grad=True)
    first = torch.autograd.grad(output, hidden, gradient, create_graph=True)[0]
    second = torch.autograd.grad(first.sum(), gradient)[0]
    expected = torch.zeros_like(output).reshape(6, 2, 3)
    expected[indices] = 1
    assert_bits(second, expected.view_as(output))
    # Changing only row counts after one launch must not compile another alignment/shape variant.
    cache = attention_padding._scatter_words.device_caches[ctx.device.index][0]
    before = len(cache)
    for rows in (2, 48, 129):
        check_case(ctx.device, torch.bfloat16, rows, (64, 64), "grad")
    assert len(cache) == before
    return {
        "checks": {"exact_forward_and_backward": True, "second_derivative": True, "stable_kernel_cache": True},
        "metrics": {"cases": count},
    }


if __name__ == "__main__":
    run()
