#!/usr/bin/env python
"""GPT-OSS fused bias+GLU preserves BF16 boundaries and every three-projection FFN gradient."""

import math
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint

from halo.kernels import fused_glu, gptoss_bias_glu
from halo.kernels.fused_glu import GluCombine
from halo.kernels.gptoss_bias_glu import _launch_forward as launch_forward
from halo.kernels.gptoss_bias_glu import _unfused as baseline
from halo.kernels.gptoss_bias_glu import fused_gptoss_bias_glu as candidate
from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.moe_permute import MoEExpertBiasGather
from tests.common.harness import gpu_test_main, record_check


def assert_bits(actual, expected, name):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(f"{name}: shape/dtype mismatch")
    if not torch.equal(torch.isnan(actual), torch.isnan(expected)):
        raise AssertionError(f"{name}: NaN locations differ")
    valid = ~torch.isnan(expected)
    # This includes signed zeros and infinities. NaN payloads are not an acceptance requirement.
    if not torch.equal(actual.contiguous().view(torch.int16)[valid], expected.contiguous().view(torch.int16)[valid]):
        delta = (actual.float() - expected.float()).abs()
        raise AssertionError(
            f"{name}: storage bits differ, max_abs={delta.nan_to_num().max().item() if delta.numel() else 0}"
        )


def ids_and_offsets(counts, device="cuda:0"):
    count = torch.tensor(counts, dtype=torch.int32, device=device)
    return torch.repeat_interleave(torch.arange(len(counts), device=device), count.long()), count.cumsum(
        0, dtype=torch.int32
    )


def make_boundary(counts, width, seed=42):
    torch.manual_seed(seed)
    n, e = sum(counts), len(counts)
    eids, offsets = ids_and_offsets(counts)
    tensors = [
        torch.randn(shape, device="cuda:0", dtype=torch.bfloat16).requires_grad_()
        for shape in ((n, width), (n, width), (e, width), (e, width))
    ]
    dy = torch.randn(n, width, device="cuda:0", dtype=torch.bfloat16)
    return tensors, dy, eids, offsets


def make_ffn(counts, hidden, width, seed=42):
    torch.manual_seed(seed)
    eids, offsets = ids_and_offsets(counts)
    n, e = sum(counts), len(counts)
    shapes = (
        (n, hidden),
        (e, hidden, width),
        (e, hidden, width),
        (e, width, hidden),
        (e, width),
        (e, width),
        (e, hidden),
    )
    tensors = []
    for i, shape in enumerate(shapes):
        value = torch.randn(shape, device="cuda:0", dtype=torch.bfloat16)
        if i in (1, 2, 3):
            value = value / math.sqrt(shape[1])
        if i in (4, 5, 6):
            value = value * 0.1
        tensors.append(value.requires_grad_())
    dy = torch.randn(n, hidden, device="cuda:0", dtype=torch.bfloat16)
    return tensors, dy, eids, offsets


def ffn(kind, tensors, offsets, eids, combine):
    x, wg, wu, wd, bg, bu, bd = tensors
    gate = grouped_mm(x, wg, offs=offsets)
    if kind == "baseline":
        gate = gate + MoEExpertBiasGather.apply(bg, eids)
        up = grouped_mm(x, wu, offs=offsets) + MoEExpertBiasGather.apply(bu, eids)
        glu = gate * up if x.shape[0] == 0 else combine(gate, up)
    else:
        up = grouped_mm(x, wu, offs=offsets)
        glu = candidate(gate, up, bg, bu, eids, combine)
    del gate, up
    return grouped_mm(glu, wd, offs=offsets) + MoEExpertBiasGather.apply(bd, eids)


def call(kind, scope, tensors, offsets, eids, combine):
    return (
        ffn(kind, tensors, offsets, eids, combine)
        if scope == "full-ffn"
        else (baseline if kind == "baseline" else candidate)(*tensors, eids, combine)
    )


def step(kind, scope, tensors, dy, offsets, eids, combine, mode, accumulation=1):
    for tensor in tensors:
        tensor.grad = None

    def forward(*values):
        return call(kind, scope, values, offsets, eids, combine)

    if mode == "no-grad":
        with torch.no_grad():
            return forward(*tensors)
    for _ in range(accumulation):
        output = checkpoint(forward, *tensors, use_reentrant=True) if mode == "checkpoint" else forward(*tensors)
        output.backward(dy)
    return output


def parity(tensors, dy, offsets, eids, combine, scope, mode="train", accumulation=1):
    expected = step("baseline", scope, tensors, dy, offsets, eids, combine, mode, accumulation).detach().clone()
    gradients = [t.grad.detach().clone() for t in tensors] if mode != "no-grad" else []
    actual = step("candidate", scope, tensors, dy, offsets, eids, combine, mode, accumulation)
    assert_bits(actual, expected, f"{scope}/{mode}/output")
    if mode != "no-grad":
        for index, (tensor, grad) in enumerate(zip(tensors, gradients, strict=True)):
            assert_bits(tensor.grad, grad, f"{scope}/{mode}/gradient{index}")


def check_parity():
    report = {"checks": []}

    def save_report():
        pass

    combine = GluCombine.gptoss(1.702, 7.0)
    for name, counts, width in [
        ("mixed-empty", [0, 3, 17, 1, 0, 9], 96),
        ("skew", [0, 0, 65, 0], 2880),
        ("tails", [1, 2, 0, 5], 17),
        ("all-empty", [0, 0, 0], 96),
    ]:
        report["current_check"] = name
        save_report()
        tensors, dy, eids, offsets = make_boundary(counts, width)
        for mode in ("no-grad", "train", "checkpoint"):
            parity(tensors, dy, offsets, eids, combine, "boundary", mode)
        parity(tensors, dy[:1].expand_as(dy) if dy.shape[0] else dy, offsets, eids, combine, "boundary")
        if sum(counts):
            with torch.no_grad():
                _, rg, ru = launch_forward(*tensors, eids, combine, True)
                assert_bits(rg, tensors[0] + tensors[2][eids], "rounded gate")
                assert_bits(ru, tensors[1] + tensors[3][eids], "rounded up")
        report["checks"].append(name)
        save_report()
    report["current_check"] = "clamp-boundaries-and-rounding"
    save_report()
    tensors, dy, eids, offsets = make_boundary([2, 0, 3, 1], 96)
    with torch.no_grad():
        values = torch.tensor(
            [-8, -7.03125, -7, -6.96875, -0.0, 0.0, 6.96875, 7, 7.03125, 8, 0.00390625, -0.00390625],
            device="cuda:0",
            dtype=torch.bfloat16,
        )
        tensors[0].copy_(values.repeat(8).expand_as(tensors[0]))
        tensors[1].copy_(values.flip(0).repeat(8).expand_as(tensors[1]))
        bias = torch.tensor([0, 0.015625, -0.015625, 0.0078125], device="cuda:0", dtype=torch.bfloat16)
        tensors[2].copy_(bias[:, None].expand_as(tensors[2]))
        tensors[3].copy_(bias.flip(0)[:, None].expand_as(tensors[3]))
    for alpha, limit in ((1.702, 7.0), (1.0, 0.5), (2.0, 10.0)):
        parity(tensors, dy, offsets, eids, GluCombine.gptoss(alpha, limit), "boundary")
    report["checks"].append("clamp endpoints, adjacent BF16 values and rounded bias ties; dynamic alpha/limit")
    save_report()
    report["current_check"] = "nonfinite"
    save_report()
    with torch.no_grad():
        tensors[0][0, :3] = torch.tensor(
            [float("nan"), float("inf"), -float("inf")], device="cuda:0", dtype=torch.bfloat16
        )
    parity(tensors, dy, offsets, eids, combine, "boundary")
    report["checks"].append("nonfinite classification and finite storage bits")
    save_report()
    for counts in ([0, 3, 13, 1, 0, 31, 2, 0], [0, 0, 0, 0]):
        tensors, dy, eids, offsets = make_ffn(counts, 96, 128)
        for mode in ("train", "checkpoint"):
            report["current_check"] = f"whole-ffn {counts} {mode}"
            save_report()
            parity(tensors, dy, offsets, eids, combine, "full-ffn", mode, accumulation=2)
    report["checks"].append(
        "three projection FFN: dX/all dW/all dBias, empty experts, two accumulated backward calls, reentrant checkpoint"
    )
    save_report()
    return report["checks"]


def check_strided_and_selective_gradients():
    tensors, dy, eids, _ = make_boundary([2, 0, 3, 1], 96)
    for index in (0, 1):
        padded = torch.empty((6, 104), device="cuda", dtype=torch.bfloat16)
        padded[:, :96].copy_(tensors[index].detach())
        tensors[index] = padded[:, :96].detach()
    assert tensors[0].stride() == (104, 1)
    combine = GluCombine.gptoss(1.702, 7.0)
    for needs in ((True, False, False, False), (False, True, False, False), (False, False, True, True)):
        values = [value.detach().requires_grad_(need) for value, need in zip(tensors, needs, strict=True)]
        selected = [value for value in values if value.requires_grad]
        expected = baseline(*values, eids, combine)
        expected_grads = torch.autograd.grad(expected, selected, dy)
        actual = candidate(*values, eids, combine)
        actual_grads = torch.autograd.grad(actual, selected, dy)
        assert_bits(actual, expected, "strided/selective/output")
        for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
            assert_bits(actual_grad, expected_grad, "strided/selective/gradient")


def check_negative_view_fallback():
    tensors, dy, eids, offsets = make_boundary([2, 0, 3, 1], 96)
    for index in (0, 2):
        tensors[index] = torch._neg_view(tensors[index].detach()).requires_grad_(True)
    assert tensors[0].is_neg() and tensors[2].is_neg()
    with patch.object(gptoss_bias_glu, "_launch_forward", side_effect=AssertionError("Negative view launched")):
        parity(tensors, dy, offsets, eids, GluCombine.gptoss(1.702, 7.0), "boundary")


def check_disable_and_compile_variants():
    tensors, dy, eids, offsets = make_boundary([2, 0, 3, 1], 96)
    combine = GluCombine.gptoss(1.702, 7.0)
    with (
        patch.object(fused_glu, "_FUSED_GLU_ENABLED", False),
        patch.object(gptoss_bias_glu, "_launch_forward", side_effect=AssertionError("Disabled fusion launched")),
    ):
        parity(tensors, dy, offsets, eids, combine, "boundary")
    kernel = gptoss_bias_glu._bias_glu_fwd
    kernel.device_caches.clear()
    for rows in (32, 33, 64):
        tensors, dy, eids, offsets = make_boundary([rows, 0], 96)
        for mode in ("train", "no-grad"):
            step("candidate", "boundary", tensors, dy, offsets, eids, combine, mode)
        count = len(kernel.device_caches[torch.cuda.current_device()][0])
        if rows == 32:
            warmed = count
            assert warmed >= 2, "Both grad and no-grad fused kernels must compile before checking reuse"
        else:
            assert count == warmed, "A new row count compiled after grad/no-grad warmup"


@gpu_test_main(exact_world_size=1, prefix="gptoss_bias_glu", partial_state=False)
def run(ctx):
    checks = {}
    record_check(checks, "boundary_and_full_ffn_bitwise_parity", check_parity)
    record_check(checks, "disable_and_dynamic_row_compilation", check_disable_and_compile_variants)
    record_check(checks, "negative_view_fallback", check_negative_view_fallback)
    record_check(checks, "strided_and_selective_gradients", check_strided_and_selective_gradients)
    return {"checks": checks}


if __name__ == "__main__":
    run()
