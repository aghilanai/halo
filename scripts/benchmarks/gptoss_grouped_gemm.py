"""Compare a BF16 projection plus Halo bias: full forward/dX/dW/dbias with captured group counts.
Values are synthetic. No GLU, packing, routing, communication, optimizer, or model loading.
Run in the image with CUDA_VISIBLE_DEVICES=2; this is not an SFT score.
"""

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
import statistics
import time
from pathlib import Path

import torch
from quack.gemm_interface import gemm

from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.moe_permute import MoEExpertBiasGather


class QuackGroupedMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, offsets, tuned):
        # Halo supplies group ends; QuACK needs a leading zero. Charge this conversion to QuACK.
        cu = torch.cat((offsets.new_zeros(1), offsets.to(torch.int32)))
        ctx.save_for_backward(x, weight, cu)
        ctx.tuned = tuned
        if x.shape[0] == 0:
            return x.new_empty((0, weight.shape[-1]))
        return gemm(x, weight, cu_seqlens_m=cu, tuned=tuned)

    @staticmethod
    def backward(ctx, dy):
        x, weight, cu = ctx.saved_tensors
        if x.shape[0] == 0:
            return torch.zeros_like(x), torch.zeros_like(weight), None, None
        # Match Halo's broadcast-gradient normalization; varlen-M requires contiguous rows.
        dy = dy.contiguous()
        dx = gemm(dy, weight.mT, cu_seqlens_m=cu, tuned=ctx.tuned) if ctx.needs_input_grad[0] else None
        dw = None
        if ctx.needs_input_grad[1]:
            # The public interface transposes B internally, so contiguous dY has the required N-major layout.
            dw = gemm(x.T, dy, cu_seqlens_k=cu, tuned=ctx.tuned)
        return dx, dw, None, None


def read_cases(path, input_width, output_width):
    """Accept a count list, record list, or {"records": [...]}; records contain "counts" and optional
    "name", "input_width", "output_width". Preserve other capture metadata in the report."""
    raw = json.loads(path.read_text())
    records = raw.get("records", [raw]) if isinstance(raw, dict) else raw
    if isinstance(records, list) and records and all(type(n) is int for n in records):
        records = [{"name": "captured", "counts": records}]
    if not isinstance(records, list) or not records:
        raise ValueError("Counts JSON must contain at least one count record")
    cases = []
    for i, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError("Each record must be an object containing counts")
        counts = record.get("counts")
        if not isinstance(counts, list) or not counts or any(type(n) is not int or n < 0 for n in counts):
            raise ValueError(f"Invalid counts in record {i}: expected nonnegative integers")
        if sum(counts) >= 2**31:
            raise ValueError("Counts exceed int32 offsets")
        case = {"name": f"captured-{i}", "input_width": input_width, "output_width": output_width, **record}
        for key in ("input_width", "output_width"):
            if type(case[key]) is not int or case[key] <= 0 or case[key] % 8:
                raise ValueError(f"{key} must be a positive multiple of 8")
        cases.append(case)
    # Small independent edge cases also test interior/trailing empty groups and odd row counts.
    cases.extend(
        {"name": name, "counts": counts, "input_width": 128, "output_width": 96}
        for name, counts in (
            ("edge-skew-empty", [7, 33, 0, 1, 64, 0]),
            ("edge-single-active", [0, 0, 129, 0, 0, 0]),
            ("edge-all-empty", [0, 0, 0, 0, 0, 0]),
        )
    )
    return cases


def operands(case, seed):
    counts = case["counts"]
    total, experts = sum(counts), len(counts)
    k, n = case["input_width"], case["output_width"]
    generator = torch.Generator(device="cuda:0").manual_seed(seed)
    kwargs = {"device": "cuda:0", "dtype": torch.bfloat16, "generator": generator}
    x = torch.randn(total, k, **kwargs).requires_grad_(True)
    weight = (torch.randn(experts, k, n, **kwargs) / math.sqrt(k)).requires_grad_(True)
    bias = (torch.randn(experts, n, **kwargs) * 0.1).requires_grad_(True)
    dy = torch.randn(total, n, **kwargs)
    count_tensor = torch.tensor(counts, device="cuda:0", dtype=torch.int32)
    offsets = count_tensor.cumsum(0, dtype=torch.int32)
    eids = torch.repeat_interleave(torch.arange(experts, device="cuda:0"), count_tensor.long())
    return (x, weight, bias), dy, offsets, eids


def projection(kind, tensors, offsets, eids, tuned):
    x, weight, bias = tensors
    out = grouped_mm(x, weight, offs=offsets) if kind == "torch" else QuackGroupedMM.apply(x, weight, offsets, tuned)
    return out + MoEExpertBiasGather.apply(bias, eids)


@torch.no_grad()
def reference(tensors, dy, counts):
    """Independent per-expert fp32 accumulation, rounded at the baseline BF16 boundaries."""
    x, weight, bias = tensors
    y = x.new_empty((x.shape[0], weight.shape[-1]))
    dx, dw, db = torch.zeros_like(x), torch.zeros_like(weight), torch.zeros_like(bias)
    start = 0
    for expert, count in enumerate(counts):
        end = start + count
        if count:
            xx, ww, dd = x[start:end].float(), weight[expert].float(), dy[start:end].float()
            y[start:end] = (xx @ ww).to(x.dtype) + bias[expert]
            dx[start:end] = dd @ ww.T
            dw[expert] = xx.T @ dd
            db[expert] = dd.sum(0)
        start = end
    return y, dx, dw, db


def compare(actual, expected, counts, tolerance):
    errors = {}
    for name, got, want in zip(("output", "dx", "dw", "dbias"), actual, expected, strict=True):
        if not torch.isfinite(got).all() or not torch.isfinite(want).all():
            raise AssertionError(f"Nonfinite {name}")
        delta, ref = (got.float() - want.float()), want.float()
        relative_l2 = (delta.norm() / ref.norm().clamp_min(1e-20)).item()
        relative_max = (delta.abs().max() / ref.abs().max().clamp_min(1e-20)).item() if got.numel() else 0.0
        errors[name] = {"relative_l2": relative_l2, "max_error_over_reference_max": relative_max}
        if max(relative_l2, relative_max) > tolerance:
            raise AssertionError(f"{name} error {errors[name]} exceeds {tolerance}")
    for expert, count in enumerate(counts):
        if count == 0 and (torch.count_nonzero(actual[2][expert]) or torch.count_nonzero(actual[3][expert])):
            raise AssertionError(f"Empty expert {expert} has a nonzero weight/bias gradient")
    return errors


def check_case(tensors, dy, offsets, eids, case, args):
    reports = {}
    for gradient_name, gradient in (("random", dy), ("broadcast", dy.new_ones(()).expand_as(dy))):
        expected = reference(tensors, gradient, case["counts"])
        for kind in ("torch", "quack"):
            out = projection(kind, tensors, offsets, eids, args.quack_tuned)
            grads = torch.autograd.grad(out, tensors, gradient)
            reports[f"{kind}-{gradient_name}"] = compare((out, *grads), expected, case["counts"], args.tolerance)
    return reports


def measure(kind, tensors, dy, offsets, eids, args):
    def step():
        out = projection(kind, tensors, offsets, eids, args.quack_tuned)
        # No accumulated .grad buffers: identical full forward/backward allocation policy on both sides.
        torch.autograd.grad(out, tensors, dy)

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    baseline_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    gpu_ms, wall_ms = [], []
    start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(args.iterations):
        start_time = time.perf_counter()
        start_event.record()
        step()
        end_event.record()
        end_event.synchronize()
        wall_ms.append((time.perf_counter() - start_time) * 1000)
        gpu_ms.append(start_event.elapsed_time(end_event))
    return {
        "gpu_ms": gpu_ms,
        "wall_ms": wall_ms,
        "median_gpu_ms": statistics.median(gpu_ms),
        "median_wall_ms": statistics.median(wall_ms),
        "baseline_allocated_bytes": baseline_bytes,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "incremental_peak_bytes": torch.cuda.max_memory_allocated() - baseline_bytes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image", required=True, help="Exact runtime image digest, recorded as supplied")
    parser.add_argument("--input-width", type=int, default=2880)
    parser.add_argument("--output-width", type=int, default=2880)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tolerance", type=float, default=0.02)
    parser.add_argument(
        "--quack-tuned", action="store_true", help="Autotune during correctness/warmup; default untuned"
    )
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("2", "2,3"):
        parser.error("Set CUDA_VISIBLE_DEVICES=2 or 2,3; this script uses logical cuda:0 only")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("Single process only; do not launch with torchrun")
    if min(args.warmup, args.iterations, args.repeats) < 1 or not 0 < args.tolerance <= 0.05:
        parser.error("Positive warmup/iterations/repeats and 0 < tolerance <= 0.05 required")
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error("Write results outside the repository")
    if args.output.exists():
        parser.error("Output already exists; choose a fresh path")
    cases = read_cases(args.counts_json, args.input_width, args.output_width)
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    report = {
        "scope": "one BF16 projection + separate Halo bias, full forward/dX/dW/dbias; synthetic values, captured counts",
        "includes": [
            "QuACK int32 leading-zero prefix",
            "broadcast-gradient normalization",
            "autograd and allocations",
        ],
        "excludes": ["GLU", "packing", "routing/sort", "communication", "optimizer", "model/checkpoint loading"],
        "image_caller_supplied": args.image,
        "code_sha256": {
            path.relative_to(Path(__file__).resolve().parents[2]).as_posix(): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in (
                Path(__file__).resolve(),
                Path(inspect.getfile(grouped_mm)).resolve(),
                Path(inspect.getfile(MoEExpertBiasGather)).resolve(),
            )
        },
        "gpu_timer_scope": "CUDA event interval includes host submission gaps; not summed kernel duration",
        "counts_path": str(args.counts_json.resolve()),
        "counts_sha256": hashlib.sha256(args.counts_json.read_bytes()).hexdigest(),
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "logical_device": 0,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "quack": importlib.metadata.version("quack-kernels"),
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "cases": [],
    }
    for case in cases:
        print(f"Checking {case['name']}: counts={case['counts']}", flush=True)
        tensors, dy, offsets, eids = operands(case, args.seed)
        result = {"case": case, "checks": check_case(tensors, dy, offsets, eids, case, args), "rounds": []}
        for repeat in range(args.repeats):
            order = ("torch", "quack") if repeat % 2 == 0 else ("quack", "torch")
            measurements = {kind: measure(kind, tensors, dy, offsets, eids, args) for kind in order}
            result["rounds"].append({"order": order, **measurements})
            print(json.dumps({"case": case["name"], "repeat": repeat, **measurements}), flush=True)
        report["cases"].append(result)
        del tensors, dy, offsets, eids
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {args.output}; projection measurements only, no SFT performance claim.", flush=True)


if __name__ == "__main__":
    main()
