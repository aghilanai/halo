"""Fresh single-GPU empirical memory/GEMM rates; logical traffic, not DRAM counters."""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def stream_copy(X, Y, N: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    tl.store(Y + i, tl.load(X + i, i < N, other=0), i < N)


@triton.jit
def stream_read(X, Y, N: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    v = tl.load(X + i, i < N, other=0).to(tl.float32)
    tl.store(Y + tl.program_id(0), tl.sum(v, 0))


def telemetry():
    fields = 'index,uuid,name,temperature.gpu,power.draw,power.limit,clocks.current.sm,clocks.current.memory'
    p = subprocess.run(['nvidia-smi', '-i', '1', '--query-gpu=' + fields, '--format=csv'], capture_output=True, text=True, timeout=10)
    return {'time_ns': time.time_ns(), 'returncode': p.returncode, 'csv': p.stdout, 'stderr': p.stderr}


def measure(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    rounds = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        a.record()
        for _ in range(20):
            fn()
        b.record()
        b.synchronize()
        rounds.append({'cuda_ms': a.elapsed_time(b) / 20, 'wall_ms': (time.perf_counter() - start) * 1000 / 20})
    return {'rounds': rounds, 'median_cuda_ms': statistics.median(r['cuda_ms'] for r in rounds), 'median_wall_ms': statistics.median(r['wall_ms'] for r in rounds)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '1'
    torch.cuda.set_device(0)
    torch.manual_seed(42)
    props = torch.cuda.get_device_properties(0)
    report = {'status': 'running', 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'torch': torch.__version__, 'triton': triton.__version__, 'device': str(props), 'telemetry_before': telemetry(), 'cases': [], 'scope': 'Physical GPU1 only. Warm5, repeat5 x20calls. CUDA event includes submission gaps. Clock unlocked, other GPUs may be active. Logical requested bytes, not measured DRAM counters. Observed rates are supported reference points, not universal/vendor peaks. Copy two rotating source/destination pairs; each tensor exceeds L2. GEMM fixed inputs use backend default BF16 accumulation and preallocated BF16 output.'}
    def save():
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    def record(name, fn, bytes_, flops, **meta):
        t = measure(fn)
        t.update(name=name, logical_bytes=bytes_, flops=flops, **meta)
        t['effective_TB_s'] = bytes_ / t['median_cuda_ms'] / 1e9
        t['effective_PFLOP_s'] = flops / t['median_cuda_ms'] / 1e12
        report['cases'].append(t)
        save()
    save()
    try:
        for mib in (128, 256, 512, 1024):
            n = mib * 2**20 // 2
            xs = [torch.ones(n, dtype=torch.bfloat16, device='cuda') for _ in range(2)]
            ys = [torch.empty_like(x) for x in xs]
            sums = [torch.empty(triton.cdiv(n, 4096), dtype=torch.float32, device='cuda') for _ in xs]
            cursor = [0]
            def copy():
                j = cursor[0] % 2
                cursor[0] += 1
                stream_copy[(triton.cdiv(n, 4096),)](xs[j], ys[j], n, 4096)
            copy()
            torch.cuda.synchronize()
            assert torch.equal(xs[0], ys[0])
            record('bf16_triton_copy', copy, 4*n, 0, tensor_mib=mib, working_set_bytes=8*n, traffic='BF16 read+write, no special cache policy')
            def native_copy():
                j = cursor[0] % 2
                cursor[0] += 1
                ys[j].copy_(xs[j])
            record('bf16_torch_copy', native_copy, 4*n, 0, tensor_mib=mib, working_set_bytes=8*n, traffic='BF16 read+write')
            def read():
                j = cursor[0] % 2
                cursor[0] += 1
                stream_read[(triton.cdiv(n, 4096),)](xs[j], sums[j], n, 4096)
            cursor[0] = 0
            read()
            torch.cuda.synchronize()
            assert torch.equal(sums[0], torch.full_like(sums[0], 4096))
            record('bf16_read_reduce', read, 2*n+4*triton.cdiv(n,4096), n, tensor_mib=mib, working_set_bytes=4*n, traffic='BF16 read, FP32 block sum output; reduction cost included')
            del xs, ys, sums
        for m,k,n in [(4096,2560,9728),(16384,2560,9728),(8192,8192,8192),(16384,16384,16384)]:
            a = torch.randn((m,k), dtype=torch.bfloat16, device='cuda')
            b = torch.randn((k,n), dtype=torch.bfloat16, device='cuda')
            c = torch.empty((m,n), dtype=torch.bfloat16, device='cuda')
            record('bf16_gemm', lambda: torch.mm(a,b,out=c), 2*(m*k+k*n+m*n), 2*m*k*n, shape_mkn=[m,k,n], traffic='Logical A+B+C once, no claim of actual DRAM traffic', dtype='bfloat16')
            assert torch.isfinite(c).all().item()
            del a,b,c
        report['telemetry_after'] = telemetry()
        report['status'] = 'completed'
        save()
    except Exception as error:
        report['status'] = 'failed'
        report['error'] = repr(error)
        save()
        raise


if __name__ == '__main__':
    main()
