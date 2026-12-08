"""Qwen3-4B BF16 causal GQA: installed FA4 versus forced cuDNN SDPA.
One GB200, B=1,Hq=32,Hkv=8,D=128. Includes layout views/output packing and full backward.
Synthetic post-RoPE inputs; no model throughput or quality claim.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from flash_attn.cute.interface import flash_attn_func

GATES = {'output_relative_l2_max': .02, 'gradient_relative_l2_max': .03, 'cosine_min': .999,
         'future_gradient_max_abs': 0.0}


def call(role, q, k, v):
    if role == 'fa4':
        y = flash_attn_func(q, k, v, causal=True, softmax_scale=128**-.5)
        # Installed FA4 b37 returns (output, LSE) even with return_lse=False.
        if isinstance(y, tuple):
            y = y[0]
    else:
        backend = SDPBackend.CUDNN_ATTENTION if role == 'cudnn' else SDPBackend.MATH
        with sdpa_kernel(backend):
            y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                v.transpose(1, 2), dropout_p=0., is_causal=True, scale=128**-.5, enable_gqa=True).transpose(1, 2)
    # The output-projection boundary requires contiguous [B,S,Hq*D].
    return y.contiguous()


def both(role, tensors, dy):
    y = call(role, *tensors)
    grads = torch.autograd.grad(y, tensors, dy)
    return (y, *grads)


def metric(a, b):
    af, bf = a.float().flatten(), b.float().flatten()
    d = af-bf
    return {'finite': bool(torch.isfinite(af).all()), 'relative_l2': float(d.norm()/bf.norm().clamp_min(1e-30)),
            'max_abs': float(d.abs().max()), 'cosine': float(F.cosine_similarity(af, bf, dim=0)),
            'exact': torch.equal(a, b)}


def oracle(tensors, dy):
    # FP32 mathematical causal GQA reference. The math backend may expand K/V;
    # this is an oracle only and never part of either timed implementation.
    inputs = tuple(x.detach().float().requires_grad_() for x in tensors)
    return both('math', inputs, dy.float())


def causal_probe(role):
    inputs = tuple(torch.randn(1, 128, h, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True)
                   for h in (32, 8, 8))
    y = call(role, *inputs)
    grads = torch.autograd.grad(y[:, :64].float().sum(), inputs)
    future = [float(g[:, 64:].abs().max()) for g in grads]
    altered = tuple(x.detach().clone() for x in inputs)
    for x in altered:
        x[:, 64:] += 3
    changed = call(role, *altered)
    return {'future_gradient_max_abs': future, 'prefix_output_exact': torch.equal(y[:, :64], changed[:, :64]),
            'passed': all(x == 0 for x in future) and torch.equal(y[:, :64], changed[:, :64])}


def timed(role, tensors, dy, iterations):
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    torch.cuda.synchronize()
    wall = time.perf_counter()
    for a, b in zip(starts, ends):
        a.record(); both(role, tensors, dy); b.record()
    torch.cuda.synchronize()
    wall = (time.perf_counter()-wall)*1000/iterations
    ms = [a.elapsed_time(b) for a, b in zip(starts, ends)]
    return {'cuda_ms': ms, 'median_cuda_ms': statistics.median(ms), 'amortized_wall_ms': wall}


def main():
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--iterations', type=int, default=20); args = p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42); torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    result = {'scope': __doc__, 'gates': GATES, 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'torch': torch.__version__, 'cudnn': torch.backends.cudnn.version(),
              'gpu': torch.cuda.get_device_name(), 'cases': {}, 'status': 'started',
              'timing_scope': 'GPU0 only, other node GPUs may be busy; operator experiment, not publication/E2E timing.'}
    def save(): (args.output/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    save()
    result['causal_probes'] = {role: causal_probe(role) for role in ('fa4', 'cudnn')}
    assert all(v['passed'] for v in result['causal_probes'].values())
    for seq in (1024, 4096, 8192):
        print('shape', seq, flush=True)
        tensors = tuple(torch.randn(1, seq, h, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True)
                        for h in (32, 8, 8))
        dy = torch.randn_like(tensors[0])
        outputs = {role: both(role, tensors, dy) for role in ('fa4', 'cudnn')}
        reference = oracle(tensors, dy)
        case = {'shape': [1, seq, 32, 8, 128], 'input_strides': [list(x.stride()) for x in tensors],
                'checks': {}, 'paired_difference': {}, 'timings': []}
        for role, values in outputs.items():
            checks = {name: metric(a, b) for name, a, b in zip(('output', 'dq', 'dk', 'dv'), values, reference)}
            case['checks'][role] = checks
            assert all(x['finite'] and x['relative_l2'] <= GATES['output_relative_l2_max' if name == 'output' else 'gradient_relative_l2_max']
                       and x['cosine'] >= GATES['cosine_min'] for name, x in checks.items()), checks
        case['paired_difference'] = {name: metric(a, b) for name, a, b in zip(('output', 'dq', 'dk', 'dv'), outputs['cudnn'], outputs['fa4'])}
        case['cudnn_autograd_node'] = type(outputs['cudnn'][0].grad_fn).__name__
        del outputs, reference
        for role in ('fa4', 'cudnn'):
            for _ in range(5): both(role, tensors, dy)
        for order in (('fa4', 'cudnn'), ('cudnn', 'fa4'), ('fa4', 'cudnn')):
            case['timings'].append({role: timed(role, tensors, dy, args.iterations) for role in order})
        case['median_cuda_ms'] = {role: statistics.median([x[role]['median_cuda_ms'] for x in case['timings']]) for role in ('fa4', 'cudnn')}
        case['cudnn_speed_ratio'] = case['median_cuda_ms']['fa4']/case['median_cuda_ms']['cudnn']
        if seq == 4096:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], record_shapes=True) as prof:
                for role in ('fa4', 'cudnn'):
                    with torch.profiler.record_function(role): both(role, tensors, dy)
                    torch.cuda.synchronize()
            prof.export_chrome_trace(str(args.output/'attention-4096.trace.json'))
            case['profile_events'] = [{'name': e.key, 'count': e.count, 'input_shapes': e.input_shapes} for e in prof.key_averages(group_by_input_shape=True)
                                      if any(s in e.key.lower() for s in ('cudnn', 'repeat', 'clone', 'contiguous', 'scaled_dot_product', 'flashattn'))]
        result['cases'][str(seq)] = case; save()
        print(json.dumps({'seq': seq, 'timings': case['median_cuda_ms'], 'speed_ratio': case['cudnn_speed_ratio']}), flush=True)
        del tensors, dy
    result['status'] = 'completed'; save()

if __name__ == '__main__': main()
