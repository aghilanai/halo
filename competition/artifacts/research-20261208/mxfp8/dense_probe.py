"""External native MXFP8 dense study, no model patch; TorchAO BSD-3-Clause APIs.
RCEIL block32 E4M3 in all quantized operands, BF16 masters/outputs. GPU2 only.
"""
import argparse
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

import torch
from torchao.prototype.mx_formats.config import (
    MXFP8Dim0CastKernelChoice as C0, MXFP8Dim1CastKernelChoice as C1,
    ScaleCalculationMode as Scale,
)
from torchao.prototype.mx_formats.mx_linear import mx_mm
from torchao.prototype.mx_formats.mx_tensor import MXTensor
from torchao.prototype.mx_formats.utils import _to_mxfp8_dim1_kernel_wrapper
from torchao.quantization.quantize_.common import KernelPreference as KP

sys.path.insert(0, '/runs/four-gpu/mxfp8')
from bench import errors, evaluate


def quant(x, emulated=False):
    return MXTensor.to_mx(x, torch.float8_e4m3fn, 32, Scale.RCEIL,
        KP.EMULATED if emulated else KP.AUTO,
        mxfp8_dim0_cast_kernel_choice=C0.TORCH if emulated else C0.TRITON)


def dim1(x, emulated=False):
    if emulated:
        return quant(x.T.contiguous(), True)
    return _to_mxfp8_dim1_kernel_wrapper(x, 32, torch.float8_e4m3fn,
        x.dtype, KP.AUTO, C1.CUDA, Scale.RCEIL)


class Mixed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, recipe, emulated):
        ctx.save_for_backward(x,w)
        ctx.recipe,ctx.emulated=recipe,emulated
        return torch.mm(quant(x,emulated),quant(w,emulated).t())

    @staticmethod
    def backward(ctx, dy):
        x,w=ctx.saved_tensors
        if ctx.recipe=='forward_only':
            dx=dy@w
        else:
            dx=torch.mm(quant(dy,ctx.emulated),dim1(w,ctx.emulated).t())
        dw=dy.T@x
        return dx,dw,None,None


def apply(x,w,recipe,emulated=False):
    if recipe=='bf16':return torch.nn.functional.linear(x,w)
    if recipe=='full_mx':
        return mx_mm.apply(x,w,torch.float8_e4m3fn,torch.float8_e4m3fn,
            torch.float8_e4m3fn,32,KP.EMULATED if emulated else KP.AUTO,
            C0.TORCH if emulated else C0.TRITON,
            C1.TORCH if emulated else C1.CUDA,Scale.RCEIL)
    return Mixed.apply(x,w,recipe,emulated)


def event_time(fn):
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start=time.perf_counter();a.record();fn();b.record();b.synchronize()
    return {'event_ms':a.elapsed_time(b),'wall_ms':(time.perf_counter()-start)*1000}


def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--shapes',nargs='+',default=['2048,2560,151936','8192,2560,151936','16384,2560,9728'])
    p.add_argument('--recipes',nargs='+',default=['full_mx','hp_dw','forward_only'])
    p.add_argument('--samples',type=int,default=6);p.add_argument('--max-seconds',type=int,default=300)
    p.add_argument('--oracle',action='store_true')
    args=p.parse_args()
    if args.output.exists():raise ValueError('Fresh output required')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    result={'status':'started','cases':[], 'recipe':'E4M3/RCEIL/block32/BF16 masters and outputs',
      'scope':'Synthetic dense projection, includes casts/layout/all backward; not full-model loss parity',
      'license':'Imports installed TorchAO BSD-3-Clause; no vendored implementation changes',
      'source_sha256':{str(Path(__file__)):hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
      'torch':torch.__version__,'torchao':__import__('torchao').__version__,
      'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES')}
    for obj in (mx_mm, MXTensor, _to_mxfp8_dim1_kernel_wrapper):
        path=Path(inspect.getfile(obj));result['source_sha256'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    def save():args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    if not args.gpu:
        torch.manual_seed(42)
        x=torch.randn(32,64,dtype=torch.bfloat16);w=torch.randn(96,64,dtype=torch.bfloat16)
        dy=torch.randn(32,96,dtype=torch.bfloat16)
        ref=evaluate(lambda a,b:apply(a,b,'bf16'),x,w,dy)
        cand=evaluate(lambda a,b:apply(a,b,'forward_only',True),x,w,dy)
        assert torch.equal(cand[1],ref[1]) and torch.equal(cand[2],ref[2])
        assert not torch.cuda.is_initialized()
        result['status']='cpu_passed';save();print(result['status']);return
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='2' and torch.cuda.device_count()==1
    torch.cuda.set_device(0);torch.manual_seed(42)
    result['gpu']=torch.cuda.get_device_name();result['capability']=torch.cuda.get_device_capability()
    deadline=time.monotonic()+args.max_seconds
    try:
        for shape in args.shapes:
            if time.monotonic()>deadline:result['status']='budget_exhausted';break
            m,k,n=map(int,shape.split(','))
            assert m%32==k%32==n%32==0
            row={'m':m,'k':k,'n':n,'forward_flops':2*m*k*n,'forward_backward_flops':6*m*k*n,
                 'bf16_three_gemm_minimum_logical_bytes':6*(m*k+k*n+m*n),
                 'traffic_note':'Logical lower bound only; no measured DRAM/L2 or roofline attainment',
                 'recipes':{}}
            result['cases'].append(row);save()
            x=torch.randn(m,k,device='cuda',dtype=torch.bfloat16)*.3
            w=torch.randn(n,k,device='cuda',dtype=torch.bfloat16)/math.sqrt(k)
            dy=torch.randn(m,n,device='cuda',dtype=torch.bfloat16)*1e-5
            ref=evaluate(lambda a,b:apply(a,b,'bf16'),x,w,dy)
            for recipe in args.recipes:
                vals=evaluate(lambda a,b:apply(a,b,recipe),x,w,dy)
                item={'vs_bf16':{nm:errors(v,r) for nm,v,r in zip(('forward','dgrad','wgrad'),vals,ref)}}
                row['recipes'][recipe]=item
                if args.oracle:
                    oracle=evaluate(lambda a,b:apply(a,b,recipe,True),x,w,dy)
                    item['vs_same_recipe_emulation']={nm:errors(v,r) for nm,v,r in zip(('forward','dgrad','wgrad'),vals,oracle)}
                    del oracle
                assert all(v['nonfinite_pairs']==0 for v in item['vs_bf16'].values())
                if recipe=='forward_only':assert torch.equal(vals[1],ref[1])
                if recipe in ('hp_dw','forward_only'):assert torch.equal(vals[2],ref[2])
                del vals;save()
            del ref
            recipes=['bf16']+args.recipes
            fns={r:(lambda recipe=r:evaluate(lambda a,b:apply(a,b,recipe),x,w,dy)) for r in recipes}
            for fn in fns.values():
                for _ in range(3):fn()
            torch.cuda.synchronize()
            row['timing_samples']={r:[] for r in recipes};row['order']=[]
            for repeat in range(args.samples):
                order=recipes if repeat%2==0 else list(reversed(recipes))
                row['order'].append(order)
                for recipe in order:row['timing_samples'][recipe].append(event_time(fns[recipe]))
            row['median_event_ms']={r:statistics.median(t['event_ms'] for t in ts) for r,ts in row['timing_samples'].items()}
            row['timing_note']='Alternating forward/reverse recipe order, synchronized API window; submission gaps included. CPU contention possible; GPU0 has another independent experiment.'
            save();del fns,x,w,dy
        else:result['status']='completed'
    except BaseException as e:
        result.update(status='failed',error=f'{type(e).__name__}: {e}');save();raise
    save();print(json.dumps({'status':result['status'],'medians':[r.get('median_event_ms') for r in result['cases']]}))

if __name__=='__main__':main()
