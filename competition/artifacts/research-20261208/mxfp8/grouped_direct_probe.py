"""Installed CUDA columnwise and Triton rowwise quantizers directly consume Halo RHS.
External research only. Original installed/grouped benchmark files stay unchanged.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import torch
import triton
import triton.language as tl

sys.path.insert(0,'/runs/four-gpu/mxfp8')
import adapter
from bench import errors,evaluate,counts_for,logical_ledger
from halo.kernels.grouped_mm import grouped_mm

@triton.jit
def transpose_words(X,Y,K:tl.constexpr,N:tl.constexpr,BK:tl.constexpr,BN:tl.constexpr):
    e=tl.program_id(0)
    k=tl.program_id(1)*BK+tl.arange(0,BK)
    n=tl.program_id(2)*BN+tl.arange(0,BN)
    value=tl.load(X+e*K*N+k[:,None]*N+n[None,:],(k[:,None]<K)&(n[None,:]<N),other=0)
    tl.store(Y+e*K*N+n[None,:]*K+k[:,None],value,(k[:,None]<K)&(n[None,:]<N))

class Relayout(torch.autograd.Function):
    @staticmethod
    def forward(ctx,w):
        assert w.dtype==torch.bfloat16 and w.is_contiguous() and w.ndim==3
        e,k,n=w.shape
        out=torch.empty((e,n,k),dtype=w.dtype,device=w.device)
        transpose_words[(e,triton.cdiv(k,32),triton.cdiv(n,128))](w.view(torch.uint16),out.view(torch.uint16),k,n,32,128,num_warps=8)
        return out.transpose(-2,-1)
    @staticmethod
    def backward(ctx,dy):return dy

class DirectMX(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,offs):
        ao=adapter.AO
        xq,xs=ao._extract_or_quantize_dim0(x,32,adapter.KernelPreference.AUTO,adapter.ScaleCalculationMode.RCEIL)
        wq,ws=ao.mxfp8_quantize_cuda_3d(w,block_size=32,scaling_mode='rceil')
        xs=ao.mx_block_rearrange_2d_M_groups_cuda(xs,offs)
        ws=ao.triton_mx_block_rearrange_per_group_3d(ws.transpose(-2,-1))
        ctx.save_for_backward(x,w,offs)
        return torch._scaled_grouped_mm(xq,wq,xs,ws,offs=offs,out_dtype=torch.bfloat16)
    @staticmethod
    def backward(ctx,dy):
        x,w,offs=ctx.saved_tensors;ao=adapter.AO
        dq,ds=ao._extract_or_quantize_dim0(dy,32,adapter.KernelPreference.AUTO,adapter.ScaleCalculationMode.RCEIL)
        wq,ws=ao._extract_or_quantize_dim0(w,32,adapter.KernelPreference.AUTO,adapter.ScaleCalculationMode.RCEIL)
        ds=ao.mx_block_rearrange_2d_M_groups_cuda(ds,offs)
        ws=ao.triton_mx_block_rearrange_per_group_3d(ws)
        dx=torch._scaled_grouped_mm(dq,wq.transpose(-2,-1),ds,ws,offs=offs,out_dtype=torch.bfloat16)
        dw=torch._grouped_mm(dy.transpose(-2,-1),x,offs=offs,out_dtype=torch.bfloat16).transpose(-2,-1)
        return dx,dw,None

def candidate(x,w,offs,emulated=False):
    adapter.validate_metadata(x,w,offs)
    if emulated:raise ValueError('Use original recipe oracle')
    return DirectMX.apply(x,w,offs)

def time_fn(fn):
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    t=time.perf_counter();a.record();fn();b.record();b.synchronize()
    return {'event_ms':a.elapsed_time(b),'wall_ms':(time.perf_counter()-t)*1000}

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--rpe',nargs='+',type=int,default=[2048,8192]);p.add_argument('--pattern',default='uniform')
    args=p.parse_args();assert not args.output.exists()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='2' and torch.cuda.device_count()==1
    torch.manual_seed(42);torch.cuda.set_device(0)
    result={'status':'started','cases':[],'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'old_adapter':adapter.provenance(),'cuda_visible_devices':'2','gpu':torch.cuda.get_device_name(),
        'scope':'Same mathematical RCEIL HP-dW recipe, swapped native weight quantizer orientations; no BF16 RHS transpose. No training quality improvement is implied.'}
    def save():args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    # Exhaustive BF16 payloads: no numerical casts, preserve NaNs and signed zeros.
    bits=torch.arange(65536,dtype=torch.int32,device='cuda').to(torch.uint16).reshape(1,256,256)
    copied=Relayout.apply(bits.view(torch.bfloat16))
    assert torch.equal(copied.contiguous().view(torch.uint16),bits)
    result['all_bf16_payloads_exact']=True;save()
    for rpe in args.rpe:
        counts=counts_for(rpe,args.pattern);e,k,n=32,2880,2880;m=sum(counts)
        x=torch.randn(m,k,device='cuda',dtype=torch.bfloat16)*.3
        w=torch.randn(e,k,n,device='cuda',dtype=torch.bfloat16)/math.sqrt(k)
        dy=torch.randn(m,n,device='cuda',dtype=torch.bfloat16)*1e-5
        offs=torch.tensor(counts,device='cuda',dtype=torch.int32).cumsum(0).to(torch.int32)
        old=lambda a,b:adapter.apply(a,b,offs,'mx_wgrad_bf16')
        new=lambda a,b:candidate(a,b,offs)
        bf=lambda a,b:grouped_mm(a,b,offs=offs)
        oldv=evaluate(old,x,w,dy);newv=evaluate(new,x,w,dy);bfv=evaluate(bf,x,w,dy)
        row={'m':m,'k':k,'n':n,'counts':counts,'ledger':logical_ledger(m,k,n,e),
          'vs_same_recipe':{a:errors(b,c) for a,b,c in zip(('forward','dgrad','wgrad'),newv,oldv)},
          'vs_bf16':{a:errors(b,c) for a,b,c in zip(('forward','dgrad','wgrad'),newv,bfv)},
          'exact_same_recipe':[torch.equal(a,b) for a,b in zip(newv,oldv)]}
        result['cases'].append(row);save();assert row['exact_same_recipe'][2] and all(v['nonfinite_pairs']==0 for v in row['vs_same_recipe'].values())
        del newv,oldv,bfv
        fns={'bf16':lambda:evaluate(bf,x,w,dy),'old_mx':lambda:evaluate(old,x,w,dy),'direct_mx':lambda:evaluate(new,x,w,dy)}
        for fn in fns.values():
            for _ in range(3):fn()
        torch.cuda.synchronize();row['timing']={k:[] for k in fns};names=list(fns)
        for i in range(8):
            for name in names if i%2==0 else names[::-1]:row['timing'][name].append(time_fn(fns[name]))
        row['median_ms']={k:statistics.median(t['event_ms'] for t in ts) for k,ts in row['timing'].items()};save()
        del fns,x,w,dy,offs
    result['status']='completed';save();print([r['median_ms'] for r in result['cases']])

if __name__=='__main__':main()
