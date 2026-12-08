"""Isolated staged-BF16 vocabulary softcap fusion experiment; no Halo patch."""
import json
import time
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def forward_kernel(X, Y, Saved, N: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X+i, i<N, 0).to(tl.float32)
    a = (x/C).to(tl.bfloat16).to(tl.float32)
    b = libdevice.tanh(a).to(tl.bfloat16)
    y = (b.to(tl.float32)*C).to(tl.bfloat16)
    tl.store(Y+i, y, i<N)
    tl.store(Saved+i, b, i<N)


@triton.jit
def backward_kernel(G, Saved, DX, N: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(G+i, i<N, 0).to(tl.float32)
    b = tl.load(Saved+i, i<N, 0).to(tl.float32)
    g1 = (g*C).to(tl.bfloat16).to(tl.float32)
    square = (b*b).to(tl.bfloat16).to(tl.float32)
    derivative = (1.0-square).to(tl.bfloat16).to(tl.float32)
    g2 = (g1*derivative).to(tl.bfloat16).to(tl.float32)
    tl.store(DX+i, (g2/C).to(tl.bfloat16), i<N)


class FusedSoftcap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, c):
        assert x.is_contiguous() and x.dtype == torch.bfloat16 and x.is_cuda
        y, saved = torch.empty_like(x), torch.empty_like(x)
        forward_kernel[(triton.cdiv(x.numel(),1024),)](x,y,saved,x.numel(),c,1024,enable_fp_fusion=False)
        ctx.save_for_backward(saved)
        ctx.c=c
        return y

    @staticmethod
    def backward(ctx, grad):
        saved, = ctx.saved_tensors
        grad=grad.contiguous()
        dx=torch.empty_like(saved)
        backward_kernel[(triton.cdiv(dx.numel(),1024),)](grad,saved,dx,dx.numel(),ctx.c,1024,enable_fp_fusion=False)
        return dx,None


def eager(x):
    return torch.tanh(x/30.0)*30.0


def fused(x):
    return FusedSoftcap.apply(x,30.0)


def time_op(fn,x,g):
    def run():
        y=fn(x)
        torch.autograd.grad(y,x,g)
    for _ in range(5):run()
    torch.cuda.synchronize()
    return triton.testing.do_bench(run,warmup=50,rep=200)


def main():
    torch.manual_seed(42)
    torch.cuda.set_device(0)
    records=[]
    for size in [17,1024*256,1024*262144,4096*262144]:
        x=(torch.randn(size,device='cuda',dtype=torch.bfloat16)*40).requires_grad_()
        grad=torch.randn_like(x)
        y0=eager(x);dx0=torch.autograd.grad(y0,x,grad)[0]
        y1=fused(x);dx1=torch.autograd.grad(y1,x,grad)[0]
        record={'elements':size,'forward_equal':torch.equal(y0,y1),'backward_equal':torch.equal(dx0,dx1),'forward_mismatches':int((y0!=y1).sum()),'backward_mismatches':int((dx0!=dx1).sum()),'forward_max_abs':float((y0.float()-y1.float()).abs().max()),'backward_max_abs':float((dx0.float()-dx1.float()).abs().max())}
        del y0,y1,dx0,dx1
        if size>=1024*256:
            record['eager_ms']=time_op(eager,x,grad)
            record['fused_ms']=time_op(fused,x,grad)
            record['speedup']=record['eager_ms']/record['fused_ms']
            # Fwd: read x, write y + saved; bwd: read grad+saved, write dx.
            record['fused_logical_bytes']=size*12
            record['fused_logical_TB_s']=size*12/(record['fused_ms']*1e9)
        records.append(record)
        print(json.dumps(record),flush=True)
        del x,grad
    out={'gpu':torch.cuda.get_device_name(),'torch':str(torch.__version__),'time':time.time(),'scope':'isolated softcap forward+backward; not model training','records':records}
    Path('/research/results.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':main()
