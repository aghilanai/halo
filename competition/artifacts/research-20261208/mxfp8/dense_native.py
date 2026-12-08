"""External, opt-in native MXFP8 dense primitive. No global patch/weight mutation.
Uses installed TorchAO BSD-3-Clause APIs. RCEIL E4M3 block32; BF16 master and output.
Do not infer loss parity from primitive agreement; keep model-level quality gates.
"""
import hashlib
import inspect
from pathlib import Path
import torch
from torchao.prototype.mx_formats.config import MXFP8Dim0CastKernelChoice as C0, MXFP8Dim1CastKernelChoice as C1, ScaleCalculationMode as Scale
from torchao.prototype.mx_formats.mx_linear import mx_mm
from torchao.prototype.mx_formats.mx_tensor import MXTensor
from torchao.prototype.mx_formats.utils import _to_mxfp8_dim1_kernel_wrapper
from torchao.quantization.quantize_.common import KernelPreference as KP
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


def _apply(x,w,recipe,emulated=False):
    if recipe=='bf16':return torch.nn.functional.linear(x,w)
    if recipe=='full_mx':
        return mx_mm.apply(x,w,torch.float8_e4m3fn,torch.float8_e4m3fn,
            torch.float8_e4m3fn,32,KP.EMULATED if emulated else KP.AUTO,
            C0.TORCH if emulated else C0.TRITON,
            C1.TORCH if emulated else C1.CUDA,Scale.RCEIL)
    return Mixed.apply(x,w,recipe,emulated)


def mx_linear(x,weight,recipe='forward_only',*,emulated=False):
    if recipe not in ('full_mx','hp_dw','forward_only'):raise ValueError('Explicit tested recipe required')
    if x.ndim<2 or weight.ndim!=2 or x.shape[-1]!=weight.shape[1]:raise ValueError('Expected [...,K] @ [N,K].T')
    if x.dtype!=torch.bfloat16 or weight.dtype!=torch.bfloat16:raise ValueError('BF16 masters/activations only')
    if x.device!=weight.device or not x.is_contiguous() or not weight.is_contiguous():raise ValueError('Same-device contiguous operands required')
    flat=x.view(-1,x.shape[-1]);m,k=flat.shape;n=weight.shape[0]
    if min(m,k,n)==0 or any(z%32 for z in (m,k,n)):raise ValueError('Nonempty dimensions divisible32 required; no hidden padding')
    if not emulated and (x.device.type!='cuda' or torch.cuda.get_device_capability(x.device)!=(10,0)):
        raise ValueError('Native path gated to tested SM100; no emulation fallback')
    return _apply(flat,weight,recipe,emulated).view(*x.shape[:-1],n)

def provenance():
    import torchao
    out={'torch':torch.__version__,'torchao':torchao.__version__,'recipe':'RCEIL/E4M3/block32/BF16 masters and output','source_sha256':{}}
    for obj in (mx_mm,MXTensor,_to_mxfp8_dim1_kernel_wrapper,mx_linear):
        path=Path(inspect.getfile(obj));out['source_sha256'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    return out
