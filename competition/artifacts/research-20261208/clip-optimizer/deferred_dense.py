"""External dense clipping experiment using the existing AdamWBF16 kernel.

This is intentionally NOT a universal clip_grad_norm_ replacement: deferred scaling
leaves .grad and its version counter unchanged until zero_grad. A caller must prove
there is no consumer expecting clipped gradients between clipping and zero_grad.
Stock norm/coefficient/nonfinite behavior is retained. No norm precision change.
"""
import torch
from torch.distributed.tensor import DTensor
from halo.optimizers.adamw_bf16 import AdamWBF16


def eligibility(parameters,optimizer,allow_unscaled_gradients):
    if not allow_unscaled_gradients:return 'raw-gradient-observation-contract'
    if not isinstance(optimizer,AdamWBF16):return 'optimizer'
    if optimizer._grad_scale is not None:return 'already-deferred'
    params=[p for p in parameters if p.grad is not None]
    stepped=[p for g in optimizer.param_groups for p in g['params'] if p.grad is not None]
    ids=[id(p) for p in params];sids=[id(p) for p in stepped]
    if len(ids)!=len(set(ids)) or len(sids)!=len(set(sids)):return 'duplicate-parameter'
    if set(ids)!=set(sids):return 'clip-step-parameter-mismatch'
    if not params:return 'no-gradients'
    grads=[p.grad for p in params]
    if any(isinstance(p,DTensor) or isinstance(p.grad,DTensor) for p in params):return 'distributed-unvalidated'
    if any(g.layout!=torch.strided or not g.is_contiguous() for g in grads):return 'gradient-layout'
    if any(g.dtype not in (torch.bfloat16,torch.float32) for g in grads):return 'gradient-dtype'
    if len({g.device for g in grads})!=1:return 'multiple-devices'
    # Distinct Parameters can share gradient storage; stock foreach may multiply it
    # repeatedly. Deferring once per optimizer load must not silently change that.
    intervals=sorted((g.data_ptr(),g.data_ptr()+g.numel()*g.element_size()) for g in grads if g.numel())
    if any(a[1]>b[0] for a,b in zip(intervals,intervals[1:])):return 'overlapping-gradients'
    return None


@torch.no_grad()
def clip(parameters,max_norm,optimizer,*,allow_unscaled_gradients=False,norm_type=2.,error_if_nonfinite=False,foreach=None):
    params=list(parameters)
    reason=eligibility(params,optimizer,allow_unscaled_gradients)
    if reason=='already-deferred':raise RuntimeError('A scale is already pending; refusing double clipping')
    if reason is not None:
        norm=torch.nn.utils.clip_grad_norm_(params,max_norm,norm_type,error_if_nonfinite,foreach)
        return norm,False,reason
    grads=[p.grad for p in params if p.grad is not None]
    norm=torch.nn.utils.get_total_norm(grads,norm_type,error_if_nonfinite,foreach)
    # Deliberately does NOT use Halo EP clip_coefficient (nan_to_num differs).
    coefficient=torch.clamp(float(max_norm)/(norm+1e-6),max=1.0)
    optimizer.defer_grad_scale(coefficient)
    return norm,True,None
