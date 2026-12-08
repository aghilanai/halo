"""Diagnostic resident shadow: identical actual gradients, independent Adam states.
No training forward is duplicated. This is deliberately timing-ineligible.
"""
import copy
import torch
import triton
import triton.language as tl
from halo.optimizers.adamw_bf16 import AdamWBF16

@triton.jit
def _bit_diff(A,B,OUT,N:tl.constexpr,BLOCK:tl.constexpr):
    block=tl.program_id(0);i=block*BLOCK+tl.arange(0,BLOCK)
    a=tl.load(A+i,i<N,other=0);b=tl.load(B+i,i<N,other=0)
    tl.store(OUT+block,tl.sum((a!=b).to(tl.int32),0))

def integer_view(x):
    assert x.is_contiguous()
    dtype={1:torch.int8,2:torch.int16,4:torch.int32,8:torch.int64}[x.element_size()]
    return x.detach().reshape(-1).view(dtype)

@torch.no_grad()
def compare_tensors(named):
    """One host transfer of per-tensor mismatch counts; no full-state CPU copies."""
    names=[];counts=[]
    for name,a,b in named:
        assert a.shape==b.shape and a.dtype==b.dtype and a.device==b.device,(name,a.shape,b.shape)
        names.append(name)
        if not a.numel():counts.append(torch.zeros((),device=a.device,dtype=torch.int64));continue
        ai,bi=integer_view(a),integer_view(b)
        if a.is_cuda:
            blocks=triton.cdiv(a.numel(),16384)
            out=torch.empty(blocks,device=a.device,dtype=torch.int32)
            _bit_diff[(blocks,)](ai,bi,out,a.numel(),16384)
            counts.append(out.sum(dtype=torch.int64))
        else:counts.append((ai!=bi).sum(dtype=torch.int64))
    values=torch.stack(counts).cpu().tolist() if counts else []
    return {'exact':all(x==0 for x in values),'tensor_count':len(names),
       'different_elements':sum(values),'mismatches':{n:int(v) for n,v in zip(names,values) if v}}

class ShadowOptimizer:
    def __init__(self,actual):
        assert type(actual) is AdamWBF16 and actual._grad_scale is None
        self.actual=actual;self.pairs=[];groups=[]
        for group in actual.param_groups:
            target={k:copy.deepcopy(v) for k,v in group.items() if k!='params'};target['params']=[]
            for name,p in zip(group['param_names'],group['params'],strict=True):
                q=torch.nn.Parameter(p.detach().clone(),requires_grad=p.requires_grad)
                target['params'].append(q);self.pairs.append((name,p,q))
            groups.append(target)
        self.by_actual_id={id(p):q for _,p,q in self.pairs}
        assert len(self.by_actual_id)==len(self.pairs)
        self.shadow=AdamWBF16(groups,use_triton=actual._use_triton)
        for _,p,q in self.pairs:
            if p in actual.state:
                self.shadow.state[q]={k:v.detach().clone() if isinstance(v,torch.Tensor) else copy.deepcopy(v) for k,v in actual.state[p].items()}
        self.initial=self.compare_state();assert self.initial['exact'],self.initial
    def copy_actual_gradients(self):
        for source,target in zip(self.actual.param_groups,self.shadow.param_groups,strict=True):
            for key,value in source.items():
                if key!='params':target[key]=copy.deepcopy(value)
        for _,p,q in self.pairs:
            if p.grad is None:q.grad=None
            elif q.grad is None:q.grad=p.grad.detach().clone()
            else:q.grad.copy_(p.grad)
        result=compare_tensors([(name,p.grad,q.grad) for name,p,q in self.pairs if p.grad is not None])
        assert result['exact'],result
        return result
    def clip(self,actual_parameters,max_norm,norm_type):
        ids=[id(p) for p in actual_parameters]
        assert len(ids)==len(set(ids)) and set(ids)==set(self.by_actual_id)
        # Stock norm reduces in model.parameters() order, not optimizer decay-group order.
        return torch.nn.utils.clip_grad_norm_([self.by_actual_id[i] for i in ids],max_norm,norm_type)
    def compare_state(self):
        tensors=[];scalar_checks={}
        for name,p,q in self.pairs:
            tensors.append((name+'/weight',p,q));a=self.actual.state.get(p,{});b=self.shadow.state.get(q,{})
            assert set(a)==set(b),(name,set(a),set(b))
            for key,value in a.items():
                if isinstance(value,torch.Tensor):tensors.append((name+'/'+key,value,b[key]))
                else:scalar_checks[name+'/'+key]=value==b[key]
        result=compare_tensors(tensors);result['scalar_state_exact']=all(scalar_checks.values())
        result['scalar_state_count']=len(scalar_checks);result['scalar_mismatches']=[k for k,v in scalar_checks.items() if not v]
        result['exact'] &= result['scalar_state_exact']
        return result

def validate_comparator(device):
    """Bounded bit-pattern checks before using a CUDA reduction as evidence."""
    checks={}
    for dtype in (torch.bfloat16,torch.float32):
        integer=torch.int16 if dtype==torch.bfloat16 else torch.int32
        for n in (0,1,16383,16384,16385,32771):
            bits=torch.arange(n,dtype=torch.int64).to(integer)
            if n:bits[0]=-1 # NaN payload, compared as raw integer bits
            a=bits.to(device).view(dtype);b=a.clone()
            equal=compare_tensors([('pattern',a,b)])
            assert equal['exact'] and equal['different_elements']==0
            if n:
                b.view(integer)[-1].bitwise_xor_(1)
                changed=compare_tensors([('pattern',a,b)])
                assert not changed['exact'] and changed['different_elements']==1
            checks[str(dtype)+'/'+str(n)]=True
    return checks
