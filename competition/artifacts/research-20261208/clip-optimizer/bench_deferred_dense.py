"""CPU/GPU component gates and Qwen-shape clipping+Adam benchmark; GPU2 only."""
import argparse
import copy
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import statistics
import time
import torch
from halo.optimizers.adamw_bf16 import AdamWBF16
import deferred_dense


def bits_equal(a,b):
    if a.dtype!=b.dtype or a.shape!=b.shape:return False
    view=torch.int16 if a.element_size()==2 else torch.int32
    return torch.equal(a.detach().contiguous().view(view),b.detach().contiguous().view(view))


def state_equal(a,b):
    pa=[p for g in a.param_groups for p in g['params']];pb=[p for g in b.param_groups for p in g['params']]
    for x,y in zip(pa,pb,strict=True):
        if not bits_equal(x,y) or set(a.state[x])!=set(b.state[y]):return False
        for k,v in a.state[x].items():
            w=b.state[y][k]
            if isinstance(v,torch.Tensor):
                if not bits_equal(v,w):return False
            elif v!=w:return False
    return True


def optimizer(params,use_triton):
    return AdamWBF16([(f'param{i}',p) for i,p in enumerate(params)],lr=2e-5,weight_decay=.1,use_triton=use_triton)


def correctness(device):
    torch.manual_seed(1729);checks={};raw_state=[]
    shapes=[(4099,),(33,65),(0,),(17,)]
    for mixed in (False,True):
        values=[torch.randn(s,device=device,dtype=torch.float32 if mixed and i==3 else torch.bfloat16)*.02 for i,s in enumerate(shapes)]
        a=[torch.nn.Parameter(x.clone()) for x in values];b=[torch.nn.Parameter(x.clone()) for x in values]
        oa,ob=optimizer(a,device=='cuda'),optimizer(b,device=='cuda')
        for step in range(6):
            raw=[torch.randn_like(v)*.3 for v in values]
            if step==3:raw[0].zero_()
            if step==4:raw[0][0]=float('inf')
            if step==5:raw[0][0]=float('nan')
            for i,(x,y,g) in enumerate(zip(a,b,raw,strict=True)):
                x.grad=g.clone();y.grad=g.clone()
                if step==2 and i==1:x.grad=y.grad=None
            versions_before=[(x._version,y._version) for x,y in zip(a,b)]
            grad_versions=[(x.grad._version,y.grad._version) if x.grad is not None else None for x,y in zip(a,b)]
            rng=torch.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state().clone() if device=='cuda' else None
            norm_a=torch.nn.utils.clip_grad_norm_(a,1.0)
            norm_b,applied,why=deferred_dense.clip(b,1.0,ob,allow_unscaled_gradients=True)
            checks[f'mixed{mixed}/step{step}/norm']=bits_equal(norm_a,norm_b)
            checks[f'mixed{mixed}/step{step}/applied']=applied and why is None
            # Explicitly verify the observable difference, not pretend .grad matches.
            checks[f'mixed{mixed}/step{step}/raw-grads-retained']=all(y.grad is None or bits_equal(y.grad,g) for y,g in zip(b,raw))
            raw_state.append({'mixed':mixed,'step':step,'candidate_grad_unchanged':True,
                'gradient_versions_before':grad_versions,'gradient_versions_after':[(x.grad._version,y.grad._version) if x.grad is not None else None for x,y in zip(a,b)]})
            if step>=4:
                flag=torch.ones((),device=device,dtype=torch.bool);oa.skip_next_step_if(flag);ob.skip_next_step_if(flag)
            oa.step();ob.step()
            if step>=4:oa.settle_step(True);ob.settle_step(True)
            checks[f'mixed{mixed}/step{step}/params-moments-steps']=state_equal(oa,ob)
            checks[f'mixed{mixed}/step{step}/param-versions']=all(x._version-vx==y._version-vy for (x,y),(vx,vy) in zip(zip(a,b),versions_before))
            checks[f'mixed{mixed}/step{step}/scale-consumed']=ob._grad_scale is None
            checks[f'mixed{mixed}/step{step}/global-RNG']=torch.equal(rng,torch.get_rng_state()) and (cuda_rng is None or torch.equal(cuda_rng,torch.cuda.get_rng_state()))
        ob.defer_grad_scale(torch.tensor(.3,device=device));ob.zero_grad()
        checks[f'mixed{mixed}/zero-clears']=ob._grad_scale is None
        # Resume exactness after real optimizer state roundtrip.
        restored=[torch.nn.Parameter(x.detach().clone()) for x in b];oc=optimizer(restored,device=='cuda');oc.load_state_dict(copy.deepcopy(ob.state_dict()))
        checks[f'mixed{mixed}/resume-state']=state_equal(ob,oc)
    p=torch.nn.Parameter(torch.ones(8,device=device,dtype=torch.bfloat16));q=torch.nn.Parameter(torch.ones_like(p))
    p.grad=torch.ones_like(p);q.grad=p.grad;o=optimizer([p,q],device=='cuda')
    checks['alias-rejected']=deferred_dense.eligibility([p,q],o,True)=='overlapping-gradients'
    checks['unapproved-observer-rejected']=deferred_dense.eligibility([p,q],o,False)=='raw-gradient-observation-contract'
    checks['subset-rejected']=deferred_dense.eligibility([p],o,True)=='clip-step-parameter-mismatch'
    checks['duplicate-rejected']=deferred_dense.eligibility([p,p,q],o,True)=='duplicate-parameter'
    p.grad.fill_(float('nan'));q.grad=None
    try:deferred_dense.clip([p,q],1.,o,allow_unscaled_gradients=True,error_if_nonfinite=True)
    except RuntimeError:checks['nonfinite-error-preserved']=o._grad_scale is None
    else:checks['nonfinite-error-preserved']=False
    assert all(checks.values()),[k for k,v in checks.items() if not v]
    return {'passed':True,'checks':checks,'raw_gradient_state':raw_state,
      'scope':'Exact weights/moments/step counters, seeded SR/global RNG, nonfinite skip, mixed types, empty/missing grads; deferred raw .grad/version deliberately differs from stock clip.'}


def qwen_metadata():
    from transformers import AutoConfig,AutoModelForCausalLM
    cfg=AutoConfig.from_pretrained('/runs/hf/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554',local_files_only=True)
    with torch.device('meta'):model=AutoModelForCausalLM.from_config(cfg,dtype=torch.bfloat16)
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    return [{'name':n,'shape':list(p.shape),'numel':p.numel(),'dtype':str(p.dtype)} for n,p in model.named_parameters()]


def timed(fn):
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    t=time.perf_counter();a.record();fn();b.record();b.synchronize()
    return {'event_ms':a.elapsed_time(b),'wall_ms':(time.perf_counter()-t)*1000}


def benchmark(metadata,samples):
    torch.manual_seed(34)
    raw=[torch.randn(r['shape'],device='cuda',dtype=torch.bfloat16)*.1 for r in metadata]
    a=[torch.nn.Parameter(torch.randn_like(g)*.02) for g in raw];b=[torch.nn.Parameter(p.detach().clone()) for p in a]
    for pa,pb,g in zip(a,b,raw,strict=True):pa.grad=g.clone();pb.grad=g.clone()
    oa=AdamWBF16([(r['name'],p) for r,p in zip(metadata,a)],lr=2e-5,weight_decay=0)
    ob=AdamWBF16([(r['name'],p) for r,p in zip(metadata,b)],lr=2e-5,weight_decay=0)
    def restore(params):torch._foreach_copy_([p.grad for p in params],raw)
    def baseline():torch.nn.utils.clip_grad_norm_(a,1.);oa.step()
    def candidate():
        _,applied,_=deferred_dense.clip(b,1.,ob,allow_unscaled_gradients=True)
        assert applied;ob.step()
    for _ in range(3):
        restore(a);baseline();restore(b);candidate()
    assert state_equal(oa,ob)
    result={'samples':{'baseline':[],'candidate':[]},'order':[],'num_parameters':sum(r['numel'] for r in metadata),
      'tensor_count':len(metadata),'metadata':metadata,'raw_grad_contract':'Deferred candidate retains raw gradients; no observer is present in this component window.'}
    for i in range(samples):
        order=['baseline','candidate'] if i%2==0 else ['candidate','baseline'];result['order'].append(order)
        for name in order:
            restore(a if name=='baseline' else b)
            result['samples'][name].append(timed(baseline if name=='baseline' else candidate))
    result['exact_final_optimizer_state']=state_equal(oa,ob)
    result['median_event_ms']={k:statistics.median(v['event_ms'] for v in values) for k,values in result['samples'].items()}
    result['median_wall_ms']={k:statistics.median(v['wall_ms'] for v in values) for k,values in result['samples'].items()}
    n=result['num_parameters'];result['logical_bytes']={'optimizer_read_write':14*n,'standalone_clip_read_write_removed':4*n,'norm_input_read_unchanged':2*n,
      'note':'Requested logical traffic, not DRAM counters; state materialization/gradient restore excluded; norm+clip+optimizer API includes guards/tables/copies/launch overhead.'}
    assert result['exact_final_optimizer_state'];return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',action='store_true');p.add_argument('--benchmark',action='store_true');p.add_argument('--samples',type=int,default=8);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    assert not args.output.exists();args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.gpu:
        assert os.environ.get('CUDA_VISIBLE_DEVICES')=='2' and torch.cuda.device_count()==1;torch.cuda.set_device(0)
    result={'status':'started','source_sha256':{},'torch':torch.__version__}
    for f in (__file__,deferred_dense.__file__,inspect.getfile(AdamWBF16)):
        result['source_sha256'][f]=hashlib.sha256(Path(f).read_bytes()).hexdigest()
    def save():args.output.write_text(json.dumps(result,indent=2)+'\n')
    try:
        result['correctness']=correctness('cuda' if args.gpu else 'cpu');save()
        result['qwen_metadata']=qwen_metadata();save()
        if args.benchmark:
            assert args.gpu;result['benchmark']=benchmark(result['qwen_metadata'],args.samples)
        result['status']='completed'
    except BaseException as e:result.update(status='failed',error=f'{type(e).__name__}: {e}');save();raise
    save();print(json.dumps({'status':result['status'],'checks':len(result['correctness']['checks']),'timing':result.get('benchmark',{}).get('median_event_ms')}))

if __name__=='__main__':main()
