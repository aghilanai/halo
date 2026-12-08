"""Full CuTeMoK BF16 forward/backward versus Halo's actual EP1 Qwen3 expert layer.
Synthetic fixed routes isolate dispatch/expert/combine; router projection/optimizer are excluded.
Research dependencies, native-layout upper bound and conversion-inclusive path reported separately.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from bootstrap import load
load()
import torch
import torch.distributed as dist
from cudnn.moe_ep.cutemok import CuteMoKConfig, cutemok_prepare, cutemok_forward, cutemok_backward
sys.path.insert(0,'/workspace')
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.families.qwen3 import EPQwen3MoELayer
from transformers import Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock


def errors(got,want):
    d=got.detach().float()-want.detach().float();r=want.detach().float()
    return {'exact':torch.equal(got,want),'finite':bool(torch.isfinite(got).all()),'relative_l1':float(d.abs().sum()/r.abs().sum().clamp_min(1e-30)),'relative_l2':float(d.norm()/r.norm().clamp_min(1e-30)),'max_abs':float(d.abs().max()),'different':int(torch.count_nonzero(d))}


class Experiment:
    def __init__(self,args):
        self.args=args;self.h=2048;self.i=768;self.e=128;self.k=8;self.t=args.tokens
        config=Qwen3MoeConfig(**json.loads((HERE/'qwen3-30b-config.json').read_text()))
        with torch.device('cuda'):
            original=Qwen3MoeSparseMoeBlock(config).to(torch.bfloat16)
        with torch.no_grad():
            for name,p in original.named_parameters():
                p.normal_(0.,1/(self.i if 'down_proj' in name else self.h)**.5)
        ep=EPConfig(1,stage_world_size=1,nvlink_domain_size=1,experts_fsdp_managed=False)
        ep.finalize_expert_assignment(self.e)
        self.layer=EPQwen3MoELayer(original,ep)
        del original
        self.layer.train()
        self.gate=self.layer.gate_proj;self.up=self.layer.up_proj;self.down=self.layer.down_proj
        self.weights=self.convert_weights()
        self.x=torch.randn(self.t,self.h,device='cuda',dtype=torch.bfloat16).requires_grad_()
        self.dy=torch.randn_like(self.x)/self.h**.5
        self.rw=torch.randn(self.t,self.k,device='cuda',dtype=torch.float32).softmax(-1).requires_grad_()
        self.config=CuteMoKConfig(fwd_num_comm_sms=args.comm_sms,bwd_num_comm_sms=args.backward_comm_sms,minibatch_size=4096,macrobatch_size=65536,schedule_capacity_multiplier=2.)
        print('prepare CuTeMoK',flush=True);start=time.perf_counter()
        self.plan=cutemok_prepare(self.config,dist.group.WORLD,device=torch.device('cuda',0),max_tokens_per_rank=self.t,hidden_size=self.h,intermediate_size=self.i,num_local_experts=self.e,topk=self.k,has_shared=False,routed_precision='bf16')
        self.prepare_seconds=time.perf_counter()-start
        print('prepared',self.prepare_seconds,flush=True)
        self.layer._warm_expert_kernels(self.x.device,self.x.dtype,self.h,self.k)
        torch.cuda.synchronize()

    def convert_weights(self):
        return tuple(w.detach().transpose(1,2).contiguous() for w in (self.gate,self.up,self.down))

    def routes(self,kind):
        row=torch.arange(self.t,device='cuda',dtype=torch.int64)[:,None]
        if kind=='balanced':ids=(row+torch.arange(self.k,device='cuda'))%self.e
        elif kind=='skew':ids=torch.cat((torch.zeros_like(row),1+(row*7+torch.arange(7,device='cuda'))%127),1)
        else:raise ValueError(kind)
        self.ids=ids.contiguous()
        return torch.bincount(ids.flatten(),minlength=self.e).cpu().tolist()

    def halo(self):
        y=self.layer._dispatch_compute_combine(self.x,self.ids,self.rw,self.x.dtype)
        dx,dr,dg,du,dd=torch.autograd.grad(y,(self.x,self.rw,self.gate,self.up,self.down),self.dy)
        return y,dx,dr,dg,du,dd

    def mok(self,convert=False):
        weights=self.convert_weights() if convert else self.weights
        # Canonical routes are int64 like Halo; charge the public MoK int32 conversion.
        ids=self.ids.to(torch.int32)
        # Halo casts routing coefficients to output BF16 before weighted unpermute.
        rw=self.rw.detach().to(torch.bfloat16).float()
        y,schedule,saved=cutemok_forward(self.x,ids,rw,None,None,None,*weights,plan=self.plan,config=self.config)
        grads=cutemok_backward(self.dy,self.x,rw,None,None,None,*weights,schedule,saved,plan=self.plan,config=self.config)
        # The reverse of Halo's FP32->BF16 route cast rounds this gradient too.
        dr=grads['d_router_weights'].to(torch.bfloat16).float()
        if convert:
            # Charge the conversion back to existing Halo parameter/gradient storage.
            dw=tuple(grads[name].transpose(1,2).contiguous() for name in ('d_w_routed_gate','d_w_routed_up','d_w_routed_down'))
            return (y,grads['d_x'],dr,*dw)
        return y,grads['d_x'],dr,grads['d_w_routed_gate'],grads['d_w_routed_up'],grads['d_w_routed_down']

    def align(self,out):
        return out[:3]+tuple(w.transpose(1,2) for w in out[3:])


def measure(fn,iterations):
    for _ in range(2):fn()
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();cuda_ms=[];wall_ms=[]
    for _ in range(iterations):
        a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
        start=time.perf_counter();a.record();fn();b.record();b.synchronize();wall_ms.append((time.perf_counter()-start)*1000);cuda_ms.append(a.elapsed_time(b))
    return {'cuda_ms':cuda_ms,'wall_ms':wall_ms,'median_cuda_ms':statistics.median(cuda_ms),'median_wall_ms':statistics.median(wall_ms),'peak_bytes':torch.cuda.max_memory_allocated()}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--tokens',type=int,default=4096);p.add_argument('--iterations',type=int,default=5);p.add_argument('--comm-sms',type=int,default=40);p.add_argument('--backward-comm-sms',type=int,default=28);p.add_argument('--output',type=Path,required=True);p.add_argument('--profile',action='store_true');args=p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='1';assert args.tokens>=512 and args.tokens%256==0
    if args.output.exists():raise FileExistsError(args.output)
    torch.cuda.set_device(0);torch.manual_seed(42)
    dist.init_process_group('nccl',store=dist.HashStore(),rank=0,world_size=1,device_id=torch.device('cuda',0))
    result={'scope':__doc__,'model':json.loads((HERE/'model-provenance.json').read_text()),'tokens':args.tokens,'comm_sms':{'forward':args.comm_sms,'backward':args.backward_comm_sms},'route_rounding':'BF16 values and gradients to match Halo','world_size':1,'dtype':'BF16','source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'cases':{},'status':'started'}
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    try:
        ex=Experiment(args);result['prepare_seconds']=ex.prepare_seconds
        result['architecture']={'hidden':ex.h,'intermediate':ex.i,'experts':ex.e,'topk':ex.k,'shared_experts':0,'halo_layer_type':type(ex.layer).__name__,'halo_glu':ex.layer._glu_combine_name()}
        for kind in ['balanced','skew']:
            counts=ex.routes(kind);print('case',kind,'counts',min(counts),max(counts),flush=True)
            baseline=ex.halo();native=ex.mok();aligned=ex.align(native)
            check={name:errors(got,want) for name,got,want in zip(['output','dx','drouter_weights','dgate','dup','ddown'],aligned,baseline)}
            replay=ex.mok();replay_check={str(i):errors(got,want) for i,(got,want) in enumerate(zip(replay,native))}
            converted=ex.mok(True)
            converted_check={name:errors(got,want) for name,got,want in zip(['output','dx','drouter_weights','dgate','dup','ddown'],converted,baseline)}
            converted_vs_native={str(i):errors(got,want) for i,(got,want) in enumerate(zip(converted,aligned))}
            del baseline,native,aligned,replay,converted
            if not all(c['finite'] for c in check.values()):
                result['cases'][kind]={'counts':counts,'checks':check,'replay_checks':replay_check}
                raise RuntimeError('Nonfinite fullMoK result; timing refused')
            if not all(c['exact'] for c in (*replay_check.values(),*converted_vs_native.values())):
                result['cases'][kind]={'counts':counts,'checks':check,'replay_checks':replay_check,'conversion_checks':converted_check,'conversion_vs_native':converted_vs_native}
                raise RuntimeError('MoK replay or conversion differs; timing refused')
            timings={name:measure(fn,args.iterations) for name,fn in [('halo',ex.halo),('mok_native_layout',ex.mok),('mok_halo_conversion',lambda:ex.mok(True))]}
            result['cases'][kind]={'counts':counts,'checks':check,'replay_checks':replay_check,'conversion_checks':converted_check,'conversion_vs_native':converted_vs_native,'exact_vs_halo':all(c['exact'] for c in check.values()),'finite':all(c['finite'] for c in check.values()),'timings':timings}
            args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result['cases'][kind]),flush=True)
        if args.profile:
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=False) as prof:
                for name,fn in [('halo',ex.halo),('mok_native',ex.mok)]:
                    with torch.profiler.record_function(name):fn()
                    torch.cuda.synchronize()
            prof.export_chrome_trace(str(args.output.with_suffix('.trace.json')))
        torch.cuda.synchronize();dist.barrier();del ex;gc.collect()
        result['status']='completed';args.output.write_text(json.dumps(result,indent=2)+'\n')
    except Exception as e:
        result['status']='failed';result['error']=repr(e);args.output.write_text(json.dumps(result,indent=2)+'\n');raise
    finally:dist.destroy_process_group()

if __name__=='__main__':main()
