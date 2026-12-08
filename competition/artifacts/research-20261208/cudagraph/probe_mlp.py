import copy,json,os,time
from pathlib import Path
import torch
from types import SimpleNamespace
from liger_kernel.transformers.swiglu import LigerSwiGLUMLP
assert os.environ['CUDA_VISIBLE_DEVICES']=='3'
torch.manual_seed(42)
m=LigerSwiGLUMLP(SimpleNamespace(hidden_size=2560,intermediate_size=9728,hidden_act='silu')).cuda().bfloat16();g=copy.deepcopy(m)
x=torch.randn(1,4096,2560,device='cuda',dtype=torch.bfloat16,requires_grad=True);dy=torch.randn_like(x)
sample=torch.empty_like(x,requires_grad=True)
t0=time.monotonic();torch.cuda.make_graphed_callables(g,(sample,));capture_s=time.monotonic()-t0
checks=[]
for i in range(4):
 with torch.no_grad():
  x.normal_()
  for a,b in zip(m.parameters(),g.parameters()):a.add_(0.001);b.copy_(a)
 a=m(x);b=g(x)
 da=torch.autograd.grad(a,(x,*m.parameters()),dy);db=torch.autograd.grad(b,(x,*g.parameters()),dy)
 checks.append({'iteration':i,'output_exact':torch.equal(a,b),'grad_exact':[torch.equal(u,v) for u,v in zip(da,db)],'grad_max_abs':[float((u.float()-v.float()).abs().max()) for u,v in zip(da,db)]})
def run(module):
 y=module(x);return torch.autograd.grad(y,(x,*module.parameters()),dy)
results=[]
for i in range(3):
 for name,mod in [('eager',m),('graph',g)][::(-1 if i==1 else 1)]:
  for _ in range(5):run(mod)
  torch.cuda.synchronize();s=torch.cuda.Event(enable_timing=True);e=torch.cuda.Event(enable_timing=True);t=time.monotonic();s.record()
  for _ in range(30):run(mod)
  e.record();e.synchronize();results.append({'repeat':i,'role':name,'cuda_ms':s.elapsed_time(e)/30,'wall_ms':(time.monotonic()-t)*1000/30})
out={'checks':checks,'timing':results,'capture_s':capture_s,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'scope':'component F+B including input-gradient/output-gradient copies; concurrent otherGPU jobs, diagnostic only; changed inputs and weights test replay freshness'}
Path('/runs/research-20261208/cudagraph/mlp-probe.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
assert all(c['output_exact'] and all(c['grad_exact']) for c in checks)
