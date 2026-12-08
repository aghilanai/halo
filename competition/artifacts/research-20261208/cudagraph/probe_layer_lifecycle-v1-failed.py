"""Actual Qwen3 layer graph lifecycle, BF16/Liger/FA4, fixedshape accumulation1 only."""
import copy,hashlib,json,os,time,sys
from pathlib import Path
sys.path.insert(0,'/workspace')
import torch
from transformers import AutoConfig
from liger_kernel.transformers.monkey_patch import apply_liger_kernel_to_qwen3
from halo.optimizers.adamw_bf16 import AdamWBF16
assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
root=Path('/runs/research-20261208/cudagraph/lifecycle-01');root.mkdir(exist_ok=False)
torch.manual_seed(42)
apply_liger_kernel_to_qwen3()
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer,Qwen3RotaryEmbedding
cfg=AutoConfig.from_pretrained('/runs/hf/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554',local_files_only=True)
cfg._attn_implementation='flash_attention_4';cfg.use_cache=False
class Adapter(torch.nn.Module):
 def __init__(self,layer):super().__init__();self.layer=layer
 def forward(self,x,cos,sin,positions,cu,items):
  return self.layer(x,attention_mask=None,position_ids=positions,cache=None,use_cache=False,position_embeddings=(cos,sin),cu_seq_lens_q=cu,cu_seq_lens_k=cu,max_length_q=4096,max_length_k=4096,num_items_in_batch=items)
eager=Adapter(Qwen3DecoderLayer(cfg,0)).cuda().bfloat16().train()
with torch.no_grad():
 for n,p in eager.named_parameters():
  if p.ndim>1:p.normal_(0,.02)
  else:p.fill_(1)
graph=copy.deepcopy(eager)
opts=[]
for mod in (eager,graph):
 named=list(mod.named_parameters());opts.append(AdamWBF16([{'params':[p for n,p in named],'param_names':['model.layers.0.'+n.removeprefix('layer.') for n,p in named]}],lr=2e-5,weight_decay=0))
rope=Qwen3RotaryEmbedding(cfg,device='cuda')
positions=torch.arange(4096,device='cuda')[None];cu=torch.tensor([0,4096],dtype=torch.int32,device='cuda');items=torch.tensor(3331.,device='cuda')
def inputs(step):
 x=torch.randn(1,4096,2560,device='cuda',dtype=torch.bfloat16,requires_grad=True)
 pos=positions+step
 cos,sin=rope(x,pos)
 return (x,cos,sin,pos,cu,items+step)
sample=inputs(0)
t0=time.perf_counter();torch.cuda.make_graphed_callables(graph,tuple(x.detach().clone().requires_grad_(x.requires_grad) for x in sample));torch.cuda.synchronize();capture=time.perf_counter()-t0

def metric(a,b):
 af,bf=a.float(),b.float();d=af-bf
 return {'exact':torch.equal(a,b),'finite':bool(torch.isfinite(af).all() and torch.isfinite(bf).all()),'max_abs':float(d.abs().max()),'relative_l2':float(d.norm()/bf.norm().clamp_min(1e-30))}
result={'scope':__doc__,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'geometry':{'seq':4096,'hidden':2560,'intermediate':9728,'q':32,'kv':8,'d':128},'weights':'Random initialized real layer; same state botharms, not pretrained qualitytest.','optimizer':'Halo AdamWBF16 with names model.layers.0.*, lr2e-5, stockclip1; zero_grad(set_to_none=True) every step; accumulation1.','capture_seconds':capture,'steps':[],'status':'started','deterministic_fa4_env':os.environ.get('FLASH_ATTENTION_DETERMINISTIC','unset')}
def save(): (root/'results.json').write_text(json.dumps(result,indent=2)+'\n')
save()
param_ptrs=[[p.data_ptr() for p in m.parameters()] for m in (eager,graph)]
for step in range(4):
 args=inputs(step);dy=torch.randn_like(args[0])*.01
 records=[]
 for mod,opt in zip((eager,graph),opts):
  opt.zero_grad(set_to_none=True)
  x=args[0].detach().clone().requires_grad_();a=(x,*args[1:])
  y=mod(*a);y.backward(dy)
  named=list(mod.named_parameters())
  raw=[p.grad.detach().clone() for n,p in named]
  norm=torch.nn.utils.clip_grad_norm_(mod.parameters(),1.0)
  opt.step()
  records.append({'output':y.detach().clone(),'dx':x.grad.detach().clone(),'grads':raw,'norm':norm.detach().clone()})
 a,b=records;row={'step':step+1,'output':metric(b['output'],a['output']),'dx':metric(b['dx'],a['dx']),'norm':metric(b['norm'],a['norm']),'parameters':{}}
 for i,((n,p),(ng,pg)) in enumerate(zip(eager.named_parameters(),graph.named_parameters())):
  assert n==ng
  row['parameters'][n]={'rawgrad':metric(b['grads'][i],a['grads'][i]),'weight':metric(pg,p),'moments':{key:metric(opts[1].state[pg][key],opts[0].state[p][key]) for key in ('exp_avg','exp_avg_sq')},'step_equal':opts[1].state[pg]['step']==opts[0].state[p]['step']}
 row['pointers_stable']=all([p.data_ptr() for p in mod.parameters()]==ptrs for mod,ptrs in zip((eager,graph),param_ptrs))
 result['steps'].append(row);save();print('step',step+1,'output',row['output'],'dx',row['dx'],flush=True)
 del records,a,b
# Future perturbation uses original, correctly causal position/sequence metadata.
result['causal']={}
for role,mod in (('eager',eager),('graph',graph)):
 args=inputs(7);x=args[0];y=mod(*args);prefix=y[:,:2048].detach().clone();y[:,:2048].float().sum().backward();future=float(x.grad[:,2048:].abs().max())
 altered=x.detach().clone();altered[:,2048:]+=3;altered.requires_grad_();y2=mod(altered,*args[1:]);check=metric(y2[:,:2048],prefix)
 result['causal'][role]={'future_input_gradient_max_abs':future,'prefix_output':check};save()
result['status']='completed';save();print('completed',flush=True)
