"""External fixed-shape dense Qwen3 layer capture experiment; no Halo source edits."""
import functools,hashlib,json,os,runpy,sys,time
from pathlib import Path
sys.path.insert(0,'/workspace')
import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer
assert os.environ['CUDA_VISIBLE_DEVICES']=='3'
assert int(os.environ.get('WORLD_SIZE','1'))==1
original=Qwen3DecoderLayer.forward
states={};role=os.environ['GRAPH_ROLE'];out=Path(os.environ['REF_OUT']).parent
class LayerCall(torch.nn.Module):
 def __init__(self,layer,q,k):super().__init__();self.layer=layer;self.q=q;self.k=k
 def forward(self,x,cos,sin,positions,cuq,cuk,items):
  return original(self.layer,x,attention_mask=None,position_ids=positions,cache=None,use_cache=False,position_embeddings=(cos,sin),cu_seq_lens_q=cuq,cu_seq_lens_k=cuk,max_length_q=self.q,max_length_k=self.k,num_items_in_batch=items)
@functools.wraps(original)
def forward(self,hidden_states,attention_mask=None,position_ids=None,cache=None,use_cache=False,position_embeddings=None,**kwargs):
 assert self.training and torch.is_grad_enabled() and not getattr(self,'gradient_checkpointing',False)
 assert attention_mask is None and cache is None and not use_cache,(type(attention_mask),type(cache),use_cache)
 assert position_ids is not None and position_embeddings is not None
 assert set(kwargs)=={'cu_seq_lens_q','cu_seq_lens_k','max_length_q','max_length_k','num_items_in_batch'},kwargs.keys()
 assert kwargs['max_length_q']==kwargs['max_length_k']==hidden_states.shape[1]
 assert all(type(p) is torch.nn.Parameter for p in self.parameters())
 args=(hidden_states,*position_embeddings,position_ids,kwargs['cu_seq_lens_q'],kwargs['cu_seq_lens_k'],kwargs['num_items_in_batch'])
 key=id(self)
 if key not in states:
  state={'calls':0,'shape':[list(a.shape) for a in args],'dtype':[str(a.dtype) for a in args],'stride':[list(a.stride()) for a in args],'requires_grad':[a.requires_grad for a in args],'param_ids':[id(p) for p in self.parameters()],'pointers':[p.data_ptr() for p in self.parameters()]};states[key]=state
  if role=='candidate':
   fn=LayerCall(self,kwargs['max_length_q'],kwargs['max_length_k']);sample=tuple(a.detach().clone().requires_grad_(a.requires_grad) for a in args)
   start=time.monotonic()
   with torch.autocast('cuda',enabled=torch.is_autocast_enabled(),dtype=torch.bfloat16,cache_enabled=False):torch.cuda.make_graphed_callables(fn,sample)
   state['capture_s']=time.monotonic()-start;state['fn']=fn
 state=states[key]
 assert state['shape']==[list(a.shape) for a in args]
 assert state['dtype']==[str(a.dtype) for a in args] and state['stride']==[list(a.stride()) for a in args] and state['requires_grad']==[a.requires_grad for a in args]
 assert state['param_ids']==[id(p) for p in self.parameters()]
 assert state['pointers']==[p.data_ptr() for p in self.parameters()]
 state['calls']+=1
 if role=='candidate':return state['fn'](*args)
 return original(self,hidden_states,attention_mask=attention_mask,position_ids=position_ids,cache=cache,use_cache=use_cache,position_embeddings=position_embeddings,**kwargs)
Qwen3DecoderLayer.forward=forward
status='failed'
try:
 sys.argv=['scripts/benchmarks/reference/recording.py',*sys.argv[1:]]
 runpy.run_path(sys.argv[0],run_name='__main__');status='completed'
finally:
 data={'role':role,'status':status,'layers':[{k:v for k,v in s.items() if k!='fn'} for s in states.values()],'wrapper_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'Fixedshape singleGPU noGC noCache; graphs original BF16 ops with changing inputs, no optimizer capture. Wholemodel100step loss gates required; startup and retained memory reported.'}
 (out/'graph-observation.json').write_text(json.dumps(data,indent=2)+'\n')
