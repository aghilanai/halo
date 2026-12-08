"""External diagnostic capture. Changes no model, data, optimizer or loss math."""
import functools
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
sys.path.insert(0, '/workspace')
import torch
import yaml
from transformers import Trainer, TrainerCallback
import halo.callbacks.factory as factory
from halo.optimizers.adamw_bf16 import AdamWBF16
assert os.environ['CUDA_VISIBLE_DEVICES']=='3'
out=Path(sys.argv[1]);out.mkdir(exist_ok=False)
source=Path('/runs/research-20261208/model-selection/measure-4096/config.yaml')
cfg=yaml.safe_load(source.read_text());cfg.update(max_steps=12,output_dir=str(out/'training'))
(out/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
(out/'provenance.json').write_text(json.dumps({'source_config_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'wrapper_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'Nsight diagnostic only; concurrent local component experiments; GPU3 CPUs72-143; no throughput claim'},indent=2))
class Capture(TrainerCallback):
 def on_step_begin(self,args,state,control,**kw):
  if state.global_step==5: torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStart()
  if 5<=state.global_step<8:torch.cuda.nvtx.range_push(f'step{state.global_step+1}')
 def on_step_end(self,args,state,control,**kw):
  if 6<=state.global_step<=8:torch.cuda.nvtx.range_pop()
  if state.global_step==8:torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStop()
orig=factory.build_run_callbacks
def callbacks(*a,**kw):return orig(*a,**kw)+[Capture()]
factory.build_run_callbacks=callbacks
def label(fn,name):
 @functools.wraps(fn)
 def wrapped(*a,**kw):
  with torch.cuda.nvtx.range(name):return fn(*a,**kw)
 return wrapped
Trainer.training_step=label(Trainer.training_step,'training_step_forward_backward')
AdamWBF16.step=label(AdamWBF16.step,'adam_bf16_step')
from accelerate import Accelerator
Accelerator.clip_grad_norm_=label(Accelerator.clip_grad_norm_,'clip_grad_norm')
os.environ['REF_OUT']=str(out/'recording.json')
sys.argv=['scripts/benchmarks/reference/recording.py','scripts/training/sft.py',str(out/'config.yaml')]
runpy.run_path(sys.argv[0],run_name='__main__')
