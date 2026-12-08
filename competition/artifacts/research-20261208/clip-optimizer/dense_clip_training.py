"""External single-GPU diagnostic; explicit unscaled-gradient observation contract.
Uses stock dense norm/coefficient and existing AdamWBF16 deferred input scaling.
No model, loss, recorder, optimizer step, or nonfinite guard replacement.
"""
import hashlib
import inspect
import json
import os
from pathlib import Path
import runpy
import sys
import types
import torch
import yaml
from transformers import TrainerCallback
from accelerate.optimizer import AcceleratedOptimizer
from accelerate.utils import DistributedType
import deferred_dense


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def callback_audit(callbacks):
    from halo.callbacks.phase_timer_callback import PhaseTimerCallback
    result=[]
    for cb in callbacks:
        row={'class':type(cb).__module__+'.'+type(cb).__qualname__,'methods':{}}
        for name in ('on_pre_optimizer_step','on_optimizer_step'):
            method=getattr(type(cb),name)
            assert getattr(getattr(cb,name),"__func__",None) is method, "Instance callback override"
            allowed=method is getattr(TrainerCallback,name) or (type(cb) is PhaseTimerCallback and method is getattr(PhaseTimerCallback,name))
            if not allowed:raise RuntimeError('Unaudited gradient observation callback: '+row['class']+'.'+name)
            row['methods'][name]={'sha256':hashlib.sha256(inspect.getsource(method).encode()).hexdigest(),'reads_gradients':False}
        result.append(row)
    return result

class ClipObservation(TrainerCallback):
    def __init__(self,enabled):
        self.enabled=enabled;self.trainer=None;self.original=None;self.calls=[];self.callbacks=[];self.consumed=0
    def bind(self,trainer):
        self.trainer=trainer
        assert trainer._loss_shifts_labels and not trainer.args.gradient_checkpointing
        assert trainer.model.config.model_type=='qwen3'
        assert trainer.model.get_input_embeddings().weight is trainer.model.get_output_embeddings().weight
        trainer.add_callback(self)
    def on_train_begin(self,args,state,control,**kwargs):
        trainer=self.trainer;acc=trainer.accelerator
        assert acc.num_processes==1 and acc.distributed_type==DistributedType.NO and acc.scaler is None
        opt=trainer.optimizer
        while isinstance(opt,AcceleratedOptimizer):
            assert opt.scaler is None;opt=opt.optimizer
        assert type(opt) is deferred_dense.AdamWBF16
        assert not opt._optimizer_step_pre_hooks and not opt._optimizer_step_post_hooks
        self.optimizer=opt;self.callbacks=callback_audit(trainer.callback_handler.callbacks)
        self.original=acc.clip_grad_norm_;observer=self
        def clip(owner,parameters,max_norm,norm_type=2):
            params=list(parameters)
            assert not opt._optimizer_step_pre_hooks and not opt._optimizer_step_post_hooks
            assert max_norm==1.0 and norm_type==2
            reason=deferred_dense.eligibility(params,opt,True)
            row={'step':int(trainer.state.global_step)+1,'eligible':reason is None,'reason':reason,'applied':False}
            observer.calls.append(row)
            if not observer.enabled or reason is not None:return observer.original(params,max_norm,norm_type)
            owner.unscale_gradients() # same stock Accelerate operation, BF16 scaler absent
            norm,applied,reason=deferred_dense.clip(params,max_norm,opt,allow_unscaled_gradients=True,norm_type=norm_type)
            row.update(applied=applied,reason=reason)
            return norm
        acc.clip_grad_norm_=types.MethodType(clip,acc)
    def on_step_end(self,args,state,control,**kwargs):
        assert self.optimizer._grad_scale is None
        self.consumed+=1
    def restore(self):
        if self.original is not None:self.trainer.accelerator.clip_grad_norm_=self.original
    def summary(self):
        return {'enabled':self.enabled,'calls':self.calls,'scale_cleared_step_ends':self.consumed,'callbacks':self.callbacks,
          'contract':'Opt-in: .grad remains unscaled until zero_grad. Audited optimizer-boundary callbacks do not read gradients.',
          'causal_shift_guard':None if self.trainer is None else self.trainer._loss_shifts_labels,
          'nonfinite_steps_skipped':None if self.trainer is None else getattr(self.trainer,'_nonfinite_steps_skipped',0)}

def validate(cfg):
    required={'model_name_or_path':'Qwen/Qwen3-4B-Instruct-2507','model_revision':'cdbee75f17c01a7cc42f958dc650907174af0554',
      'use_liger_kernel':True,'use_peft':False,'gradient_checkpointing':False,'max_length':4096,'per_device_train_batch_size':1,
      'gradient_accumulation_steps':1,'max_steps':100,'train_sampling_strategy':'sequential','optim':'adamw_torch_fused',
      'max_grad_norm':1.0,'seed':42,'data_seed':42,'save_strategy':'no','eval_strategy':'no','report_to':'none'}
    for k,v in required.items():assert cfg.get(k)==v,(k,cfg.get(k))
    assert not any(cfg.get(k,False) for k in ('torch_compile','packing','padding_free','eval_on_start'))
    liger=cfg.get('liger_kernel_config') or {}
    assert not liger.get('fused_linear_cross_entropy',False) and liger.get('cross_entropy',True)

def main():
    assert len(sys.argv)==3 and sys.argv[1]=='scripts/training/sft.py'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='2' and torch.cuda.device_count()==1
    role=os.environ.pop('DENSE_CLIP_ROLE');assert role in ('baseline','candidate')
    assert not any(k.startswith('HALO_BENCH_') for k in os.environ)
    cfgpath=Path(sys.argv[2]);cfg=yaml.safe_load(cfgpath.read_text());validate(cfg)
    sidecar=Path(os.environ['REF_OUT']).parent/'clip-observation.json';assert not sidecar.exists()
    from halo.trainers.sft import DistributedSFTTrainer
    observation=ClipObservation(role=='candidate');original_init=DistributedSFTTrainer.__init__
    def init(trainer,*a,**kw):original_init(trainer,*a,**kw);observation.bind(trainer)
    DistributedSFTTrainer.__init__=init
    paths=[__file__,deferred_dense.__file__,str(cfgpath),'halo/optimizers/adamw_bf16.py','halo/optimizers/step_skip.py',
      'halo/trainers/loop/step_guard.py','scripts/benchmarks/reference/recording.py','scripts/training/sft.py']
    meta={'status':'running','role':role,'config':cfg,'source_sha256':{p:sha(p) for p in paths},
      'gpu_uuid':str(torch.cuda.get_device_properties(0).uuid),'cuda_visible_devices':'2',
      'scope':'External opt-in single-GPU dense clipping; no production source edits; timing eligibility determined by driver.'}
    try:
        runpy.run_path('scripts/benchmarks/reference/recording.py',run_name='__main__')
        assert [r['step'] for r in observation.calls]==list(range(1,101))
        assert all(r['eligible'] and r['applied']==observation.enabled for r in observation.calls)
        assert observation.consumed==100
        meta['status']='completed'
    except BaseException as e:meta.update(status='failed',error=f'{type(e).__name__}: {e}');raise
    finally:
        meta['observation']=observation.summary();sidecar.write_text(json.dumps(meta,indent=2)+'\n')
        observation.restore();DistributedSFTTrainer.__init__=original_init
if __name__=='__main__':main()
