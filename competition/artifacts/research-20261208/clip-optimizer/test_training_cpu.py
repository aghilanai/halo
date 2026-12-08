from types import SimpleNamespace as NS
import torch
from transformers import TrainerCallback
import dense_clip_training as m
from bench_deferred_dense import optimizer,state_equal
from halo.callbacks.phase_timer_callback import PhaseTimerCallback
checks={}
for enabled in (False,True):
 p=torch.nn.Parameter(torch.ones(19,dtype=torch.bfloat16));p.grad=torch.ones_like(p)
 opt=optimizer([p],False);obs=m.ClipObservation(enabled)
 calls=[]
 def original(params,max_norm,norm_type=2):calls.append('stock');return torch.nn.utils.clip_grad_norm_(params,max_norm,norm_type)
 acc=NS(num_processes=1,distributed_type=m.DistributedType.NO,scaler=None,clip_grad_norm_=original,unscale_gradients=lambda:calls.append('unscale'))
 trainer=NS(accelerator=acc,optimizer=opt,callback_handler=NS(callbacks=[TrainerCallback(),obs]),state=NS(global_step=0))
 obs.trainer=trainer;obs.on_train_begin(None,None,None)
 result=acc.clip_grad_norm_([p],1.0)
 assert result.dtype==torch.bfloat16 and obs.calls[0]['applied']==enabled
 assert calls==(['unscale'] if enabled else ['stock'])
 opt.step();obs.on_step_end(None,None,None);obs.restore();assert acc.clip_grad_norm_ is original
 checks['lifecycle-'+str(enabled)]=True
class Unsafe(TrainerCallback):
 def on_pre_optimizer_step(self,*a,**kw):pass
try:m.callback_audit([Unsafe()]);raise AssertionError
except RuntimeError:checks['unsafe-callback-rejected']=True
assert m.callback_audit([PhaseTimerCallback(None)])
checks['phase-timer-audited']=True
print(checks)
