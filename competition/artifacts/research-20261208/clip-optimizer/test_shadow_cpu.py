import os,tempfile
from pathlib import Path
from types import SimpleNamespace as NS
import torch
from transformers import TrainerCallback
import shadow_training as m
from bench_deferred_dense import optimizer
assert all(m.shadow_optimizer.validate_comparator('cpu').values())
root=Path(tempfile.mkdtemp());os.environ['REF_OUT']=str(root/'recording.json')
p=torch.nn.Parameter(torch.arange(19,dtype=torch.float32).to(torch.bfloat16)/19)
q=torch.nn.Parameter(torch.ones(7,dtype=torch.float32));r=torch.nn.Parameter(torch.ones(3,dtype=torch.bfloat16))
opt=m.shadow_optimizer.AdamWBF16([{'params':[p,r],'param_names':['p','r'],'weight_decay':.1},{'params':[q],'param_names':['q'],'weight_decay':0}],lr=2e-5,use_triton=False)
obs=m.ShadowObservation(True)
acc=NS(num_processes=1,distributed_type=m.frozen.DistributedType.NO,scaler=None,
 clip_grad_norm_=lambda ps,mx,norm_type=2:torch.nn.utils.clip_grad_norm_(ps,mx,norm_type),unscale_gradients=lambda:None)
trainer=NS(accelerator=acc,optimizer=opt,callback_handler=NS(callbacks=[TrainerCallback(),obs]),state=NS(global_step=0),_loss_shifts_labels=True)
flag=False
trainer._settle_device_verdict=lambda:opt.settle_step(flag)
obs.trainer=trainer;obs.on_train_begin(None,None,None)
for step in range(5):
 trainer.state.global_step=step
 p.grad=torch.linspace(-.1,.1,19).bfloat16();r.grad=torch.ones_like(r)*.03;q.grad=None if step==2 else torch.ones_like(q)*1e-8
 if step==3:p.grad[0]=float('inf')
 norm=acc.clip_grad_norm_([p,q,r],1.0);flag=not bool(torch.isfinite(norm))
 opt.skip_next_step_if(torch.isfinite(norm).logical_not_());opt.step()
 obs.on_optimizer_step(None,None,None);obs.on_step_end(None,None,None)
 opt.zero_grad()
assert all(row['post_step']['exact'] and row['raw_gradients']['exact'] for row in obs.rows)
assert obs.shadow.compare_state()['exact']
assert [id(x) for g in opt.param_groups for x in g['params']]==[id(p),id(r),id(q)]
# Observe ordering directly; equality alone could hide a benign reduction permutation.
original_clip=torch.nn.utils.clip_grad_norm_;seen=[]
def ordered(ps,*a,**kw):
 seen.extend(id(x) for x in ps);return original_clip(ps,*a,**kw)
torch.nn.utils.clip_grad_norm_=ordered
try:obs.shadow.clip([p,q,r],1.,2.)
finally:torch.nn.utils.clip_grad_norm_=original_clip
assert seen==[id(obs.shadow.by_actual_id[id(x)]) for x in (p,q,r)]
with torch.no_grad():obs.shadow.pairs[0][2][0]+=1
assert not obs.shadow.compare_state()['exact']
obs.restore()
print({'status':'passed','steps':5,'mixed_dtype':True,'missing_grad':True,'nonfinite_skip':True,'mutation_detected':True,'raw_snapshot_equal':True})
