"""External Qwen3-4B head-only experiment. Original recorder/Trainer/loss stay intact."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import types
import torch
import yaml
import dense_native


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class HeadObserver:
    def __init__(self,enabled,kernel=dense_native.mx_linear):
        self.enabled=enabled;self.kernel=kernel;self.trainer=None;self.head=None;self.original=None
        self.calls=[];self.applied=0;self.fallback=0;self.baseline=0

    def bind(self,trainer):
        self.trainer=trainer;model=trainer.model
        head=model.get_output_embeddings();embedding=model.get_input_embeddings()
        assert isinstance(head,torch.nn.Linear) and head.bias is None
        assert model.config.model_type=='qwen3' and model.config.hidden_size==2560 and model.config.vocab_size==151936
        assert head.weight is embedding.weight and model.config.tie_word_embeddings
        assert head.weight.dtype==torch.bfloat16 and tuple(head.weight.shape)==(151936,2560)
        assert trainer._loss_shifts_labels and not trainer.args.gradient_checkpointing
        assert trainer.args.max_steps==100 and trainer.args.per_device_train_batch_size==1 and trainer.args.gradient_accumulation_steps==1
        self.head=head;self.weight=head.weight;self.embedding=embedding;self.original=head.forward
        observer=self
        def forward(owner,x):
            assert owner.weight is observer.weight and observer.embedding.weight is observer.weight
            supported=x.ndim>=2 and x.dtype==torch.bfloat16 and x.is_contiguous() and owner.weight.is_contiguous() and x.numel()//x.shape[-1]%32==0
            training=owner.training and torch.is_grad_enabled()
            observer.calls.append({'step':int(trainer.state.global_step)+1,'shape':list(x.shape),'stride':list(x.stride()),
                'supported':supported,'training':training})
            if observer.enabled and supported and training:
                observer.applied+=1
                return observer.kernel(x,owner.weight,'forward_only')
            if observer.enabled:observer.fallback+=1
            else:observer.baseline+=1
            return observer.original(x)
        head.forward=types.MethodType(forward,head)

    def restore(self):
        if self.head is not None:self.head.forward=self.original

    def summary(self):
        return {'enabled':self.enabled,'calls':self.calls,'applied':self.applied,'fallback':self.fallback,'baseline':self.baseline,
          'original_causal_shift_guard':None if self.trainer is None else self.trainer._loss_shifts_labels,
          'tied_weight_identity_preserved':self.head is not None and self.head.weight is self.weight and self.embedding.weight is self.weight}


def warm():
    # Both arms use the same warmup, preserve RNG, no model weights/cache/readiness mutation.
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(71)
        x=torch.randn(4096,2560,device='cuda',dtype=torch.bfloat16,requires_grad=True)
        w=torch.randn(151936,2560,device='cuda',dtype=torch.bfloat16,requires_grad=True)
        for _ in range(2):
            y=dense_native.mx_linear(x,w,'forward_only')
            torch.autograd.grad(y,(x,w),torch.ones_like(y))
        torch.cuda.synchronize()
    del x,w,y


def validate(cfg):
    required={'model_name_or_path':'Qwen/Qwen3-4B-Instruct-2507','model_revision':'cdbee75f17c01a7cc42f958dc650907174af0554',
        'use_liger_kernel':True,'use_peft':False,'gradient_checkpointing':False,'max_length':4096,
        'per_device_train_batch_size':1,'gradient_accumulation_steps':1,'max_steps':100,'train_sampling_strategy':'sequential',
        'optim':'adamw_torch_fused','learning_rate':2e-5,'max_grad_norm':1.0,'seed':42,'data_seed':42,
        'save_strategy':'no','eval_strategy':'no'}
    for key,value in required.items():
        if cfg.get(key)!=value:raise ValueError(f'Config mismatch {key}: {cfg.get(key)!r}')
    if cfg.get('torch_compile',False) or cfg.get('packing',False) or cfg.get('padding_free',False):raise ValueError('Unmatched compile/packing')
    liger=cfg.get('liger_kernel_config') or {}
    if liger.get('fused_linear_cross_entropy',False) or liger.get('cross_entropy',True) is not True:raise ValueError('Original full logits CE required')


def main():
    if len(sys.argv)!=3 or sys.argv[1]!='scripts/training/sft.py':raise ValueError('usage head_training.py scripts/training/sft.py CONFIG')
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='2' and torch.cuda.device_count()==1
    assert not any(k.startswith('HALO_BENCH_') for k in os.environ)
    role=os.environ.pop('MX_HEAD_ROLE');assert role in ('baseline','candidate')
    out=Path(os.environ['REF_OUT']).parent
    sidecar=out/'head-observation.json';assert not sidecar.exists() and not Path(os.environ['REF_OUT']).exists()
    cfgpath=Path(sys.argv[2]);cfg=yaml.safe_load(cfgpath.read_text());validate(cfg)
    torch.cuda.set_device(0);warm()
    from halo.trainers.sft import DistributedSFTTrainer
    observer=HeadObserver(role=='candidate');original_init=DistributedSFTTrainer.__init__
    def init(trainer,*args,**kwargs):
        original_init(trainer,*args,**kwargs);observer.bind(trainer)
    DistributedSFTTrainer.__init__=init
    meta={'status':'running','role':role,'config':cfg,'cuda_visible_devices':'2','gpu':torch.cuda.get_device_name(),
      'gpu_uuid':str(torch.cuda.get_device_properties(0).uuid),'native':dense_native.provenance(),
      'source_sha256':{str(Path(__file__)):sha(__file__),str(cfgpath):sha(cfgpath),
        'scripts/benchmarks/reference/recording.py':sha('scripts/benchmarks/reference/recording.py'),
        'scripts/training/sft.py':sha('scripts/training/sft.py')},
      'scope':'Exploratory single-GPU canonical100-step head-only screen; shared-node timing, no official score.'}
    try:
        runpy.run_path('scripts/benchmarks/reference/recording.py',run_name='__main__')
        obs=observer.summary()
        assert len(obs['calls'])==100 and [c['step'] for c in obs['calls']]==list(range(1,101))
        assert all(c['training'] and c['supported'] for c in obs['calls'])
        assert obs['fallback']==0 and obs['applied']==(100 if role=='candidate' else 0)
        assert obs['tied_weight_identity_preserved']
        meta['status']='completed'
    except BaseException as e:
        meta.update(status='failed',error=f'{type(e).__name__}: {e}');raise
    finally:
        meta['observation']=observer.summary();sidecar.write_text(json.dumps(meta,indent=2)+'\n')
        observer.restore();DistributedSFTTrainer.__init__=original_init

if __name__=='__main__':main()
