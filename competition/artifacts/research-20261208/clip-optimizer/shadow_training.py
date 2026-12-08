"""100 actual Qwen batches, one forward each, stock shadow versus deferred update.
External diagnostic only; all comparisons/copies/synchronization excluded from any
performance claim. Covers steps24 and49 without changing the canonical config.
"""
import hashlib
import json
import os
from pathlib import Path
import torch
import dense_clip_training as frozen
import shadow_optimizer

class ShadowObservation(frozen.ClipObservation):
    def __init__(self,enabled):
        assert enabled,'This diagnostic requires candidate actual path plus stock shadow'
        super().__init__(enabled);self.shadow=None;self.rows=[];self.norm=None
    def on_train_begin(self,args,state,control,**kwargs):
        # Frozen callback allowlist rejects arbitrary optimizer hooks. This class's
        # one extra hook is explicitly audited below; do not weaken the base audit.
        original_audit=frozen.callback_audit
        def audit(callbacks):
            assert sum(cb is self for cb in callbacks)==1
            rows=original_audit([cb for cb in callbacks if cb is not self])
            rows.append({'class':type(self).__module__+'.'+type(self).__qualname__,
              'diagnostic_hook':'Consumes original norm and compares shadow state; does not mutate actual weights/gradients.'})
            return rows
        frozen.callback_audit=audit
        try:super().on_train_begin(args,state,control,**kwargs)
        finally:frozen.callback_audit=original_audit
        original_clip=self.trainer.accelerator.clip_grad_norm_
        def clip(parameters,max_norm,norm_type=2):
            params=list(parameters)
            if self.shadow is None:self.shadow=shadow_optimizer.ShadowOptimizer(self.optimizer)
            row={'step':int(self.trainer.state.global_step)+1,'raw_gradients':self.shadow.copy_actual_gradients()}
            self.norm=original_clip(params,max_norm,norm_type)
            shadow_norm=self.shadow.clip(params,max_norm,norm_type)
            row['norm_exact']=shadow_optimizer.compare_tensors([('preclip_norm',self.norm,shadow_norm)])['exact']
            assert row['norm_exact'];self.rows.append(row)
            return self.norm
        self.trainer.accelerator.clip_grad_norm_=clip
    def on_optimizer_step(self,args,state,control,**kwargs):
        assert self.norm is not None and self.shadow is not None
        # Original step already used its original device-side verdict. Settle it
        # here only to compare rolled-back counters correctly on nonfinite steps.
        self.trainer._settle_device_verdict()
        finite=bool(torch.isfinite(self.norm).item())
        self.shadow.shadow.skip_next_step_if(torch.isfinite(self.norm).logical_not_())
        self.shadow.shadow.step();self.shadow.shadow.settle_step(not finite)
        row=self.rows[-1];row['norm']=float(self.norm.item());row['finite']=finite
        row['post_step']=self.shadow.compare_state()
        row['actual_pending_scale_cleared']=self.optimizer._grad_scale is None
        path=Path(os.environ['REF_OUT']).parent/'shadow-progress.json'
        path.write_text(json.dumps(self.summary(),indent=2)+'\n')
        assert row['post_step']['exact'] and row['actual_pending_scale_cleared'],row
        self.norm=None
    def summary(self):
        result=super().summary()
        result.update(shadow_rows=self.rows,initial_shadow=None if self.shadow is None else self.shadow.initial,
           shadow_source_sha256={str(p):frozen.sha(p) for p in (Path(__file__),Path(shadow_optimizer.__file__))},
           timing_eligible=False,scope='Identical actual gradients each step; resident independent stock-shadow optimizer state. No duplicate forward and no claim independent FA4 backward is deterministic.')
        return result

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='2' and torch.cuda.device_count()==1
    torch.cuda.set_device(0)
    comparator=shadow_optimizer.validate_comparator('cuda')
    (Path(os.environ['REF_OUT']).parent/'comparator-selftest.json').write_text(json.dumps(comparator,indent=2)+'\n')
    original=frozen.ClipObservation;frozen.ClipObservation=ShadowObservation
    try:frozen.main()
    finally:frozen.ClipObservation=original
if __name__=='__main__':main()
