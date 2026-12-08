"""Small native dense-MX numerical boundary and CE chain diagnostic; no quality waiver."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import torch
import dense_probe as d

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert not a.output.exists() and os.environ.get('CUDA_VISIBLE_DEVICES')=='2' and torch.cuda.device_count()==1
    torch.cuda.set_device(0);torch.manual_seed(178)
    result={'status':'started','cases':[],'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'adapter_sha256':hashlib.sha256(Path(d.__file__).read_bytes()).hexdigest(),
      'scope':'Synthetic primitive/CE sensitivity only, no pretrained checkpoint/heldout data or training claim.'}
    def save():a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    m,k,n=128,2560,4096
    x=torch.randn(m,k,device='cuda',dtype=torch.bfloat16)*.3
    w=torch.randn(n,k,device='cuda',dtype=torch.bfloat16)/math.sqrt(k)
    dy_base=torch.randn(m,n,device='cuda',dtype=torch.bfloat16)
    for scale in [1.,1e-5,1e-8,0.]:
        dy=dy_base*scale
        bf=d.evaluate(lambda x,w:d.apply(x,w,'bf16'),x,w,dy)
        for recipe in ['full_mx','hp_dw','forward_only']:
            val=d.evaluate(lambda x,w:d.apply(x,w,recipe),x,w,dy)
            ref=d.evaluate(lambda x,w:d.apply(x,w,recipe,True),x,w,dy)
            row={'scale':scale,'recipe':recipe,'vs_bf16':{nm:d.errors(v,r) for nm,v,r in zip(('forward','dgrad','wgrad'),val,bf)},
              'vs_same_recipe_oracle':{nm:d.errors(v,r) for nm,v,r in zip(('forward','dgrad','wgrad'),val,ref)}}
            if scale==0:
                row['zero_gradient_nonzero_elements']=[int(torch.count_nonzero(z)) for z in val[1:]]
                assert row['zero_gradient_nonzero_elements']==[0,0]
            assert all(t['nonfinite_pairs']==0 for t in row['vs_same_recipe_oracle'].values())
            result['cases'].append(row);save()
    # CE produces its own dY, exposing the distinction from fixed-external-gradient tests.
    n=151936
    w=torch.randn(n,k,device='cuda',dtype=torch.bfloat16)/math.sqrt(k)
    labels=torch.randint(n,(m,),device='cuda');labels[::2]=-100
    def ce(recipe):
        xx=x.detach().requires_grad_();ww=w.detach().requires_grad_()
        logits=d.apply(xx,ww,recipe)
        loss=torch.nn.functional.cross_entropy(logits.float(),labels,ignore_index=-100)
        dx,dw=torch.autograd.grad(loss,(xx,ww))
        return float(loss),dx,dw
    baseline=ce('bf16');result['ce']={'m':m,'k':k,'n':n,'ignored_rows':m//2,'baseline_loss':baseline[0],'recipes':{}}
    for recipe in ['full_mx','hp_dw','forward_only']:
        val=ce(recipe)
        result['ce']['recipes'][recipe]={'loss':val[0],'loss_delta':val[0]-baseline[0],
          'dgrad_vs_bf16':d.errors(val[1],baseline[1]),'wgrad_vs_bf16':d.errors(val[2],baseline[2])}
        save()
    result['status']='completed';save();print(json.dumps(result['ce']))

if __name__=='__main__':main()
