"""Diagnostic CUDA-only API traces; independent of unprofiled throughput samples."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import torch
import dense_native as d

assert os.environ.get('CUDA_VISIBLE_DEVICES')=='2' and torch.cuda.device_count()==1
root=Path('/runs/research-20261208/mxfp8/dense-profile-01')
root.mkdir(exist_ok=False)
torch.cuda.set_device(0);torch.manual_seed(42)
meta={'status':'started','sources':d.provenance(),'gpu':torch.cuda.get_device_name(),
      'gpu_uuid':str(torch.cuda.get_device_properties(0).uuid),'cuda_visible_devices':'2',
      'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'cases':[],
      'note':'CUDA-only diagnostic; kernel sums and first-to-last spans are not unprofiled API timing or training critical path.'}
for name,m,k,n in [('qwen4b_head',4096,2560,151936),('qwen8b_mlp',16384,4096,12288)]:
    x=torch.randn(m,k,device='cuda',dtype=torch.bfloat16)*.3
    w=torch.randn(n,k,device='cuda',dtype=torch.bfloat16)/(k**.5)
    dy=torch.randn(m,n,device='cuda',dtype=torch.bfloat16)*1e-5
    for recipe in ['bf16','full_mx','forward_only']:
        def call():
            a=x.detach().requires_grad_();b=w.detach().requires_grad_()
            out=torch.nn.functional.linear(a,b) if recipe=='bf16' else d.mx_linear(a,b,recipe)
            return torch.autograd.grad(out,(a,b),dy)
        for _ in range(3):call()
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(3):call()
            torch.cuda.synchronize()
        path=root/f'{name}-{recipe}.trace.json'
        prof.export_chrome_trace(str(path))
        raw=path.read_bytes()
        with gzip.open(str(path)+'.gz','wb') as f:f.write(raw)
        path.unlink()
        meta['cases'].append({'name':name,'m':m,'k':k,'n':n,'recipe':recipe,'calls':3,
          'useful_flops_per_api':6*m*k*n,'trace':str(path)+'.gz','trace_sha256':hashlib.sha256(raw).hexdigest()})
        (root/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    del x,w,dy
meta['status']='completed';(root/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
print('completed',root)
