import json,subprocess,sys,time,hashlib,shutil
from pathlib import Path
role,label=sys.argv[1:];root=Path('/root/halo-runs/research-20261208/cudagraph');run=root/label;run.mkdir(parents=True)
out='/runs/research-20261208/cudagraph/'+label
shutil.copy2(root/'layer_training.py',run/'layer_training.py')
s=Path('/root/halo-runs/research-20261208/model-selection/measure-4096/config.yaml').read_text().replace('/runs/research-20261208/model-selection/measure-4096/output',out+'/output');(run/'config.yaml').write_text(s)
env={'CUDA_VISIBLE_DEVICES':'3','GRAPH_ROLE':role,'HF_HOME':'/runs/hf','HALO_DATA_ROOT':'/runs','HF_DATASETS_CACHE':'/runs/hf/datasets','OMP_NUM_THREADS':'4','TOKENIZERS_PARALLELISM':'false','PYTHONDONTWRITEBYTECODE':'1','GIT_OPTIONAL_LOCKS':'0','PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True','REF_CANON':'/runs/research-20261208/model-selection/reference/data/qwen3-4b-sft-1gpu/s4096/canonical.jsonl','REF_OUT':out+'/recording.json'}
cmd=['docker','run','--rm','--init','--name','halo-layer-graph','--gpus','all','--ipc=host','--cpuset-cpus=72-143']
for k,v in env.items():cmd+=['-e',k+'='+v]
cmd+=['-v','/root/halo-runs:/runs','-v','/root/repos/tax/halo-original-baseline:/workspace:ro','-v','/root/repos/tax/halo-private/.git:/root/repos/tax/halo-private/.git:ro','-w','/workspace','--entrypoint','timeout','sha256:6dc97cb23334a740dec46cc5512f06858feb730d49e9daabcfeba2010939b3a4','300','python',out+'/layer_training.py','scripts/training/sft.py',out+'/config.yaml']
m={'command':cmd,'wrapper_sha256':hashlib.sha256((root/'layer_training.py').read_bytes()).hexdigest(),'scope':'Local exploratory screening with otherGPUjobs; no performance claim'};(run/'launch.json').write_text(json.dumps(m,indent=2))
t=time.monotonic()
with (run/'run.log').open('w') as log:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
m.update(exit_code=r.returncode,wall_s=time.monotonic()-t);(run/'launch.json').write_text(json.dumps(m,indent=2));print(json.dumps({'label':label,'exit_code':r.returncode,'wall_s':m['wall_s']}),flush=True);sys.exit(r.returncode)
