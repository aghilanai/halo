"""Serial GPU2 local paired validation. No cloud, no source/image mutation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

BASE=Path('/root/repos/tax/halo-original-baseline')
ROOT=Path('/root/halo-runs/research-20261208/clip-optimizer')
IMAGE='sha256:6dc97cb23334a740dec46cc5512f06858feb730d49e9daabcfeba2010939b3a4'
PINS={'dense_clip_training.py': 'e60715828782f9b64d7fd094147d13cc6087bda5b5fa73133ae718c5e3bafab0', 'deferred_dense.py': '433bdb7abf6dadb7dfc3210f6f50eb83c08ebb8872ab1a52b821caa666760069', 'shadow_training.py': 'b8706bac3042b88a5ed084d3789bc5b3e7b01dc67572a3377904aa6d1353c028', 'shadow_optimizer.py': 'b220f49a4045b9a7fd3c0d0b456c0fea933c962894863b0925cd465a3bdfb9ce'}
ORDER=[('candidate','candidate')]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def gpu():
    p=subprocess.run(['nvidia-smi','--id=2','--query-gpu=index,uuid,name,pstate,temperature.gpu,clocks.sm,clocks.mem,power.draw,power.limit,utilization.gpu,memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True)
    return {'utc_epoch':time.time(),'host_load':os.getloadavg(),'gpu_readonly_csv':p.stdout.strip(),'returncode':p.returncode}
def write(p,value):p.write_text(json.dumps(value,indent=2)+'\n')

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert not a.out.exists();a.out.mkdir(parents=True)
    for name,digest in PINS.items():assert sha(ROOT/name)==digest
    commit=subprocess.check_output(['git','-C',str(BASE),'rev-parse','HEAD'],text=True).strip()
    assert commit=='37fee13fca39a47b7ee4d3b357ec468f66b514ff'
    assert subprocess.check_output(['git','-C',str(BASE),'status','--porcelain','--untracked-files=no'],text=True)==''
    names=subprocess.check_output(['git','-C',str(BASE),'ls-files','-z']).decode().split('\0')
    source={name:sha(BASE/name) for name in names if name and (BASE/name).is_file()}
    write(a.out/'source-manifest.json',source)
    cfg=Path('/root/halo-runs/research-20261208/model-selection/measure-4096/config.yaml').read_text()
    canon='/runs/research-20261208/model-selection/reference/data/qwen3-4b-sft-1gpu/s4096/canonical.jsonl'
    meta={'status':'prepared','source_commit':commit,'image':IMAGE,'external_pins':PINS,'source_manifest_sha256':sha(a.out/'source-manifest.json'),
      'canonical_sha256':sha('/root/halo-runs'+canon.removeprefix('/runs')),'driver_sha256':sha(__file__),
      'order':ORDER,'records':[],'timing_scope':'Local ARM GB200 GPU2; no Modal/officialscore. Same-actual-gradient resident shadow diagnostic. All timings ineligible, extensive validation copies and synchronization. CPU affinity72-143, OMP4. Stock reference judging unchanged.'}
    for label,role in ORDER:
        run=a.out/label;run.mkdir();container_out='/runs'+str(run).removeprefix('/root/halo-runs')
        (run/'config.yaml').write_text(cfg.replace('/runs/research-20261208/model-selection/measure-4096/output',container_out+'/output'))
    write(a.out/'driver.json',meta)
    if not a.run:return
    for label,role in ORDER:
        for name,digest in PINS.items():assert sha(ROOT/name)==digest
        run=a.out/label;out='/runs'+str(run).removeprefix('/root/halo-runs')
        env={'CUDA_VISIBLE_DEVICES':'2','CUDA_DEVICE_ORDER':'PCI_BUS_ID','HF_HOME':'/runs/hf','HF_DATASETS_CACHE':'/runs/hf/datasets',
             'HALO_DATA_ROOT':'/runs','HF_HUB_DISABLE_TELEMETRY':'1','TOKENIZERS_PARALLELISM':'false','WANDB_MODE':'disabled',
             'OMP_NUM_THREADS':'4','PYTHONDONTWRITEBYTECODE':'1','GIT_OPTIONAL_LOCKS':'0','PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True',
             'DENSE_CLIP_ROLE':role,'REF_CANON':canon,'REF_OUT':out+'/recording.json'}
        name='halo-dense-clip-'+label
        cmd=['docker','run','--rm','--init','--name',name,'--gpus','all','--cpuset-cpus','72-143','--ipc=host','--ulimit','memlock=-1','--ulimit','stack=67108864']
        for key,value in env.items():cmd+=['-e',key+'='+value]
        cmd+=['-v','/root/halo-runs:/runs','-v',str(BASE)+':/workspace:ro','-v','/root/repos/tax/halo-private/.git:/root/repos/tax/halo-private/.git:ro',
              '-w','/workspace','--entrypoint','python',IMAGE,'/runs/research-20261208/clip-optimizer/shadow_training.py','scripts/training/sft.py',out+'/config.yaml']
        rec={'label':label,'role':role,'before':gpu(),'command':cmd,'config_sha256':sha(run/'config.yaml')};meta['records'].append(rec);write(a.out/'driver.json',meta)
        start=time.monotonic();print('START',label,flush=True)
        with (run/'run.log').open('w') as log:
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
            # Read-only live container provenance, after launch and before waiting.
            time.sleep(1)
            inspect=subprocess.run(['docker','inspect',name],capture_output=True,text=True)
            if inspect.returncode==0:
                obj=json.loads(inspect.stdout)[0]
                write(run/'runtime-provenance.json',{'Image':obj['Image'],'Mounts':obj['Mounts'],'Env':obj['Config']['Env'],
                    'DeviceRequests':obj['HostConfig']['DeviceRequests'],'working_dir':obj['Config']['WorkingDir']})
            try:code=proc.wait(timeout=600)
            except subprocess.TimeoutExpired:
                subprocess.run(['docker','stop','--time','10',name],capture_output=True);raise
        rec.update(exit_code=code,entire_elapsed_s=time.monotonic()-start,after=gpu());write(a.out/'driver.json',meta)
        assert code==0,(label,code)
        ob=json.loads((run/'clip-observation.json').read_text());r=json.loads((run/'recording.json').read_text())
        assert ob['status']=='completed' and r['num_steps']==100 and r['halo_commit']==commit
        assert len(ob['observation']['shadow_rows'])==100 and all(row['post_step']['exact'] and row['raw_gradients']['exact'] and row['norm_exact'] for row in ob['observation']['shadow_rows'])
        rec.update(cluster_tokens_per_second=r['cluster_tokens_per_second'],steady_wall_s=r['steady_wall_s'],time_to_first_step_s=r['time_to_first_step_s'])
        write(a.out/'driver.json',meta);print('DONE',label,rec['cluster_tokens_per_second'],flush=True)
    meta['status']='completed';write(a.out/'driver.json',meta)

if __name__=='__main__':main()
