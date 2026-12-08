"""Bounded official Halo submission validation on Modal."""
import json
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
BASE = '37fee13fca39a47b7ee4d3b357ec468f66b514ff'
HEAD = 'd1099a05fbbdb2fff704645a3eeed76978b12589'
IMAGE = 'public.ecr.aws/whitecircle/halo@sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c'
app = modal.App('halo-reference-submission')
image = modal.Image.from_registry(IMAGE, platform='linux/amd64').entrypoint([])
volume = modal.Volume.from_name('halo-submission-20261208', version=2)


@app.function(image=image, cpu=(8,8), memory=(65536,65536), timeout=7200, startup_timeout=300, retries=0, max_containers=1, scaledown_window=2, volumes={'/submission':volume})
def prepare():
    import hashlib
    import os
    import platform
    import shutil
    import subprocess
    import sys
    from huggingface_hub import snapshot_download
    root = Path('/submission')
    assert platform.machine() == 'x86_64'
    assert shutil.disk_usage(root).free > 150 * 1024**3
    bundle = root/'inputs/submission.bundle'
    assert hashlib.sha256(bundle.read_bytes()).hexdigest() == '6df6fc42fc55f8816a74e38346a88de587bf78f741b6a679ecaecef4c8daca0f'
    repo = root/'official-head'
    if not repo.exists():
        subprocess.run(['git','clone',str(bundle),str(repo)],check=True)
        subprocess.run(['git','checkout','--detach',HEAD],cwd=repo,check=True)
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip() == HEAD
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=repo,text=True).strip()
    base = root/'official-base'
    if not base.exists():
        subprocess.run(['git','worktree','add','--detach',str(base),BASE],cwd=repo,check=True)
    os.environ.update(HF_HOME=str(root/'hf'), HF_DATASETS_CACHE=str(root/'hf/datasets'), HF_HUB_DISABLE_TELEMETRY='1', CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
    models = []
    for model, revision in [('openai/gpt-oss-20b','6cee5e81ee83917806bbde320786a8fb61efebee'),('unsloth/gpt-oss-20b-BF16','cc89b3e7fd423253264883a80a4fa5abc619649f')]:
        path = snapshot_download(model,revision=revision,cache_dir=str(root/'hf/hub'),ignore_patterns=['original/*','*.pth','*.pt'],max_workers=4,token=False)
        models.append({'model':model,'revision':revision,'path':path})
    (root/'official-models.json').write_text(json.dumps(models,indent=2))
    volume.commit()
    env = {**os.environ,'TMPDIR':str(root/'tmp'),'HALO_DATA_ROOT':str(root),'TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'8'}
    command = [sys.executable,'-B',str(root/'official_prepare.py'),'--help']
    # The frozen preparation command is supplied in the uploaded plan.
    command = json.loads((root/'official-plan.json').read_text())['prepare_command']
    try:
        with (root/'official-prepare.log').open('x') as log:
            result = subprocess.run(command,cwd=base,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=6500)
        print((root/'official-prepare.log').read_text()[-6000:])
        return {'returncode':result.returncode,'models':models}
    finally:
        volume.commit()


def run_reference(row, gpus, absolute_stop):
    import csv
    import hashlib
    import os
    import platform
    import shutil
    import subprocess
    import sys
    root = Path('/submission')
    preparation = json.loads((root/'official-reference/official-preparation.json').read_text())
    assert preparation['complete'] and row in preparation['prepared']
    assert preparation['plan']['base_commit'] == BASE
    assert set(preparation['prepared'][row]) == {'1024','2048','4096','8192','16384','32768'}
    assert preparation['plan']['script_sha256'] == '56d20029873304273a444d3e3cde77859979a12e0d76d523ab9a6beaa7558fa3'
    assert hashlib.sha256((root/'owned_process.py').read_bytes()).hexdigest() == 'd7471f7dbaebf69c38e8901f21cda26673352aa6f4ecde883249a00c89e63dac'
    started = time.time()
    deadline = min(absolute_stop, started+6600)
    assert deadline-started > 900
    assert platform.machine() == 'x86_64'
    claim = root/('official-claim-'+row+'.json')
    with claim.open('x') as f:
        json.dump({'started':started,'deadline':deadline,'gpus':gpus},f)
    volume.commit()
    host = list(csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.total,memory.used','--format=csv,noheader,nounits'],text=True).splitlines()))
    assert len(host) == gpus and all('B200' in r[1] and float(r[3]) < 2000 for r in host)
    assert shutil.disk_usage(root).free > 40*1024**3
    repo = root/'official-head'
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip() == HEAD
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=repo,text=True).strip()
    out = root/'official-results'/row
    out.mkdir(parents=True,exist_ok=False)
    (out/'host.json').write_text(json.dumps({'machine':platform.machine(),'gpus':host,'image':IMAGE},indent=2))
    (out/'topology.txt').write_text(subprocess.check_output(['nvidia-smi','topo','-m'],text=True))
    env = {**os.environ,'HF_HOME':str(root/'hf'),'HF_DATASETS_CACHE':str(root/'hf/datasets'),'TMPDIR':str(root/'tmp'),'HALO_DATA_ROOT':str(root),'PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':','.join(map(str,range(gpus))),'CUDA_DEVICE_ORDER':'PCI_BUS_ID','CUDA_DEVICE_MAX_CONNECTIONS':'1','NVLINK_DOMAIN_SIZE':str(gpus),'OMP_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false','HF_HUB_DISABLE_TELEMETRY':'1','HF_HUB_OFFLINE':'1','HALO_GPTOSS_EXPERT_UNPADDING':'1','HALO_FA4_PADDING_SCATTER':'1','HALO_FUSED_GLU':'1'}
    command = [sys.executable,'-B','scripts/benchmarks/reference/compare.py','run',row,'--base',BASE,'--root',str(root/'official-reference'),'--out',str(out/'comparison'),'--repeats','3','--timeout','600']
    (out/'command.json').write_text(json.dumps(command,indent=2))
    supervision = [sys.executable,'-B',str(root/'owned_process.py'),'--timeout',str(max(1,deadline-time.time()-180)),'--cleanup-timeout','15','--cwd',str(repo),'--log',str(out/'driver.log'),'--status',str(out/'supervisor.json'),'--',*command]
    process = None
    try:
        process = subprocess.Popen(supervision,env=env)
        code = process.wait(timeout=max(1,deadline-time.time()-120))
        summary = {'returncode':code,'elapsed_s':time.time()-started,'row':row}
        (out/'exit.json').write_text(json.dumps(summary,indent=2))
        print((out/'driver.log').read_text()[-10000:])
        return summary
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        volume.commit()


@app.function(image=image, gpu='B200:8', cpu=(32,32), memory=(786432,786432), timeout=6600, startup_timeout=300, retries=0, max_containers=1, scaledown_window=2, volumes={'/submission':volume})
def ep1(absolute_stop):
    return run_reference('gpt-oss-20b-sft-par-ep1',8,absolute_stop)


@app.function(image=image, gpu='B200:2', cpu=(16,16), memory=(393216,393216), timeout=6600, startup_timeout=300, retries=0, max_containers=1, scaledown_window=2, volumes={'/submission':volume})
def ep2(absolute_stop):
    return run_reference('gpt-oss-20b-sft-ep2',2,absolute_stop)


@app.local_entrypoint()
def main(phase: str = 'prepare'):
    if phase not in ('prepare','ep1','ep2'):
        raise ValueError(phase)
    fn = {'prepare':prepare,'ep1':ep1,'ep2':ep2}[phase]
    absolute_stop = time.time() + (7500 if phase == 'prepare' else 6900)
    call = fn.spawn() if phase == 'prepare' else fn.spawn(absolute_stop)
    try:
        while True:
            if time.time() >= absolute_stop:
                call.cancel(terminate_containers=True)
                raise TimeoutError('Absolute reservation expired')
            try:
                result = call.get(timeout=min(30,absolute_stop-time.time()))
                break
            except (TimeoutError, modal.exception.TimeoutError):
                continue
        (ROOT/('official-'+phase+'-result.json')).write_text(json.dumps(result,indent=2))
        print(json.dumps(result,indent=2))
        if result.get('returncode',0):
            raise RuntimeError('Official phase failed; evidence is preserved')
    finally:
        call.cancel(terminate_containers=True)
