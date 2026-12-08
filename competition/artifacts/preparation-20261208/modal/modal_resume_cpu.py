"""CPU-only bounded canonical-data resume. No GPU function is defined."""
import hashlib
import json
import time
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parent
IMAGE = 'public.ecr.aws/whitecircle/halo@sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c'
app = modal.App('halo-reference-cpu-resume')
image = modal.Image.from_registry(IMAGE, platform='linux/amd64').entrypoint([])
volume = modal.Volume.from_name('halo-submission-20261208', version=2)
WORKER_SHA = hashlib.sha256((ROOT/'resume_cpu_worker.py').read_bytes()).hexdigest()


@app.function(image=image, cpu=(8,8), memory=(65536,65536), timeout=7200, startup_timeout=300, retries=0, max_containers=1, scaledown_window=2, volumes={'/submission': volume})
def prepare(attempt, worker_sha):
    import os
    import platform
    import subprocess
    import sys
    from huggingface_hub import snapshot_download
    root = Path('/submission'); directory = root/'preparation-attempts'/attempt
    directory.mkdir(parents=True, exist_ok=False)
    assert platform.machine() == 'x86_64'
    worker = root/'resume_cpu_worker.py'
    assert hashlib.sha256(worker.read_bytes()).hexdigest() == worker_sha
    os.environ.update(HF_HOME=str(root/'hf'), HF_DATASETS_CACHE=str(root/'hf/datasets'), HF_HUB_DISABLE_TELEMETRY='1', CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', TMPDIR=str(root/'tmp'), HALO_DATA_ROOT=str(root), TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='8')
    (root/'tmp').mkdir(exist_ok=True)
    models = []
    for model, revision in [('openai/gpt-oss-20b','6cee5e81ee83917806bbde320786a8fb61efebee'),('unsloth/gpt-oss-20b-BF16','cc89b3e7fd423253264883a80a4fa5abc619649f')]:
        path = Path(snapshot_download(model, revision=revision, cache_dir=str(root/'hf/hub'), local_files_only=True, token=False))
        index = json.loads((path/'model.safetensors.index.json').read_text())
        shards = sorted(set(index['weight_map'].values()))
        assert shards and all((path/name).is_file() and (path/name).stat().st_size>0 for name in shards)
        models.append({'model': model, 'revision': revision, 'shards': len(shards), 'shard_bytes': sum((path/n).stat().st_size for n in shards), 'index_total_size': index.get('metadata',{}).get('total_size')})
    for name, commit in [('official-base','37fee13fca39a47b7ee4d3b357ec468f66b514ff'),('official-head','d1099a05fbbdb2fff704645a3eeed76978b12589')]:
        assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=root/name,text=True).strip() == commit
        assert not subprocess.check_output(['git','status','--porcelain'],cwd=root/name,text=True).strip()
    provenance = {'models_offline': models, 'image': IMAGE, 'worker_sha256': worker_sha, 'attempt': attempt, 'gpu_requested': False}
    (directory/'preflight.json').write_text(json.dumps(provenance,indent=2)+'\n'); volume.commit()
    logpath = directory/'official-prepare.log'
    try:
        with logpath.open('x') as log:
            process = subprocess.run([sys.executable,'-B',str(worker),'--attempt',attempt,'--timeout','6500'], stdout=log, stderr=subprocess.STDOUT, timeout=6600)
        result = {'returncode':process.returncode,'attempt':attempt,'provenance':provenance,'log_tail':logpath.read_text()[-3000:]}
        (directory/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        return result
    finally:
        volume.commit()


@app.local_entrypoint()
def main(attempt: str):
    assert attempt and all(c.isalnum() or c in '-_' for c in attempt)
    call = prepare.spawn(attempt, WORKER_SHA)
    try:
        deadline = time.time()+7500
        while True:
            if time.time()>deadline: raise TimeoutError('CPU reservation expired')
            try:
                result = call.get(timeout=30)
                break
            except (TimeoutError,modal.exception.TimeoutError): pass
        path = ROOT/('resume-'+attempt+'-result.json')
        with path.open('x') as f: json.dump(result,f,indent=2)
        print(json.dumps(result,indent=2))
        if result['returncode']: raise RuntimeError('CPU preparation failed; preserve attempt artifacts')
    finally:
        call.cancel(terminate_containers=True)
