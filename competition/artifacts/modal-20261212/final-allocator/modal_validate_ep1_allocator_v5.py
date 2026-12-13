"""Bounded stock eight-B200 EP1 validation; no kit or dependency changes."""
from pathlib import Path
import json
import modal

ROOT = Path(__file__).resolve().parent
BASE = '37fee13fca39a47b7ee4d3b357ec468f66b514ff'
HEAD = 'd1099a05fbbdb2fff704645a3eeed76978b12589'
IMAGE = 'public.ecr.aws/whitecircle/halo@sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c'
ROW = 'gpt-oss-20b-sft-par-ep1'
app = modal.App('halo-final-ep1-validation-20261212-allocator-v5')
image = modal.Image.from_registry(IMAGE, platform='linux/amd64').entrypoint([])
volume = modal.Volume.from_name('halo-submission-20261208', version=2)


def phase_points(lengths):
    return ','.join(f'{length}x{batch}' for length in lengths for batch in ('1', 'max'))


@app.function(image=image, gpu='B200:8', cpu=(32, 32), memory=(786432, 786432), timeout=19200, startup_timeout=300, retries=0, max_containers=1, scaledown_window=2, volumes={'/submission': volume})
def validate():
    import csv
    import hashlib
    import os
    import platform
    import shutil
    import subprocess
    import sys
    import time

    began = time.time()
    deadline = began + 19000
    root = Path('/submission')
    out = root / 'final-20261212/ep1-validation-allocator-05'
    out.mkdir(parents=True, exist_ok=False)
    scratch = Path('/tmp/halo-final-validation')
    scratch.mkdir(exist_ok=False)
    repo = scratch / 'head'
    def save(name, value):
        (out / name).write_text(json.dumps(value, indent=2) + '\n')
    def digest(path):
        with Path(path).open('rb') as handle:
            return hashlib.file_digest(handle, 'sha256').hexdigest()
    def git(*args):
        return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()
    env = {**os.environ, 'HF_HOME':str(root/'hf'), 'HF_DATASETS_CACHE':str(root/'hf/datasets'), 'TMPDIR':str(scratch), 'HALO_DATA_ROOT':str(root), 'PYTHONDONTWRITEBYTECODE':'1', 'CUDA_VISIBLE_DEVICES':'0,1,2,3,4,5,6,7', 'CUDA_DEVICE_ORDER':'PCI_BUS_ID', 'CUDA_DEVICE_MAX_CONNECTIONS':'1', 'NVLINK_DOMAIN_SIZE':'8', 'OMP_NUM_THREADS':'1', 'TOKENIZERS_PARALLELISM':'false', 'HF_HUB_DISABLE_TELEMETRY':'1', 'HF_HUB_OFFLINE':'1', 'HALO_GPTOSS_EXPERT_UNPADDING':'1', 'HALO_FA4_PADDING_SCATTER':'1', 'HALO_FUSED_GLU':'1'}
    assert not env.get('PYTORCH_ALLOC_CONF'), 'Conflicting modern allocator alias'
    env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    os.environ.update(env)
    sys.dont_write_bytecode = True
    save('claim.json', {'started':began, 'deadline':deadline, 'max_runtime_s':19200, 'startup_bound_s':300, 'gpu_count':8, 'retries':0, 'budget_reservation_usd':366.0828764444445, 'scope':'Single whole-matrix stock reference EP1, full GC both sides; canonical rows do not exercise padding removal. Fresh common expandable-segments allocator; exact2048x32 both-source preflights followed by fresh whole matrix. Previous failed full04 and negative smoke retained.'})
    volume.commit()
    process = None
    results = []
    try:
        assert platform.machine() == 'x86_64'
        ephemeral_before = Path('/proc/sys/net/ipv4/ip_local_port_range').read_text().strip()
        sysctl = subprocess.run(['sysctl','-w','net.ipv4.ip_local_port_range=32768 60999'], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=15)
        ephemeral_after = Path('/proc/sys/net/ipv4/ip_local_port_range').read_text().strip()
        save('network-preflight.json', {'before':ephemeral_before,'after':ephemeral_after,'returncode':sysctl.returncode,'output':sysctl.stdout,'reason':'Unmodified stock free_port requires pool20000 below ephemeral floor.'})
        assert sysctl.returncode == 0 and ephemeral_after.split() == ['32768','60999']
        assert shutil.disk_usage(scratch).free > 40 * 1024**3
        hardware = list(csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid,memory.total,memory.used','--format=csv,noheader,nounits'],text=True).splitlines()))
        assert len(hardware) == 8 and all('B200' in item[1] and float(item[4]) < 2000 for item in hardware)
        save('hardware.json', {'image':IMAGE, 'machine':platform.machine(), 'gpus':hardware})
        topology = subprocess.run(['nvidia-smi','topo','-m'], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
        (out/'topology.txt').write_text(topology.stdout)
        save('topology-status.json', {'returncode':topology.returncode,'required_for_validation':False,'note':'Modal may restrict NVML topology. Stock CUDA/NCCL training remains mandatory.'})
        bundle = root/'inputs/submission.bundle'
        assert digest(bundle) == '6df6fc42fc55f8816a74e38346a88de587bf78f741b6a679ecaecef4c8daca0f'
        supervisor = root/'owned_process.py'
        assert digest(supervisor) == 'd7471f7dbaebf69c38e8901f21cda26673352aa6f4ecde883249a00c89e63dac'
        subprocess.run(['git','clone',str(bundle),str(repo)], check=True, timeout=180)
        subprocess.run(['git','checkout','--detach',HEAD], cwd=repo, check=True, timeout=60)
        assert git('rev-parse','HEAD') == HEAD and not git('status','--porcelain')
        subprocess.run(['git','merge-base','--is-ancestor',BASE,HEAD], cwd=repo, check=True)
        snapshot = root/'hf/hub/models--unsloth--gpt-oss-20b-BF16/snapshots/cc89b3e7fd423253264883a80a4fa5abc619649f'
        index = json.loads((snapshot/'model.safetensors.index.json').read_text())
        shards = sorted(set(index['weight_map'].values()))
        assert len(shards) == 9 and all((snapshot/p).is_file() for p in shards)
        save('source.json', {'head':HEAD, 'head_tree':git('rev-parse',HEAD+'^{tree}'), 'base':BASE, 'base_tree':git('rev-parse',BASE+'^{tree}'), 'clean':True, 'bundle_sha256':digest(bundle), 'model_id':'unsloth/gpt-oss-20b-BF16', 'model_revision':snapshot.name, 'cached_model_bytes':sum((snapshot/p).stat().st_size for p in shards), 'cache_condition':'Existing immutable Modal Volume snapshot; no downloads or installs. Linux page cache may warm across launches.', 'environment':{k:env[k] for k in ('HF_HOME','CUDA_VISIBLE_DEVICES','NVLINK_DOMAIN_SIZE','HALO_GPTOSS_EXPERT_UNPADDING','HALO_FA4_PADDING_SCATTER','HALO_FUSED_GLU','PYTORCH_CUDA_ALLOC_CONF')}})
        sys.path.insert(0, str(repo))
        from scripts.benchmarks.reference.rows import load_rows, data_dir
        from scripts.benchmarks.reference.provenance import require_data
        row = load_rows()[ROW]
        assert row['nproc'] == row['dp'] == 8
        assert row['model']['revision'] == snapshot.name
        data_root = root/'official-reference'
        def ready(length):
            directory = data_dir(data_root, ROW, length)
            return (directory/'canonical.jsonl.sha256').is_file() and (directory/'build.json').is_file() and (directory/'halo').is_dir()
        assert all(ready(length) for length in (1024,2048,4096,8192,16384,32768))
        save('initial-data.json', require_data(data_root,row,(1024,2048,4096,8192,16384,32768)))
        volume.commit()
        from tests.common.ports import free_port
        save('stock-port-preflight.json', {'allocated_port':free_port()})
        allocator_script = """import json, torch
assert torch.cuda.memory.get_allocator_backend() == 'native'
x = torch.empty(8 * 1024 * 1024, device='cuda', dtype=torch.uint8)
torch.cuda.synchronize()
segments = torch.cuda.memory_snapshot()
assert any(s.get('is_expandable') is True and s['allocated_size'] >= x.numel() for s in segments), 'No active expandable CUDA segment'
print(json.dumps({'backend':torch.cuda.memory.get_allocator_backend(),'active_expandable_segments':sum(s.get('is_expandable') is True for s in segments),'torch':torch.__version__}))
"""
        allocator = subprocess.run([sys.executable,'-B','-c',allocator_script],env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=90)
        save('allocator-preflight.json', {'returncode':allocator.returncode,'stdout':allocator.stdout,'stderr':allocator.stderr,'script':allocator_script,'environment':{'PYTORCH_CUDA_ALLOC_CONF':env['PYTORCH_CUDA_ALLOC_CONF']}})
        assert allocator.returncode == 0, 'Allocator preflight failed'
        assert not any(t in allocator.stderr.lower() for t in ('not supported','unsupported','ignored')), 'Allocator warning requires investigation'
        post_memory = subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
        save('allocator-post-exit-memory.json', {'used_mib':post_memory.splitlines()})
        assert all(float(x) < 2000 for x in post_memory.splitlines()), 'CUDA context remains after subprocess exit'
        base_repo = scratch/'base'
        subprocess.run(['git','worktree','add','--detach',str(base_repo),BASE], cwd=repo, check=True, timeout=60)
        for role, checkout in [('base',base_repo),('head',repo)]:
            assert not (data_root/'measure'/ROW/'2048x32').exists(), 'Preserve prior exact-measure output before starting a fresh attempt'
            actual_commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=checkout,text=True).strip()
            assert actual_commit == (BASE if role=='base' else HEAD)
            assert not subprocess.check_output(['git','status','--porcelain'],cwd=checkout,text=True).strip()
            measure_command = ['python','scripts/benchmarks/reference/compare.py','measure',ROW,'--point','2048x32']
            measure_started = time.time()
            save('reproduce-'+role+'-command.json', {'command':measure_command,'cwd':str(checkout),'commit':actual_commit,'REF_ROOT':str(data_root)})
            supervision = [sys.executable,'-B',str(supervisor),'--timeout','900','--cleanup-timeout','15','--cwd',str(checkout),'--log',str(out/('reproduce-'+role+'.log')),'--status',str(out/('reproduce-'+role+'-supervisor.json')),'--',*measure_command]
            process = subprocess.Popen(supervision,env={**env,'REF_ROOT':str(data_root)})
            while process.poll() is None:
                if time.time() > deadline:
                    process.terminate()
                    raise TimeoutError('Absolute reservation deadline during preflight')
                volume.commit()
                time.sleep(10)
            code = process.returncode
            measure_output = data_root/'measure'/ROW/'2048x32'
            if measure_output.exists():
                measure_output.rename(out/('reproduce-'+role))
            save('reproduce-'+role+'-exit.json', {'returncode':code,'wall_s':time.time()-measure_started,'cold_or_warm_cache':'Uncontrolled prior JIT/page-cache state; reproduction validation only, not comparison timing.'})
            volume.commit()
            if code:
                raise RuntimeError(f'Exact clean {role} reproducecommand failed; no automatic retry')
        phases = [('full-matrix','all')]
        for phase, points in phases:
            if phase == 'full-matrix':
                volume.reload()
                if not all(ready(length) for length in (16384,32768)):
                    save('awaiting-data.json', {'state':'stopped_without_paid_wait','missing':[length for length in (16384,32768) if not ready(length)],'resume_same_out':str(out/'comparison')})
                    break
            remaining = deadline - time.time()
            if remaining < 700:
                save('deadline-stop.json', {'remaining_s':remaining, 'next_phase':phase})
                break
            command = [sys.executable,'-B','scripts/benchmarks/reference/compare.py','run',ROW,'--base',BASE,'--root',str(data_root),'--out',str(out/'comparison'),'--repeats','3','--timeout','600','--points',points]
            save(phase+'-command.json', command)
            supervision = [sys.executable,'-B',str(supervisor),'--timeout',str(min(remaining-60,1800) if phase=='smoke-1024x1' else remaining-60),'--cleanup-timeout','15','--cwd',str(repo),'--log',str(out/(phase+'.log')),'--status',str(out/(phase+'-supervisor.json')),'--',*command]
            process = subprocess.Popen(supervision, env=env)
            while process.poll() is None:
                if time.time() > deadline:
                    process.terminate()
                    raise TimeoutError('Absolute reservation deadline')
                volume.commit()
                time.sleep(10)
            code = process.returncode
            result_path = out/'comparison/result.json'
            if result_path.is_file():
                shutil.copyfile(result_path, out/(phase+'-result.json'))
            results.append({'phase':phase,'returncode':code,'elapsed_s':time.time()-began})
            save('phases.json',results)
            volume.commit()
            print(json.dumps(results[-1]), flush=True)
            if code:
                raise RuntimeError(f'Stock phase {phase} failed; no automatic retry')
        final = {'phases':results, 'elapsed_s':time.time()-began, 'full_matrix_completed':bool(results and results[-1]['phase']=='full-matrix' and results[-1]['returncode']==0)}
        save('exit.json', final)
        return final
    except BaseException as exc:
        save('failure.json', {'type':type(exc).__name__,'message':str(exc),'elapsed_s':time.time()-began})
        raise
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try: process.wait(timeout=25)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        volume.commit()


@app.local_entrypoint()
def main():
    result = validate.remote()
    (ROOT/'ep1-validation-allocator-05-result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
