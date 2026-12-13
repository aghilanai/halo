"""CPU-only unchanged stock report and raw rejudging after the matrix closes."""
import json
from pathlib import Path
import modal

ROOT=Path(__file__).resolve().parent
BASE='37fee13fca39a47b7ee4d3b357ec468f66b514ff'
HEAD='d1099a05fbbdb2fff704645a3eeed76978b12589'
IMAGE='public.ecr.aws/whitecircle/halo@sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c'
app=modal.App('halo-final-cpu-audit-allocator05')
image=modal.Image.from_registry(IMAGE,platform='linux/amd64').entrypoint([])
volume=modal.Volume.from_name('halo-submission-20261208',version=2)

@app.function(image=image,cpu=(8,8),memory=(32768,32768),timeout=300,startup_timeout=300,retries=0,max_containers=1,scaledown_window=2,volumes={'/submission':volume})
def audit():
    import hashlib
    import os
    import subprocess
    import sys
    import time
    began=time.time();root=Path('/submission');raw=root/'final-20261212/ep1-validation-allocator-05/comparison';out=root/'final-20261212/audit-allocator05';out.mkdir(exist_ok=False)
    os.environ.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1');sys.dont_write_bytecode=True
    repo=Path('/tmp/halo-final-audit-head');bundle=root/'inputs/submission.bundle'
    def sha(path):
        with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    try:
        assert sha(bundle)=='6df6fc42fc55f8816a74e38346a88de587bf78f741b6a679ecaecef4c8daca0f'
        subprocess.run(['git','clone',str(bundle),str(repo)],check=True,timeout=90)
        subprocess.run(['git','checkout','--detach',HEAD],cwd=repo,check=True,timeout=30)
        assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()==HEAD
        command=[sys.executable,'-B','scripts/benchmarks/reference/compare.py','report',str(raw)]
        (out/'command.json').write_text(json.dumps(command,indent=2)+'\n')
        with (out/'stock-report.txt').open('x') as log:completed=subprocess.run(command,cwd=repo,stdout=log,stderr=subprocess.STDOUT,timeout=120)
        sys.path.insert(0,str(repo))
        from scripts.benchmarks.reference import judging
        from scripts.benchmarks.reference.rows import load_rows,Point
        result=json.loads((raw/'result.json').read_text());row=load_rows()[result['row']];checks={};rejudged=[]
        checks['stock_report_success']=completed.returncode==0
        checks['original_source']=result['base_commit']==BASE and result['head_commit']==HEAD and not result['kit_modified'] and not result['head_changed_during_run']
        checks['full_matrix']=result['points_complete'] and not result['points_missing'] and not result['points_outside_row']
        for name,digest in result['kit'].items():checks['kit/'+name]=sha(repo/name)==digest['head']==digest['base']
        for point in result['points']:
            arms={}
            for side in ('base','head'):
                recordings=[]
                for repeat in range(1,result['repeats']+1):
                    directory=raw/point['key']/f'{side}-{repeat}';label=f"{point['key']}/{side}-{repeat}";launch=json.loads((directory/'launch.json').read_text())
                    checks['outcome/'+label]=launch['outcome'] in ('fits','does not fit')
                    if launch['outcome']=='fits':
                        recording=json.loads((directory/'recording.json').read_text());checks['config/'+label]=recording['config_sha256']==sha(directory/'config.yaml');checks['rows/'+label]=recording['num_steps']==25 and recording['world_size']==8 and recording['data_parallel_size']==8 and recording['measured_from_step']==6
                        recording['launch_dir']=point[f'{side}_launches'][repeat-1]['dir'];recordings.append(recording)
                    else:recordings.append(None)
                arms[side]=recordings
            seq,batch=map(int,point['key'].split('x'));fresh=judging.judge_point(Point(seq,batch),arms['base'],arms['head'],row['checks'],row['unit']);checks['raw_point/'+point['key']]=fresh==point;rejudged.append(fresh)
        checks['raw_row']=judging.judge_row(rejudged)==result['verdict']
        checks['no_result_block_problems']=not judging.result_block_problems(result)
        report={'passed':all(checks.values()),'checks':checks,'result_sha256':sha(raw/'result.json'),'stock_report_returncode':completed.returncode,'verdict':result['verdict'],'elapsed_s':time.time()-began,'image':IMAGE}
        (out/'independent-raw-audit.json').write_text(json.dumps(report,indent=2)+'\n')
        return {'passed':report['passed'],'checks':len(checks),'output':str(out),'elapsed_s':time.time()-began}
    finally:volume.commit()

@app.local_entrypoint()
def main():
    result=audit.remote();(ROOT/'cpu-final-audit-result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2));assert result['passed'], 'Independent raw audit failed'
