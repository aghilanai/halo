"""CPU-only independent execution/occupancy/arithmetic audit of paired-04.
The unchanged stock numerical judge is run separately by audit_paired.py.
"""
import hashlib,json,math,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parent
RUN=ROOT/'paired-04'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def close(a,b):return math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-9)
plan=json.loads((ROOT/'paired04-launch-plan.json').read_text())
driver=json.loads((RUN/'driver.json').read_text())
judge=json.loads((RUN/'paired-audit.json').read_text())
expected=[('warmup-baseline','baseline'),('warmup-candidate','candidate'),('pair1-baseline','baseline'),('pair1-candidate','candidate'),('pair2-candidate','candidate'),('pair2-baseline','baseline'),('pair3-baseline','baseline'),('pair3-candidate','candidate')]
checks={'driver_completed':driver['status']=='completed','eight_runs':len(driver['records'])==8,
'prespecified_order':driver['order']==[list(x) for x in expected],
'unchanged_frozen_runner':all(sha(p)==value for p,value in plan['files_sha256'].items()),
'stock_numerical_and_source_audit':judge['passed']}
for rec,(label,role) in zip(driver['records'],expected,strict=True):
 p=RUN/label;r=json.loads((p/'recording.json').read_text());o=json.loads((p/'graph-observation.json').read_text());launch=json.loads((p/'launch.json').read_text());cmd=launch['command']
 checks[label+'/exit0']=rec['exit_code']==launch['exit_code']==0
 checks[label+'/monitor_present']=bool(rec['occupancy_samples'])
 checks[label+'/no_foreign_gpu_process']=all(s['foreign_pids']==[] for s in rec['occupancy_samples']) and 'foreign_pids' not in rec
 checks[label+'/image_pinned']=plan['image'] in cmd
 checks[label+'/physical_gpu3']=('CUDA_VISIBLE_DEVICES=3' in cmd)
 cpu_sets=[arg.split('=',1)[1] for arg in cmd if arg.startswith('--cpuset-cpus=')] + [cmd[i+1] for i,arg in enumerate(cmd[:-1]) if arg=='--cpuset-cpus']
 checks[label+'/cpu_scope']=(cpu_sets==['72-143'] and 'OMP_NUM_THREADS=4' in cmd)
 checks[label+'/source_readonly']=('/root/repos/tax/halo-original-baseline:/workspace:ro' in cmd)
 checks[label+'/wrapper_pinned']=sha(p/'layer_training.py')==driver['wrapper_sha256']==o['wrapper_sha256']==launch['wrapper_sha256']
 checks[label+'/steps']=r['num_steps']==100 and r['measured_from_step']==6 and len(r['step_times_s'])==100
 checks[label+'/finite_positive_steps']=all(math.isfinite(t) and t>0 for t in r['step_times_s'])
 checks[label+'/full_workload']=r['tokens_per_step_list']==[4096]*100 and r['samples_per_step_list']==[1]*100
 checks[label+'/steady_wall']=close(sum(r['step_times_s'][5:]),r['steady_wall_s'])
 checks[label+'/steady_tokens']=r['steady_tokens']==95*4096
 checks[label+'/rate_arithmetic']=close(r['steady_tokens']/r['steady_wall_s'],r['tokens_per_second_per_gpu']) and close(r['tokens_per_second_per_gpu'],rec['rate'])
 checks[label+'/single_gpu']=r['world_size']==r['data_parallel_size']==1
 checks[label+'/canonical_rows']=r['order_verification']['canonical_rows_by_rank']=={'0':list(range(100))}
 checks[label+'/capture']=len(o['layers'])==36 and all(s['calls']==100 and (('capture_s' in s)==(role=='candidate')) for s in o['layers'])
checks['sequential_launches']=all(a['end_epoch']<=b['start_epoch'] for a,b in zip(driver['records'],driver['records'][1:]))
report={'passed':all(checks.values()),'checks':checks,'passed_checks':sum(checks.values()),'total_checks':len(checks),
'stock_judge_result':{k:judge[k] for k in ('median_baseline_tps','median_candidate_tps','median_rate_ratio','median_paired_ratio','noise_margin','within_noise','noise_adjusted_speedup')},
'pair_details':judge['pairs'],'hashes':{str(p):sha(p) for p in (RUN/'driver.json',RUN/'paired-audit.json',ROOT/'paired04-launch-plan.json',Path(__file__))},
'scope':'Local ARM GB200 GPU3 external graph prototype, same canonical4096batch1/100step workload; all8runs monitored every2seconds for foreign GPUprocesses. Not a certifiedexclusiveGPU reservation and not an official submission matrix.',
'qualification':'Single-layer deterministicAA/graph464metrics exact separately. NormalFA4 wholemodel losses judged byunchanged stockfloors/range; no bit-exact wholemodeltrajectory claim, no productionintegration.'}
(RUN/'independent-integrity-audit-v2.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ('checks','pair_details','hashes')},indent=2))
assert report['passed'],[k for k,v in checks.items() if not v]
