"""CPU-only audit, reads raw records and the original unmodified judging functions."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import yaml

sys.path.insert(0,'/workspace')
from scripts.benchmarks.reference import judging as j

ROOT=Path(sys.argv[1])
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
driver=json.loads((ROOT/'driver.json').read_text())
assert driver['status']=='completed'
checks={};runs={};obs={};raw_hashes={}
def check(name,value):checks[name]=bool(value)
reference=None;common_cfg=None
for label,role in driver['order']:
    run=ROOT/label
    for name in ('recording.json','clip-observation.json','config.yaml','runtime-provenance.json'):
        raw_hashes[f'{label}/{name}']=sha(run/name)
    r=json.loads((run/'recording.json').read_text());o=json.loads((run/'clip-observation.json').read_text());v=json.loads((run/'runtime-provenance.json').read_text())
    runs[label]=r;obs[label]=o
    cfg=yaml.safe_load((run/'config.yaml').read_text())
    check(label+'/recorded-config',r['config_sha256']==sha(run/'config.yaml') and o['config']==cfg and any(Path(k).name=='config.yaml' and val==sha(run/'config.yaml') for k,val in o['source_sha256'].items()))
    cfg.pop('output_dir')
    if common_cfg is None:common_cfg=cfg
    check(label+'/same-config',cfg==common_cfg)
    check(label+'/completed',o['status']=='completed' and r['num_steps']==100 and len(r['losses'])==100 and len(r['grad_norms'])==100)
    check(label+'/commit',r['halo_commit']==driver['source_commit'])
    check(label+'/canonical',r['data_verification']['result']=='exact match' and r['data_verification']['rows_checked']==100 and r['data_verification']['rows_missing']==r['data_verification']['label_mismatches']==0)
    check(label+'/row-order',r['order_verification']['canonical_rows_by_rank']=={'0':list(range(100))})
    check(label+'/finite-loss-norm',all(math.isfinite(x) for x in r['losses']) and all(math.isfinite(x) and x>0 for x in r['grad_norms']))
    if reference is None:reference=r
    for key in ('batch_digests','layout_digests','tokens_per_step_list','samples_per_step_list','order_verification','data_verification'):
        check(label+'/'+key,r[key]==reference[key])
    b=o['observation']
    check(label+'/coverage',len(b['calls'])==100 and [c['step'] for c in b['calls']]==list(range(1,101)) and all(c['eligible'] and c['reason'] is None for c in b['calls']))
    check(label+'/dispatch',all(c['applied']==(role=='candidate') for c in b['calls']))
    check(label+'/normalization-contract',b['causal_shift_guard'] is True)
    check(label+'/cleared-scale',b['scale_cleared_step_ends']==100)
    check(label+'/nonfinite-skips',b['nonfinite_steps_skipped']==0)
    for file,digest in driver['external_pins'].items():
        check(label+'/source/'+file,any(Path(k).name==file and val==digest for k,val in o['source_sha256'].items()))
    check(label+'/cpu-affinity',v['CpusetCpus']=='72-143')
    check(label+'/live-image',v['Image']==driver['image'])
    env=dict(s.split('=',1) for s in v['Env'])
    check(label+'/GPU2',env['CUDA_VISIBLE_DEVICES']=='2' and o['cuda_visible_devices']=='2')
    check(label+'/source-mount-readonly',any(m['Destination']=='/workspace' and m['Source']=='/root/repos/tax/halo-original-baseline' and not m['RW'] for m in v['Mounts']))
base=[runs[f'pair{i}-baseline'] for i in (1,2,3)];head=[runs[f'pair{i}-candidate'] for i in (1,2,3)]
quality={}
quality['step1_loss']=j.check_step1_loss([r['losses'][0] for r in base],[r['losses'][0] for r in head])
for i,r in enumerate(head,1):
    quality[f'pair{i}/loss_band']=j.check_series([b['losses'] for b in base],r['losses'],j.LOSS_BAND_FROM_STEP,j.LOSS_SERIES_FLOOR)
    quality[f'pair{i}/loss_mean']=j.check_window_mean([b['losses'] for b in base],r['losses'],j.LOSS_BAND_FROM_STEP,j.LOSS_MEAN_FLOOR)
quality['warmup/loss_band']=j.check_series([runs['warmup-baseline']['losses']],runs['warmup-candidate']['losses'],j.LOSS_BAND_FROM_STEP,j.LOSS_SERIES_FLOOR)
quality['warmup/loss_mean']=j.check_window_mean([runs['warmup-baseline']['losses']],runs['warmup-candidate']['losses'],j.LOSS_BAND_FROM_STEP,j.LOSS_MEAN_FLOOR)
quality['warmup/step1_loss']=j.check_step1_loss([runs['warmup-baseline']['losses'][0]],[runs['warmup-candidate']['losses'][0]])
for name,value in quality.items():check('quality/'+name,value['pass'])
br=[r['cluster_tokens_per_second'] for r in base];hr=[r['cluster_tokens_per_second'] for r in head]
pairs=[]
for i,(b,h) in enumerate(zip(base,head),1):
    pairs.append({'pair':i,'baseline_tps':br[i-1],'candidate_tps':hr[i-1],'ratio':hr[i-1]/br[i-1],
      'baseline_mean_step_ms':1000*b['steady_wall_s']/95,'candidate_mean_step_ms':1000*h['steady_wall_s']/95,
      'mean_loss2plus_relative_delta':statistics.mean(h['losses'][1:])/statistics.mean(b['losses'][1:])-1,
      'max_abs_relative_loss_delta':max(abs(y/x-1) for x,y in zip(b['losses'],h['losses'])),
      'norm_ratio_range':[min(y/x for x,y in zip(b['grad_norms'],h['grad_norms'])),max(y/x for x,y in zip(b['grad_norms'],h['grad_norms']))],
      'losses_exact':b['losses']==h['losses'],'norms_exact':b['grad_norms']==h['grad_norms'],
      'peak_memory_gib':[b['peak_mem_allocated_gib'],h['peak_mem_allocated_gib']],
      'peak_reserved_gib':[b['peak_mem_reserved_gib'],h['peak_mem_reserved_gib']],
      'time_to_first_step_s':[b['time_to_first_step_s'],h['time_to_first_step_s']]})
out={'passed':all(checks.values()),'checks':checks,'quality':quality,'pairs':pairs,
     'baseline_median_tps':statistics.median(br),'candidate_median_tps':statistics.median(hr),
     'raw_median_rate_ratio':statistics.median(hr)/statistics.median(br),
     'median_paired_ratio':statistics.median(p['ratio'] for p in pairs),
     'paired_ratio_range':[min(p['ratio'] for p in pairs),max(p['ratio'] for p in pairs)],
     'original_repeat_deviation':j.repeat_deviation(br,hr),'original_noise_margin':j.noise_margin(br,hr),
     'original_within_noise':j.is_within_noise(br,hr),'original_noise_adjusted_speedup':j.speedup(br,hr),
     'all_entire_elapsed_s':{r['label']:r['entire_elapsed_s'] for r in driver['records']},
     'source_manifest_sha256':sha(ROOT/'source-manifest.json'),'raw_sha256':raw_hashes,
     'auditor_sha256':sha(__file__),'original_judging_sha256':sha('/workspace/scripts/benchmarks/reference/judging.py'),
     'scope':'Local ARM GB200 GPU2 CPU72-143/OMP4 isolated repeated validation; not Modal/officialscore. No raw denominator capture: original causal loss path and exact data/labels unchanged. No long-run quality equivalence claim.'}
(ROOT/'paired-audit.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k not in ('checks','raw_sha256','quality')},indent=2))
if not out['passed']:raise SystemExit(1)
