import hashlib,json,math,statistics,sys
from pathlib import Path
import yaml
sys.path.insert(0,'/root/repos/tax/halo-original-baseline')
from scripts.benchmarks.reference import judging as j
root=Path(sys.argv[1]);driver=json.loads((root/'driver.json').read_text());assert driver['status']=='completed'
checks={};runs={};ref=None;config=None;hashes={}
for label,role in driver['order']:
 p=root/label;r=json.loads((p/'recording.json').read_text());o=json.loads((p/'graph-observation.json').read_text());launch=json.loads((p/'launch.json').read_text());c=yaml.safe_load((p/'config.yaml').read_text());c.pop('output_dir');runs[label]=r
 for f in ['recording.json','graph-observation.json','launch.json','config.yaml','layer_training.py']:hashes[label+'/'+f]=hashlib.sha256((p/f).read_bytes()).hexdigest()
 checks[label+'/source']=hashes[label+'/layer_training.py']==driver['wrapper_sha256']==o['wrapper_sha256']==launch['wrapper_sha256']
 checks[label+'/complete']=o['status']=='completed' and launch['exit_code']==0 and o['role']==role and r['num_steps']==100
 checks[label+'/coverage']=len(o['layers'])==36 and all(s['calls']==100 for s in o['layers'])
 checks[label+'/captures']=all(('capture_s' in s)==(role=='candidate') for s in o['layers'])
 checks[label+'/finite']=all(math.isfinite(x) for x in r['losses']+r['grad_norms'])
 if ref is None:ref=r;config=c
 checks[label+'/config']=c==config
 for k in ['batch_digests','layout_digests','tokens_per_step_list','samples_per_step_list','data_verification','order_verification','halo_commit']:checks[label+'/'+k]=r[k]==ref[k]
 checks[label+'/data']=r['data_verification']['result']=='exact match' and r['order_verification']['canonical_rows_by_rank']=={'0':list(range(100))}
base=[runs[f'pair{i}-baseline'] for i in range(1,4)];head=[runs[f'pair{i}-candidate'] for i in range(1,4)]
quality={'step1':j.check_step1_loss([r['losses'][0] for r in base],[r['losses'][0] for r in head])}
for i,r in enumerate(head):
 quality[f'{i+1}/series']=j.check_series([b['losses'] for b in base],r['losses'],j.LOSS_BAND_FROM_STEP,j.LOSS_SERIES_FLOOR)
 quality[f'{i+1}/mean']=j.check_window_mean([b['losses'] for b in base],r['losses'],j.LOSS_BAND_FROM_STEP,j.LOSS_MEAN_FLOOR)
for k,v in quality.items():checks['quality/'+k]=v['pass']
br=[r['cluster_tokens_per_second'] for r in base];hr=[r['cluster_tokens_per_second'] for r in head]
pairs=[]
for i,(b,h) in enumerate(zip(base,head),1):
 pairs.append({'pair':i,'baseline_tps':br[i-1],'candidate_tps':hr[i-1],'ratio':hr[i-1]/br[i-1], 'baseline_step_ms':b['steady_wall_s']/95*1000,'candidate_step_ms':h['steady_wall_s']/95*1000,'mean2plus_loss_delta':statistics.mean(h['losses'][1:])/statistics.mean(b['losses'][1:])-1,'max_relative_loss_delta':max(abs(y/x-1) for x,y in zip(b['losses'],h['losses'])),'norm_ratio_range':[min(y/x for x,y in zip(b['grad_norms'],h['grad_norms'])),max(y/x for x,y in zip(b['grad_norms'],h['grad_norms']))],'allocated_gib':[b['peak_mem_allocated_gib'],h['peak_mem_allocated_gib']],'reserved_gib':[b['peak_mem_reserved_gib'],h['peak_mem_reserved_gib']],'startup_s':[b['time_to_first_step_s'],h['time_to_first_step_s']]})
out={'passed':all(checks.values()),'checks':checks,'quality':quality,'pairs':pairs,'median_baseline_tps':statistics.median(br),'median_candidate_tps':statistics.median(hr),'median_rate_ratio':statistics.median(hr)/statistics.median(br),'median_paired_ratio':statistics.median(p['ratio'] for p in pairs),'noise_margin':j.noise_margin(br,hr),'within_noise':j.is_within_noise(br,hr),'noise_adjusted_speedup':j.speedup(br,hr),'hashes':hashes,'judging_sha256':hashlib.sha256(Path(j.__file__).read_bytes()).hexdigest(),'scope':'Local ARM GB200 GPU3 original37fee fixedcanonicalQwen4B4096batch1; externalgraphprototype; stockloss checks do not prove longtrainingquality or rawgradientidentity; no official result block.'}
(root/'paired-audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k not in ['checks','hashes','quality']},indent=2));assert out['passed']
