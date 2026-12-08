"""Read-only CPU audit of original recorder plus deferred dense sidecars."""
import hashlib,json,math,statistics,sys
from pathlib import Path
sys.path.insert(0,'/workspace')
from scripts.benchmarks.reference import judging as j
root=Path(sys.argv[1]);driver=json.loads((root/'driver.json').read_text());assert driver['status']=='completed'
checks={};records={};raw={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for role in ('baseline','candidate'):
 d=root/role;r=json.loads((d/'recording.json').read_text());o=json.loads((d/'clip-observation.json').read_text());p=json.loads((d/'runtime-provenance.json').read_text());records[role]=r
 for f in ('recording.json','clip-observation.json','runtime-provenance.json','config.yaml'):raw[role+'/'+f]=sha(d/f)
 checks[role+'/completed']=r['num_steps']==100 and o['status']=='completed' and len(r['losses'])==len(r['grad_norms'])==100
 checks[role+'/source']=r['halo_commit']==driver['source_commit'] and all(any(Path(k).name==n and v==h for k,v in o['source_sha256'].items()) for n,h in driver['external_pins'].items())
 checks[role+'/canonical']=r['data_verification']['result']=='exact match' and r['data_verification']['rows_checked']==100 and r['order_verification']['canonical_rows_by_rank']=={'0':list(range(100))}
 checks[role+'/finite']=all(math.isfinite(x) for x in r['losses']+r['grad_norms'])
 b=o['observation'];checks[role+'/coverage']=[x['step'] for x in b['calls']]==list(range(1,101)) and all(x['eligible'] and x['applied']==(role=='candidate') and x['reason'] is None for x in b['calls'])
 checks[role+'/pending-cleared']=b['scale_cleared_step_ends']==100
 checks[role+'/skip-guard']=b['nonfinite_steps_skipped']==0
 checks[role+'/causal']=b['causal_shift_guard'] is True
 checks[role+'/image']=p['Image']==driver['image']
 checks[role+'/gpu2']='CUDA_VISIBLE_DEVICES=2' in p['Env'] and o['cuda_visible_devices']=='2'
 checks[role+'/source-ro']=any(x['Destination']=='/workspace' and not x['RW'] and x['Source']=='/root/repos/tax/halo-original-baseline' for x in p['Mounts'])
a,b=records['baseline'],records['candidate']
for k in ('batch_digests','layout_digests','tokens_per_step_list','samples_per_step_list','order_verification','data_verification'):checks['same/'+k]=a[k]==b[k]
quality={'step1':j.check_step1_loss([a['losses'][0]],[b['losses'][0]]),'series':j.check_series([a['losses']],b['losses'],j.LOSS_BAND_FROM_STEP,j.LOSS_SERIES_FLOOR),'mean':j.check_window_mean([a['losses']],b['losses'],j.LOSS_BAND_FROM_STEP,j.LOSS_MEAN_FLOOR)}
for k,v in quality.items():checks['quality/'+k]=v['pass']
result={'passed':all(checks.values()),'checks':checks,'quality':quality,'losses_exact':a['losses']==b['losses'],'norms_exact':a['grad_norms']==b['grad_norms'],
 'max_loss_relative_delta':max(abs(y/x-1) for x,y in zip(a['losses'],b['losses'])),
 'norm_ratio_range':[min(y/x for x,y in zip(a['grad_norms'],b['grad_norms'])),max(y/x for x,y in zip(a['grad_norms'],b['grad_norms']))],
 'mean_loss2plus_delta':statistics.mean(b['losses'][1:])/statistics.mean(a['losses'][1:])-1,
 'raw_sha256':raw,'timing_eligible':False,'timing_reason':'Shared-node diagnostic; other GPU jobs active. No throughput claim.',
 'peak_allocated_gib':[a['peak_mem_allocated_gib'],b['peak_mem_allocated_gib']],
 'raw_gradient_contract':'Candidate .grad remains unscaled until zero_grad; audited callbacks do not observe clipped gradients.',
 'scope':'Finite100-step fixed config. Component raw params/moments/RNG exact tests separate. Full model scalar equality is not raw weight equality; no raw denominators captured.'}
(root/'screen-audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ('checks','raw_sha256','quality')},indent=2));assert result['passed']
