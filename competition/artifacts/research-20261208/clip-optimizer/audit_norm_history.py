"""CPU descriptive cross-run norm audit. Outlier ratios are not newly invented acceptance gates."""
import hashlib,json,statistics
from pathlib import Path
root=Path('/root/halo-runs/research-20261208')
basepaths=[root/'model-selection/measure-4096/recording.json',root/'mxfp8/head-screen-01/baseline/recording.json',
 *[root/f'mxfp8/head-paired-01/{r}/recording.json' for r in ('warmup-baseline','pair1-baseline','pair2-baseline','pair3-baseline')],
 root/'cudagraph/screen04-baseline/recording.json',root/'clip-optimizer/screen-01/baseline/recording.json']
records={str(p.relative_to(root)):json.loads(p.read_text()) for p in basepaths}
ref=next(iter(records.values()))
checks={k:len(r['grad_norms'])==100 and r['halo_commit']==ref['halo_commit'] and all(r[x]==ref[x] for x in ('batch_digests','layout_digests','tokens_per_step_list','samples_per_step_list','order_verification','data_verification')) for k,r in records.items()}
assert all(checks.values())
median=[statistics.median(r['grad_norms'][i] for r in records.values()) for i in range(100)]
spread=[];outliers=[]
for i in range(100):
 vals={k:r['grad_norms'][i] for k,r in records.items()};lo=min(vals.values());hi=max(vals.values())
 spread.append({'step':i+1,'min':lo,'max':hi,'max_min_ratio':hi/lo,'median':median[i],'values':vals})
 for k,v in vals.items():
  if v/median[i]>1.5 or v/median[i]<2/3:outliers.append({'run':k,'step':i+1,'norm':v,'step_baseline_median':median[i],'ratio_to_median':v/median[i]})
candidates={}
for p in [root/'clip-optimizer/screen-01/candidate/recording.json',root/'mxfp8/head-paired-01/pair1-candidate/recording.json',root/'cudagraph/screen04-candidate/recording.json']:
 r=json.loads(p.read_text());candidates[str(p.relative_to(root))]=[{'step':i+1,'norm':v,'baseline_median':median[i],'ratio_to_median':v/median[i],'baseline_min':spread[i]['min'],'baseline_max':spread[i]['max']} for i,v in enumerate(r['grad_norms']) if v/median[i]>1.5 or v/median[i]<2/3]
out={'baseline_trajectory_count':len(records),'comparability_checks':checks,'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in basepaths},'baseline_outliers_descriptive_only':outliers,'perstep_spread':spread,'candidate_descriptive_outliers':candidates,
 'selection':'All known completed100-step originalBF16 Qwen4096 canonical baseline screen/repeat recordings; compile and different sequence length excluded; profiles not treated as comparable timing runs.',
 'caveats':'Independent trajectories, not same-weight same-gradient execution. Ratio1.5 is descriptive search only, not acceptance threshold. Scalar logs cannot attribute raw gradients or causal source.'}
(root/'clip-optimizer/norm-history-audit.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({'count':len(records),'baseline_outliers':outliers,'candidate_outliers':candidates,'largest_baseline_spreads':sorted(spread,key=lambda x:x['max_min_ratio'],reverse=True)[:5]},indent=2))
