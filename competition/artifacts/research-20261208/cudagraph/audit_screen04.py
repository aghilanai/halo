import ast,json,pathlib,hashlib,statistics,math
root=pathlib.Path(__file__).resolve().parent
judge=pathlib.Path('/root/repos/tax/halo-original-baseline/scripts/benchmarks/reference/judging.py');tree=ast.parse(judge.read_text());names={'_relative_band','check_step1_loss','check_series','check_window_mean'}
# Execute only unchanged pure numerical functions/constants from frozen judging.py.
selected=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)]
for node in tree.body:
 if isinstance(node,ast.FunctionDef) and node.name in names:selected.append(node)
 if isinstance(node,ast.Assign) and all(isinstance(t,ast.Name) and t.id in {'STEP1_LOSS_FLOOR','LOSS_SERIES_FLOOR','LOSS_BAND_FROM_STEP','LOSS_MEAN_FLOOR','LOSS_MEAN_SPREADS','LOSS_SPREAD_FACTOR'} for t in node.targets):selected.append(node)
ns={'statistics':statistics,'math':math};exec(compile(ast.fix_missing_locations(ast.Module(body=selected,type_ignores=[])),str(judge),'exec'),ns)
bp=root/'screen04-candidate/recording.json';b=json.loads(bp.read_text());obs=json.loads((bp.parent/'graph-observation.json').read_text());launch=json.loads((bp.parent/'launch.json').read_text());sha=hashlib.sha256((root/'layer_training.py').read_bytes()).hexdigest()
result={'scope':'Independent exploratory numerical/structural screen; no official/repeated timing verdict. Unchanged pure original judging.py functions executed via AST to avoid unavailable host YAML dependency.','candidate_sha_matches_launch_and_sidecar':sha==launch['wrapper_sha256']==obs['wrapper_sha256'],'coverage36x100':obs['status']=='completed' and len(obs['layers'])==36 and all(s['calls']==100 for s in obs['layers']),'comparisons':{},'source_hashes':{str(judge):hashlib.sha256(judge.read_bytes()).hexdigest(),str(root/'layer_training.py'):sha},'remaining':['Rawgradient/clipping/optimizerupdate test','Isolated paired timing','No direct rawdenominator audit; exactdata and unchanged mathcode only']}
for label,ap in [('earlier_gpu0',root.parent/'model-selection/measure-4096/recording.json'),('same_wrapper_gpu3',root/'screen04-baseline/recording.json')]:
 a=json.loads(ap.read_text());checks={k:a[k]==b[k] for k in ('batch_digests','layout_digests','tokens_per_step_list','samples_per_step_list','order_verification','data_verification','halo_commit')}
 checks.update(steps100=a['num_steps']==b['num_steps']==100,finite=all(math.isfinite(v) for r in (a,b) for k in ('losses','grad_norms') for v in r[k]))
 loss={'step1':ns['check_step1_loss']([a['losses'][0]],[b['losses'][0]]),'series':ns['check_series']([a['losses']],b['losses'],ns['LOSS_BAND_FROM_STEP'],ns['LOSS_SERIES_FLOOR']),'mean':ns['check_window_mean']([a['losses']],b['losses'],ns['LOSS_BAND_FROM_STEP'],ns['LOSS_MEAN_FLOOR'])}
 checks['config_only_output_diff']=[s for s in (ap.parent/'config.yaml').read_text().splitlines() if not s.startswith('output_dir:')]==[s for s in (bp.parent/'config.yaml').read_text().splitlines() if not s.startswith('output_dir:')]
 comparison={'passed':all(checks.values()) and all(v['pass'] for v in loss.values()),'checks':checks,'loss_gates':loss,'losses_exact':a['losses']==b['losses'],'norms_exact':a['grad_norms']==b['grad_norms'],'max_loss_rel':max(abs(y-x)/abs(x) for x,y in zip(a['losses'],b['losses'])),'mean2plus_loss_rel':statistics.mean(b['losses'][1:])/statistics.mean(a['losses'][1:])-1,'max_norm_rel':max(abs(y-x)/abs(x) for x,y in zip(a['grad_norms'],b['grad_norms'])),'rate':{role:r['tokens_per_second_per_gpu'] for role,r in [('baseline',a),('candidate',b)]},'memory':{role:{k:r[k] for k in ('peak_mem_allocated_gib','peak_mem_reserved_gib')} for role,r in [('baseline',a),('candidate',b)]}}
 result['comparisons'][label]=comparison
 for p in (ap,bp):result['source_hashes'][str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
result['passed']=result['candidate_sha_matches_launch_and_sidecar'] and result['coverage36x100'] and all(c['passed'] for c in result['comparisons'].values())
(root/'screen04-independent-audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result['comparisons']['same_wrapper_gpu3'],indent=2));print('passed',result['passed'])
