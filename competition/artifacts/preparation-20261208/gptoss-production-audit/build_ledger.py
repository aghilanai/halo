"""Read-only independent reconstruction of local GPT-OSS production evidence."""
import hashlib,json,math,statistics,subprocess
from pathlib import Path
REPO=Path('/root/repos/tax/halo-attention-padding');OUT=Path(__file__).parent
ROOT=Path('/root/halo-runs/four-gpu/strategy-20261204/checkpoint-production/three-arm-02')
BASE='37fee13fca39a47b7ee4d3b357ec468f66b514ff';TESTED='9631d7fc524046c4230e051975260ffb39f7310e';HEAD='300fad7a59e807636af0e56ac7da0686fcc49de1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def git(*args):return subprocess.check_output(['git','-C',str(REPO),*args])
plan=json.loads((ROOT/'plan.json').read_text());report=json.loads((ROOT.parent/'RESULT.json').read_text());audit=json.loads((ROOT/'independent-audit.json').read_text())
checks={'head_expected':git('rev-parse','HEAD').decode().strip()==HEAD,'tracked_tree_clean':not git('status','--porcelain','--untracked-files=no').strip(),'recorded_audit_passed':audit['all12_complete'] and audit['passed_completed_cases'],'kit_unmodified':not git('diff','--name-only',BASE,HEAD,'--','scripts/benchmarks/reference/').strip()};raw={};points={};reference_rows={};reference_record=None
for label in plan['case_order']:
 role=label.split('-')[-1];folder=ROOT/label;r=json.loads((folder/'recording.json').read_text());expected=BASE if role=='original' else TESTED
 checks[label+'/commit']=r['halo_commit']==expected
 checks[label+'/steps']=r['num_steps']==25 and r['measured_from_step']==6 and len(r['step_times_s'])==25
 checks[label+'/config']=sha(folder/'config.yaml')==r['config_sha256']==plan['cases'][label]['config_sha256']
 checks[label+'/finite']=all(math.isfinite(x) for x in r['losses']+r['grad_norms'])
 elapsed=sum(r['step_times_s'][5:]);tokens=sum(r['tokens_per_step_list'][5:]);rate=tokens/elapsed
 checks[label+'/time-recomputed']=math.isclose(elapsed,r['steady_wall_s'],rel_tol=1e-12)
 checks[label+'/tokens-recomputed']=tokens==r['steady_tokens']
 checks[label+'/rate-recomputed']=math.isclose(rate,r['cluster_tokens_per_second'],rel_tol=1e-12)
 if reference_record is None:reference_record=r
 checks[label+'/same-recorded-inputs']=all(r[k]==reference_record[k] for k in ('batch_digests','layout_digests','tokens_per_step_list','samples_per_step_list'))
 raw[label+'/recording.json']=sha(folder/'recording.json')
 for rank in range(4):
  f=folder/f'row-evidence-rank-{rank}.json';row=json.loads(f.read_text());reference_rows.setdefault(rank,row)
  checks[f'{label}/rank{rank}/exact-rows-labels-normalizers']=row==reference_rows[rank]
  raw[str(f.relative_to(ROOT))]=sha(f)
  f=folder/f'checkpoint-rank{rank:02}.json';o=json.loads(f.read_text());raw[str(f.relative_to(ROOT))]=sha(f)
  checks[f'{label}/rank{rank}/sidecar']=o['status']=='completed' and all(o['checks'].values()) and o['config_sha256']==sha(folder/'config.yaml')
  ob=o['observation'];expected_count=0 if role=='original' else (600 if role=='off' else 1200)
  checks[f'{label}/rank{rank}/actual-native-coverage']=all(ob['calls'].get(k,0)==expected_count for k in ('bias_helper','unpadding_helper','scatter_helper'))
  checks[f'{label}/rank{rank}/aux-lifecycle']=all(ob['aux_calls'].get(k,0)==(0 if role=='off' else 600) for k in ('keep','take'))
  for path,digest in o['source_sha256'].items():
   if path.startswith('/workspace/'):
    observed=hashlib.sha256(git('show',expected+':'+path.removeprefix('/workspace/'))).hexdigest()
    checks[f'{label}/rank{rank}/source/{path}']=observed==digest
 points[label]={'role':role,'rate':rate,'mean_step_ms':elapsed/20*1000,'peak_allocated_gib':r['peak_mem_allocated_gib'],'losses':r['losses'],'grad_norms':r['grad_norms']}
comparisons={}
for name,num,den in [('code_only','full','original'),('checkpoint_increment','off','full'),('total','off','original')]:
 ratios=[points[f'round-{i}-{num}']['rate']/points[f'round-{i}-{den}']['rate'] for i in (1,2,3)]
 comparisons[name]={'ratios':ratios,'median_gain_percent':(statistics.median(ratios)-1)*100,'gain_percent_range':[(min(ratios)-1)*100,(max(ratios)-1)*100]}
checks['headline-code-matches']=math.isclose(comparisons['code_only']['median_gain_percent'],report['headline']['current_code_only_median_gain_percent'],abs_tol=1e-10)
checks['headline-checkpoint-matches']=math.isclose(comparisons['checkpoint_increment']['median_gain_percent'],report['headline']['checkpoint_increment_median_gain_percent'],abs_tol=1e-10)
checks['headline-total-matches']=math.isclose(comparisons['total']['median_gain_percent'],report['headline']['median_paired_total_throughput_gain_percent'],abs_tol=1e-10)
changed=git('diff','--name-only',BASE,HEAD,'--','halo','tests').decode().splitlines();delta=git('diff','--name-only',TESTED,HEAD,'--','halo','tests').decode().splitlines()
checks['post-tested-production-delta-only-env-switch']=delta==['halo/trainers/sft.py','tests/cpu/models/test_expert_padding.py']
sources={p:{'head_sha256':sha(REPO/p),'tested_sha256':hashlib.sha256(git('show',TESTED+':'+p)).hexdigest()} for p in changed}
proofs={}
for name,meta in report['corrected_small_model_proofs'].items():
 p=Path(meta['path']);obj=json.loads(p.read_text());proofs[name]={**meta,'present_sha256':sha(p)};checks['proof-hash/'+name]=sha(p)==meta['sha256']
ledger={'audit_passed':all(checks.values()),'checks':checks,'source_mapping':{'base':BASE,'measured_candidate':TESTED,'compatibility_switch_commit':'d1099a05','current_head':HEAD,'post_measured_halo_test_files_changed':delta,'files':sources,'description':'After9631, sole production delta is environment override HALO_GPTOSS_EXPERT_UNPADDING at trainerconstruction, plus42lines of correspondingCPU tests. Other subsequent commits save docs/research artifacts. Historical timing remains9631, not a fresh300fad measurement.'},'measurements':comparisons,'raw_points':points,'workload':report['workload'],'classification':report['classification'],'small_model_proofs':proofs,'full_model_numerical_limits':report['full_model_numerical_limits'],'raw_sha256':raw,'inputs':{str(ROOT/'plan.json'):sha(ROOT/'plan.json'),str(ROOT/'independent-audit.json'):sha(ROOT/'independent-audit.json'),str(ROOT.parent/'RESULT.json'):sha(ROOT.parent/'RESULT.json')},'dispatch':{'ragged_supported_EP1':'All3 helpers observed1200calls/rank/fullGC or600/noGC across25steps.','fixed_length_all_valid_EP1':'Expert mask compaction falls back with no padding; HF repadding is bypassed when input mask has no zeros. BiasGLU remains eligible.','EP2_or_ETP2':'All3 optimizations outside supported scope; no speedup claim.','same_base_head_command':'env HALO_GPTOSS_EXPERT_UNPADDING=1 HALO_FA4_PADDING_SCATTER=1 HALO_FUSED_GLU=1 torchrun --standalone --nproc_per_node=4 scripts/training/sft.py /external/shared-ragged.yaml','command_constraints':'Identical YAML omits new gptoss_expert_unpadding field; keep same fullGC and allobjective/data keys. Pinned public ragged dataset staged outsidecheckout. Command still requires cleancheckouts/targetplatform execution before submission-ready claim.'},'publication_readiness':{'local_code_only_number_supported':True,'total_requires_checkpoint_configuration_attribution':True,'official_score_available':False,'fresh_current_head_target_x86_B200_matrix_completed':False,'long_run_noGC_heldout_quality_proven':False,'unpromoted_research_excluded':['MXFP8','CUDAgraphs','denseclipping','EPbiasextension']},'attribution':'Existing Halo BF16 groupedexpert/GLU/autograd uses torch.nn.functional.grouped_mm native CUDA/CUTLASS; QuACK0.6.4 is an installed dependency and alternative standalone benchmark, not the measured BF16 expert backend. Transformers FA4 maskhelpers, FlashAttention4 and Triton reused. New paths preserve existing backward math; participant has confirmed reused-work acknowledgment. Exact versions/licenses belong in parentmanifest/writeup.'}
(OUT/'evidence-ledger.json').write_text(json.dumps(ledger,indent=2)+'\n')
print(json.dumps({'passed':ledger['audit_passed'],'checks':len(checks),'failed':[k for k,v in checks.items() if not v],'measurements':comparisons},indent=2))
