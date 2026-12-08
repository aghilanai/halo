import hashlib,json,re,subprocess
from pathlib import Path
from ruamel.yaml import YAML
root=Path('/workspace')
y=YAML(typ='safe')
m=y.load((root/'competition/submission.yaml').read_text())
t=y.load(Path('/audit/manifest-template.yaml').read_text())
checks={}
def compare(a,b,path='manifest'):
    if path=='manifest.extra':
        checks[path+'/strings']=all(isinstance(v,str) for v in a.values())
        return
    checks[path+'/type']=type(a) is type(b)
    if isinstance(b,dict):
        checks[path+'/keys']=set(a)==set(b)
        for k in set(a)&set(b): compare(a[k],b[k],path+'.'+k)
compare(m,t)
checks['not_final']=m['final_review'] is False
checks['no_unmeasured_official_result']=m['result']==t['result']
checks['base_unchanged']=m['base_commit']=='37fee13fca39a47b7ee4d3b357ec468f66b514ff'
checks['no_unverified_run']=m['run']['command']==m['run']['hardware']==''
checks['reused_work_recorded']=len(m['builds_on'])>=5
for path in m['artifacts']: checks['artifact/'+path]=(root/path).is_dir()
for name in ('WRITEUP.md','SUBMISSION.md'):
    p=root/'competition'/name
    for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
        if '://' not in link and not link.startswith('#'):
            checks['link/'+name+'/'+link]=(p.parent/link.split('#')[0]).exists()
a=y.load((root/'competition/reproduction/gptoss-ragged-fullgc.yaml').read_text())
b=y.load((root/'competition/artifacts/arm64-20261204/checkpoint-production/three-arm-02/round-1-full/config.yaml').read_text())
checks['shared_config_only_expected_changes']={k:v for k,v in a.items() if k not in ('dataset','output_dir')}=={k:v for k,v in b.items() if k not in ('dataset','output_dir','gptoss_expert_unpadding')}
checks['shared_config_no_new_key']='gptoss_expert_unpadding' not in a
checks['shared_config_fullgc']=a['gradient_checkpointing'] is True
checks['shared_config_logging_off']=a['report_to']=='none'
checks['staged_config_exact']=Path('/audit/reproduction-smoke/gptoss-ragged-fullgc.yaml').read_bytes()==(root/'competition/reproduction/gptoss-ragged-fullgc.yaml').read_bytes()
for label,index in [('historical','arm64-20261204/INDEX.json')]:
    d=json.loads((root/'competition/artifacts'/index).read_text())
    items=d.get('files',d.get('artifacts',[]))
    if isinstance(items,dict): raise ValueError('unexpected index shape')
    checks[label+'/index_nonempty']=len(items)>0
    for item in items:
        path=root/'competition/artifacts'/Path(index).parent/item['path']
        checks[label+'/'+item['path']]=path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
result={'passed':all(checks.values()),'checks':checks,'failed':[k for k,v in checks.items() if not v],'scope':'Schema/template types, links, unchanged measured evidence and staged common configuration; not GPU or official benchmark validation.'}
Path('/audit/package-validation.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'passed':result['passed'],'checks':len(checks),'failed':result['failed']}))
raise SystemExit(0 if result['passed'] else 1)
