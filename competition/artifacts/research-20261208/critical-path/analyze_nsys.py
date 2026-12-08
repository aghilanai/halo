import collections,json,sqlite3,hashlib
from pathlib import Path
root=Path(__file__).parent
c=sqlite3.connect(root/'qwen4b.sqlite');c.row_factory=sqlite3.Row
strings=dict(c.execute('select id,value from StringIds'))
ranges=[dict(r) for r in c.execute('select start,end,text,globalTid from NVTX_EVENTS where end is not null')]
runtime={r['correlationId']:dict(r) for r in c.execute('select * from CUPTI_ACTIVITY_KIND_RUNTIME')}
kernels=[dict(r) for r in c.execute('select * from CUPTI_ACTIVITY_KIND_KERNEL order by start')]
activity=[]
for table in ['CUPTI_ACTIVITY_KIND_KERNEL','CUPTI_ACTIVITY_KIND_MEMCPY','CUPTI_ACTIVITY_KIND_MEMSET']:
 activity.extend(dict(r) for r in c.execute(f'select start,end,correlationId from {table}'))
def union(intervals):
 end=0;total=0
 for a,b in sorted(intervals):
  total+=max(0,b-max(a,end));end=max(end,b)
 return total/1e6
steps=[]
for sr in [r for r in ranges if r['text'] in ('step6','step7','step8')]:
 a,b=sr['start'],sr['end'];work=[k for k in activity if k['start']>=a and k['end']<=b]
 summary={'name':sr['text'],'cpu_range_ms':(b-a)/1e6,'gpu_busy_union_ms':union([(k['start'],k['end']) for k in work]),'stages':{}}
 previous=a;late=0;queued=0
 for k in sorted(work,key=lambda x:x['start']):
  gap=max(0,k['start']-previous)
  launch=runtime.get(k['correlationId'],{})
  hostlate=min(gap,max(0,launch.get('start',previous)-previous))
  late+=hostlate;queued+=gap-hostlate;previous=max(previous,k['end'])
 summary.update(gaps_before_next_api_launch_ms=late/1e6,other_gaps_ms=queued/1e6)
 for name in ['training_step_forward_backward','clip_grad_norm','adam_bf16_step']:
  phase=[r for r in ranges if r['text']==name and r['start']>=a and r['end']<=b]
  kk=[k for k in kernels if any(r['start']<=runtime.get(k['correlationId'],{}).get('start',-1)<r['end'] for r in phase)]
  summary['stages'][name]={'cpu_ms':sum(r['end']-r['start'] for r in phase)/1e6,'kernel_ms':sum(k['end']-k['start'] for k in kk)/1e6,'kernel_count':len(kk)}
 steps.append(summary)
api=collections.defaultdict(lambda:[0,0])
for r in runtime.values():
 name=strings[r['nameId']];api[name][0]+=(r['end']-r['start'])/1e6;api[name][1]+=1
out={'steps':steps,'top_api_by_total_ms':sorted([{'name':n,'total_ms':v[0],'calls':v[1]} for n,v in api.items()],key=lambda r:-r['total_ms'])[:15], 'limitations':'Nsight changes timing; GPU3 pinned CPUs72-143, other local component jobs concurrent. Gaps before API launch identify exposed host scheduling in this trace, not removable unprofiled time. NVTX CPU spans differ from asynchronous GPU stage durations. No speedup claim. Raw report remains external.', 'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(root/'analysis.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
