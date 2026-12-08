import hashlib,json,subprocess,time,sys
from pathlib import Path
root=Path(__file__).parent;label_root=sys.argv[1];out=root/label_root;out.mkdir()
pin=hashlib.sha256((root/'layer_training.py').read_bytes()).hexdigest()
order=[('warmup-baseline','baseline'),('warmup-candidate','candidate'),('pair1-baseline','baseline'),('pair1-candidate','candidate'),('pair2-candidate','candidate'),('pair2-baseline','baseline'),('pair3-baseline','baseline'),('pair3-candidate','candidate')]
state={'status':'prepared','order':order,'wrapper_sha256':pin,'records':[],'scope':'LocalGB200 GPU3 originalbaseline37fee; CPU72-143 OMP4; warmups discarded, nootherGPUjobs; notofficialsubmission'}
def save():(out/'driver.json').write_text(json.dumps(state,indent=2)+'\n')
save()
assert subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()==''
for label,role in order:
 assert hashlib.sha256((root/'layer_training.py').read_bytes()).hexdigest()==pin
 rec={'label':label,'role':role,'start_epoch':time.time()};state['records'].append(rec);save()
 r=subprocess.run(['python3',str(root/'run_screen.py'),role,label_root+'/'+label])
 rec.update(exit_code=r.returncode,end_epoch=time.time());save();assert r.returncode==0
 d=json.loads((out/label/'recording.json').read_text());rec.update(rate=d['cluster_tokens_per_second'],peak_allocated=d['peak_mem_allocated_gib'],startup=d['time_to_first_step_s']);save()
 print(label,rec['rate'],flush=True)
state['status']='completed';save()
