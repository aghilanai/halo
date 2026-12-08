"""Serial local training comparisons with continuous external-GPU occupancy checks."""
import hashlib,json,subprocess,time,sys
from pathlib import Path
root=Path(__file__).parent;label_root=sys.argv[1];out=root/label_root;out.mkdir()
pin=hashlib.sha256((root/'layer_training.py').read_bytes()).hexdigest()
order=[('warmup-baseline','baseline'),('warmup-candidate','candidate'),('pair1-baseline','baseline'),('pair1-candidate','candidate'),('pair2-candidate','candidate'),('pair2-baseline','baseline'),('pair3-baseline','baseline'),('pair3-candidate','candidate')]
state={'status':'prepared','order':order,'wrapper_sha256':pin,'records':[],'scope':'LocalGB200 GPU3 originalbaseline37fee; CPU72-143 OMP4; warmupsdiscarded; otherGPUprocesses polled every2seconds andinvalidate queue; notofficialsubmission'}
def save():(out/'driver.json').write_text(json.dumps(state,indent=2)+'\n')
def active():
 raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
 result=[]
 for value in sorted(set(raw.split())):
  path=Path('/proc')/value/'cmdline'
  if path.exists():result.append((int(value),path.read_bytes().replace(b'\0',b' ').decode(errors='replace')))
 return result
save();assert not active(), 'GPU must be idle before queue'
for label,role in order:
 assert hashlib.sha256((root/'layer_training.py').read_bytes()).hexdigest()==pin
 rec={'label':label,'role':role,'start_epoch':time.time(),'occupancy_samples':[]};state['records'].append(rec);save()
 if active():state['status']='interrupted_external_gpu_activity';save();raise RuntimeError('ExternalGPUjob beforelaunch')
 proc=subprocess.Popen(['python3',str(root/'run_screen.py'),role,label_root+'/'+label])
 owned_script='/runs/research-20261208/cudagraph/'+label_root+'/'+label+'/layer_training.py'
 while proc.poll() is None:
  observed=active();foreign=[pid for pid,cmd in observed if owned_script not in cmd]
  rec['occupancy_samples'].append({'epoch':time.time(),'active_pids':[pid for pid,_ in observed],'foreign_pids':foreign})
  if foreign:
   subprocess.run(['docker','stop','--timeout','10','halo-layer-graph'],capture_output=True)
   proc.terminate();proc.wait(timeout=20)
   state['status']='interrupted_external_gpu_activity';rec['foreign_pids']=foreign;save();raise RuntimeError('ExternalGPUjob duringrun; timingsinvalid')
  time.sleep(2)
 rec.update(exit_code=proc.returncode,end_epoch=time.time());save()
 if proc.returncode:state['status']='failed_run';save();raise RuntimeError('Trainingfailed; preserveattempt')
 d=json.loads((out/label/'recording.json').read_text());rec.update(rate=d['cluster_tokens_per_second'],peak_allocated=d['peak_mem_allocated_gib'],startup=d['time_to_first_step_s']);save()
 print(label,rec['rate'],flush=True)
state['status']='completed';save()
