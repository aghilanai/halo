"""Exploratory profiling only: unchanged official data/config math, shortened horizon and bounded tracing."""
import argparse, hashlib, json, os, runpy, sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import yaml
import halo.callbacks.factory as factory
from halo.callbacks.torch_profiler import TorchProfilerCallback
p=argparse.ArgumentParser();p.add_argument('--source-config',required=True);p.add_argument('--output',required=True);args=p.parse_args()
assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
source=Path(args.source_config);cfg=yaml.safe_load(source.read_text())
cfg.update(max_steps=12,enable_torch_profiler=True,profiler_output_dir=str(out/'trace'),profiler_wait=5,profiler_warmup=1,profiler_active=3,profiler_ranks='0',output_dir=str(out/'training'))
config=out/'config.yaml';config.write_text(yaml.safe_dump(cfg,sort_keys=False))
(out/'provenance.json').write_text(json.dumps({'source_config':str(source),'source_config_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'wrapper_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'profile_timing_eligible':False,'changes':['max_steps=12','output locations','profiler enabled active7-9, shapes/CPU on, stacks/memory off'],'warning':'ARM GB200 exploratory; another GPU may be active'},indent=2))
def callback(*a,**kw):
 return TorchProfilerCallback(*a,**kw,profile_memory=False,with_stack=False,export_memory_timeline=False)
factory.TorchProfilerCallback=callback
os.environ['REF_OUT']=str(out/'recording.json')
# Reuse REF_CANON from original launch environment, provided by parent driver.
sys.argv=['scripts/benchmarks/reference/recording.py','scripts/training/sft.py',str(config)]
runpy.run_path(sys.argv[0],run_name='__main__')
