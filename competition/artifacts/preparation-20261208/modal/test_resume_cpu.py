"""CPU stdlib regression for cache reuse, immutable stock CLI, and refusal."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import resume_cpu_worker as worker


def exercise(kind):
    with tempfile.TemporaryDirectory() as t:
        root = Path(t); attempt = root/'preparation-attempts/a'; attempt.mkdir(parents=True)
        base = root/'official-base'; base.mkdir()
        rows = {'example': {'id':'example'}}
        plan = {'rows':[{'id':'example','points':[{'seq':s,'canonical_rows':12} for s in (1024,2048)]}]}
        original = root/'official-reference/official-preparation.json'; original.parent.mkdir()
        original.write_text(json.dumps({'plan':plan,'prepared':{},'complete':False}))
        original_bytes=original.read_bytes();ready={1024} if kind!='all_cached' else {1024,2048}
        launched=[]
        def completed(_,row,lengths):
            if kind=='corrupt':raise ValueError('bad canonical hash')
            if not set(lengths)<=ready:raise FileNotFoundError()
            return {str(s):{'canonical_sha256':'hash'+str(s),'build':{'rows':12,'seq':s}} for s in lengths}
        class Process:
            pid=999999
            def __init__(self,command,**kw):
                launched.append(command)
                assert command[2:5]==['scripts/benchmarks/reference/compare.py','data','example']
                assert command[-2:]==['--seq','2048'] and command.count('--seq')==1
                assert kw['cwd']==base and kw['start_new_session']
                ready.add(2048)
            def wait(self,timeout):return 1 if kind=='failure' else 0
        real_digest=worker.frozen.digest
        def digest(path):
            return '56d20029873304273a444d3e3cde77859979a12e0d76d523ab9a6beaa7558fa3' if str(path)==worker.frozen.__file__ else real_digest(path)
        with patch.object(worker.frozen,'context',return_value=(base,rows,plan)),patch.object(worker.frozen,'completed',side_effect=completed),patch.object(worker.frozen,'git',return_value=''),patch.object(worker.frozen,'digest',side_effect=digest),patch.object(worker.subprocess,'Popen',Process):
            try:worker.run(SimpleNamespace(attempt='a',timeout=100),root)
            except (ValueError,RuntimeError):
                assert kind in ('corrupt','failure')
                assert original.read_bytes()==original_bytes
            else:
                assert kind in ('missing','all_cached')
                assert json.loads(original.read_text())['complete']
                assert (attempt/'previous-preparation.json').read_bytes()==original_bytes
        assert len(launched)==(kind in ('missing','failure'))
for case in ('missing','all_cached','corrupt','failure'):exercise(case)
print('PASS4: skip valid cached lengths; exact unchanged stock CLI for missing; corrupt cache refusal; preserve previous record on failure')
