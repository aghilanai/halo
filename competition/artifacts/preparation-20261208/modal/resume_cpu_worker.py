"""Resume unchanged canonical builders, retaining validated completed lengths."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import official_prepare as frozen


def run(args, root):
    attempt = root/'preparation-attempts'/args.attempt
    assert attempt.is_dir()
    assert frozen.digest(Path(frozen.__file__)) == '56d20029873304273a444d3e3cde77859979a12e0d76d523ab9a6beaa7558fa3'
    opts = argparse.Namespace(checkout=str(root/'official-base'), root=str(root/'official-reference'), all_rows=False, rows=None, all_lengths=True, seq=None)
    checkout, rows, plan = frozen.context(opts)
    original = Path(opts.root)/'official-preparation.json'
    if original.exists():
        previous = json.loads(original.read_text())
        assert previous['plan'] == plan
        (attempt/'previous-preparation.json').write_bytes(original.read_bytes())
    report = {'plan': plan, 'prepared': {}, 'complete': False, 'started': time.time()}
    audit = {'attempt': args.attempt, 'worker_sha256': frozen.digest(__file__), 'cached': {}, 'commands': [], 'timing_eligible': False}
    deadline = time.monotonic()+args.timeout
    for record in plan['rows']:
        name = record['id']; lengths = [x['seq'] for x in record['points']]
        cached = {}; missing = []
        for seq in lengths:
            try:
                found = frozen.completed(Path(opts.root), rows[name], [seq])
            except FileNotFoundError:
                missing.append(seq)
            else:
                cached.update(found)
        audit['cached'][name] = cached
        frozen.write(attempt/'resume-audit.json', audit)
        if missing:
            remaining = deadline-time.monotonic()
            if remaining < 1: raise TimeoutError('Preparation deadline reached')
            command = [sys.executable, '-B', 'scripts/benchmarks/reference/compare.py', 'data', name, '--root', opts.root, *[s for seq in missing for s in ('--seq', str(seq))]]
            logpath = attempt/(name+'.log')
            entry = {'row': name, 'missing_lengths': missing, 'command': command, 'log': str(logpath), 'started': time.time()}
            audit['commands'].append(entry); frozen.write(attempt/'resume-audit.json', audit)
            with logpath.open('x') as log:
                process = subprocess.Popen(command, cwd=checkout, env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    code = process.wait(timeout=remaining)
                except BaseException:
                    frozen.stop(process)
                    entry.update(status='interrupted', finished=time.time())
                    frozen.write(attempt/'resume-audit.json', audit)
                    raise
            entry.update(returncode=code, finished=time.time(), log_sha256=frozen.digest(logpath))
            frozen.write(attempt/'resume-audit.json', audit)
            if code: raise RuntimeError(f'Unchanged builder failed: {name}, code{code}')
        result = frozen.completed(Path(opts.root), rows[name], lengths)
        for point in record['points']:
            build = result[str(point['seq'])]['build']
            assert build['rows'] == point['canonical_rows'] and build['seq'] == point['seq']
        for seq, old in cached.items():
            assert result[seq]['canonical_sha256'] == old['canonical_sha256'] and result[seq]['build'] == old['build']
        report['prepared'][name] = result
        frozen.write(attempt/'progress.json', report)
        print(json.dumps({'prepared': name, 'reused': list(cached), 'generated': missing}), flush=True)
    assert not frozen.git(checkout, 'status', '--porcelain', '--untracked-files=normal')
    report.update(complete=True, finished=time.time())
    frozen.write(attempt/'completed-preparation.json', report)
    frozen.write(original, report)
    audit['complete'] = True
    frozen.write(attempt/'resume-audit.json', audit)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--attempt', required=True)
    p.add_argument('--timeout', type=float, default=6500)
    run(p.parse_args(), Path('/submission'))


if __name__ == '__main__':
    main()
