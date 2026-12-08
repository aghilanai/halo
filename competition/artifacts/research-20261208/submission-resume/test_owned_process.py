"""CPU-only process lifecycle checks; no Modal client or GPU imports."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

import psutil


SCRIPT = Path(__file__).with_name("owned_process.py")
SPAWN = """
import os, subprocess, sys, time
from pathlib import Path
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)
Path(sys.argv[1]).write_text(str(child.pid))
time.sleep(float(sys.argv[2]))
raise SystemExit(int(sys.argv[3]))
"""
DOUBLE_FORK = """
import os,time,sys
from pathlib import Path
if os.fork():
    raise SystemExit(0)
os.setsid()
if os.fork():
    raise SystemExit(0)
Path(sys.argv[1]).write_text(str(os.getpid()))
time.sleep(60)
"""


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.processes = []
        self.pidfiles = []

    def tearDown(self):
        for process in self.processes:
            if process.poll() is None:
                process.kill()
                process.wait()
        for path in self.pidfiles:
            if path.exists():
                try:
                    psutil.Process(int(path.read_text())).kill()
                except psutil.NoSuchProcess:
                    pass
        self.temp.cleanup()

    def command(self, code, *args, timeout=3):
        return [
            sys.executable,
            str(SCRIPT),
            "--timeout",
            str(timeout),
            "--cleanup-timeout",
            "3",
            "--cwd",
            str(self.root),
            "--log",
            str(self.root / "run.log"),
            "--status",
            str(self.root / "status.json"),
            "--",
            sys.executable,
            "-c",
            code,
            *map(str, args),
        ]

    def finish(self, command, expected, env=None):
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=12, env=env
        )
        self.assertEqual(result.returncode, expected, result.stderr)
        status = json.loads((self.root / "status.json").read_text())
        self.assertEqual(status["exit_code"], expected)
        self.assertTrue(status["cleanup"]["complete"])
        self.assertEqual(status["cleanup"]["remaining_pids"], [])
        return status

    def pidfile(self):
        path = self.root / "descendant.pid"
        self.pidfiles.append(path)
        return path

    def assert_gone(self, path):
        self.assertTrue(path.exists())
        self.assertFalse(psutil.pid_exists(int(path.read_text())))

    def test_exit_codes_and_inherited_environment(self):
        status = self.finish(
            self.command(
                "import os; print(os.environ['OWNED_FIXTURE']); raise SystemExit(17)"
            ),
            17,
            {**os.environ, "OWNED_FIXTURE": "retained"},
        )
        self.assertEqual(status["reason"], "exited")
        self.assertEqual((self.root / "run.log").read_text().strip(), "retained")

    def test_fast_parent_exit_reaps_new_session_child(self):
        pidfile = self.pidfile()
        self.finish(self.command(SPAWN, pidfile, 0.01, 0), 0)
        self.assert_gone(pidfile)

    def test_timeout_reaps_new_session_child(self):
        pidfile = self.pidfile()
        status = self.finish(self.command(SPAWN, pidfile, 60, 0, timeout=0.3), 124)
        self.assertEqual(status["reason"], "timeout")
        self.assert_gone(pidfile)

    def test_double_fork_reaped(self):
        pidfile = self.pidfile()
        # Keep the launch parent alive briefly so the final child writes its evidence.
        code = "import subprocess,sys,time; subprocess.Popen([sys.executable,'-c',sys.argv[1],sys.argv[2]]); time.sleep(.15)"
        self.finish(self.command(code, DOUBLE_FORK, pidfile), 0)
        self.assert_gone(pidfile)

    def test_unrelated_sibling_untouched(self):
        unrelated = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"]
        )
        self.processes.append(unrelated)
        self.finish(self.command("pass"), 0)
        self.assertIsNone(unrelated.poll())

    def test_sigterm_cleans_up(self):
        pidfile = self.pidfile()
        supervisor = subprocess.Popen(self.command(SPAWN, pidfile, 60, 0, timeout=8))
        self.processes.append(supervisor)
        end = time.monotonic() + 5
        while not pidfile.exists() and time.monotonic() < end:
            time.sleep(0.02)
        self.assertTrue(pidfile.exists())
        supervisor.send_signal(signal.SIGTERM)
        self.assertEqual(supervisor.wait(timeout=6), 143)
        self.assert_gone(pidfile)
        self.assertTrue(
            json.loads((self.root / "status.json").read_text())["cleanup"]["complete"]
        )

    def test_existing_evidence_refused_without_launch(self):
        self.finish(self.command("pass"), 0)
        before = (self.root / "status.json").read_bytes()
        marker = self.root / "must-not-exist"
        result = subprocess.run(
            self.command("from pathlib import Path; Path('must-not-exist').touch()"),
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 125)
        self.assertFalse(marker.exists())
        self.assertEqual((self.root / "status.json").read_bytes(), before)

    def test_existing_children_refused(self):
        code = """
import importlib.util,sys,subprocess
spec=importlib.util.spec_from_file_location('owned',sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'])
try:
    try: m.run(None)
    except RuntimeError as exc: assert 'existing children' in str(exc)
    else: raise AssertionError('Must reject unrelated existing child')
    assert child.poll() is None
finally:
    child.kill(); child.wait()
"""
        result = subprocess.run(
            [sys.executable, "-c", code, str(SCRIPT)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
