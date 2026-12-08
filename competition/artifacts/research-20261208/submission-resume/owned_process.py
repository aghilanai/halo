"""Run one command in an isolated Linux child subreaper, with bounded descendant cleanup.

Invoke this file as a separate process, not inside the Modal function's process. It inherits
the environment and opens no CUDA context. SIGTERM/SIGINT trigger the same cleanup as timeout.
The parent must allow --cleanup-timeout seconds before resorting to SIGKILL.
"""

import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import psutil


def set_subreaper():
    if sys.platform != "linux":
        raise RuntimeError("Owned-process supervision requires Linux")
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "Cannot enable child subreaper")
    enabled = ctypes.c_int()
    if libc.prctl(37, ctypes.byref(enabled), 0, 0, 0) != 0 or enabled.value != 1:
        raise RuntimeError("Child subreaper verification failed")


def cleanup(supervisor, child, seconds):
    """Kill descendants including adopted session leaders, and reap all direct children."""
    until = time.monotonic() + seconds
    killed = set()
    while True:
        # poll owns the Popen child's wait status; never reap it through waitpid below.
        if child is not None:
            child.poll()
        descendants = supervisor.children(recursive=True)
        for process in reversed(descendants):
            try:
                process.kill()
                killed.add(process.pid)
            except psutil.NoSuchProcess:
                pass
        if child is not None:
            child.poll()
        for process in supervisor.children():
            if child is not None and process.pid == child.pid:
                continue
            try:
                os.waitpid(process.pid, os.WNOHANG)
            except (ChildProcessError, ProcessLookupError):
                pass
        remaining = supervisor.children(recursive=True)
        if not remaining:
            return {
                "complete": True,
                "killed_pids": sorted(killed),
                "remaining_pids": [],
            }
        if time.monotonic() >= until:
            return {
                "complete": False,
                "killed_pids": sorted(killed),
                "remaining_pids": sorted(p.pid for p in remaining),
            }
        time.sleep(0.02)


def run(args):
    supervisor = psutil.Process()
    if supervisor.children():
        raise RuntimeError(
            "Run owned_process.py in a fresh process with no existing children"
        )
    if not args.command:
        raise ValueError("A command is required after --")
    if args.command[0] == "--":
        args.command = args.command[1:]
    if not args.command:
        raise ValueError("An empty command is not runnable")
    for value in (args.timeout, args.cleanup_timeout):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Timeouts must be finite and positive")
    log_path, status_path = Path(args.log), Path(args.status)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.parent.mkdir(parents=True, exist_ok=True)
    # Claim evidence before any subprocess. Existing evidence must not be overwritten.
    with status_path.open("x") as handle:
        json.dump({"state": "claimed", "supervisor_pid": os.getpid()}, handle)
    set_subreaper()
    received = []

    def cancel(signum, _frame):
        received.append(signum)

    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)
    began, began_wall = time.monotonic(), time.time()
    child, child_code, error, reason = None, None, None, "error"
    exit_code = 125
    cleaned = {"complete": False, "remaining_pids": []}
    try:
        with log_path.open("x") as log:
            if not received:
                child = subprocess.Popen(
                    args.command,
                    cwd=args.cwd,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            while child is not None:
                child_code = child.poll()
                if received:
                    reason, exit_code = "signal", 128 + received[0]
                    break
                if child_code is not None:
                    reason = "exited"
                    exit_code = child_code if child_code >= 0 else 128 - child_code
                    break
                if time.monotonic() - began >= args.timeout:
                    reason, exit_code = "timeout", 124
                    break
                time.sleep(0.1)
            if child is None and received:
                reason, exit_code = "signal", 128 + received[0]
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        cleaned = cleanup(supervisor, child, args.cleanup_timeout)
        if child is not None:
            child_code = child.poll()
        if not cleaned["complete"]:
            exit_code = 125
        report = {
            "state": "complete" if cleaned["complete"] else "cleanup_failed",
            "reason": reason,
            "exit_code": exit_code,
            "child_returncode": child_code,
            "command": args.command,
            "cwd": str(Path(args.cwd).resolve()),
            "started_epoch": began_wall,
            "elapsed_s": time.monotonic() - began,
            "timeout_s": args.timeout,
            "cleanup_timeout_s": args.cleanup_timeout,
            "signals": received,
            "error": error,
            "cleanup": cleaned,
            "supervisor_sha256": hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest(),
        }
        temporary = status_path.with_name(status_path.name + ".tmp")
        with temporary.open("x") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
        temporary.replace(status_path)
    return exit_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, required=True)
    parser.add_argument("--cleanup-timeout", type=float, default=10)
    parser.add_argument("--cwd", default=os.getcwd())
    parser.add_argument("--log", required=True)
    parser.add_argument("--status", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    try:
        return run(parser.parse_args())
    except Exception as exc:
        print(
            f"Owned-process supervision refused: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 125


if __name__ == "__main__":
    raise SystemExit(main())
