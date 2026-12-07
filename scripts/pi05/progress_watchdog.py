"""Bounded progress monitoring outside the frozen evaluator/physics protocol.

Progress means trace bytes increase, not merely a changed modification time.
Cancellation is deferred across Popen's child-registration window. Every exit
cleans the owned process group; diagnostics are captured before termination.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def _subreaper():
    if sys.platform.startswith('linux'):
        # Adopt orphaned grandchildren so cleanup does not leave zombies to PID1.
        if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), 'PR_SET_CHILD_SUBREAPER failed')


def _capture(command, timeout=5):
    try:
        result = subprocess.run(command, text=True, capture_output=True, timeout=timeout)
        return {'returncode': result.returncode, 'stdout': result.stdout[-60000:],
                'stderr': result.stderr[-3000:]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'error': str(exc)}


def _group_pids(group):
    result = _capture(['ps', '-eo', 'pid=,pgid=,stat='])
    pids = []
    for line in result.get('stdout', '').splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[1] == str(group) and not fields[2].startswith('Z'):
            pids.append(int(fields[0]))
    return pids


def _diagnostics(group):
    result = {'time_unix': time.time(), 'process_group': group, 'processes': {}}
    for pid in _group_pids(group):
        item = _capture(['ps', '-p', str(pid), '-o', 'pid=,ppid=,pgid=,stat=,etime=,comm='])
        for name in ('wchan', 'stack', 'status'):
            try:
                item[name] = (Path('/proc') / str(pid) / name).read_text()[-12000:]
            except OSError as exc:
                item[name] = str(exc)
        result['processes'][str(pid)] = item
    result['gpu'] = _capture(['nvidia-smi', '--query-gpu=uuid,memory.used,memory.total,utilization.gpu',
                              '--format=csv,noheader'])
    return result


def _cleanup(proc, grace):
    def send(sig):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass
        except PermissionError:
            # macOS may report EPERM for an already-vanished process group.
            # Never suppress an error while a member of the group still exists.
            if _group_pids(proc.pid):
                raise
    send(signal.SIGTERM)
    deadline = time.monotonic() + grace
    # The leader may exit while a grandchild ignores TERM; group existence matters.
    while time.monotonic() < deadline:
        proc.poll()
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            break
        except PermissionError:
            if _group_pids(proc.pid):
                raise
            break
        time.sleep(min(.05, max(0, deadline - time.monotonic())))
    send(signal.SIGKILL)
    proc.wait()
    if sys.platform.startswith('linux'):
        deadline = time.monotonic() + max(1, grace)
        while time.monotonic() < deadline:
            try:
                pid, _ = os.waitpid(-proc.pid, os.WNOHANG)
                if pid == 0:
                    time.sleep(.02)
            except ChildProcessError:
                break


def run_monitored(command, trace, output, *, startup_timeout=1800, stall_timeout=600,
                  poll=2, grace=10, sample_resources=True):
    if min(startup_timeout, stall_timeout, poll, grace) <= 0:
        raise ValueError('Watchdog durations must be positive')
    trace, output = Path(trace), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    _subreaper()
    cancelled = False

    def cancel(_signal, _frame):
        nonlocal cancelled
        cancelled = True

    handlers = {sig: signal.signal(sig, cancel) for sig in (signal.SIGTERM, signal.SIGINT)}
    proc = None
    start = last_progress = time.monotonic()
    last_size, next_sample = 0, start
    result = {'command': command, 'trace': str(trace), 'started_at_unix': time.time(),
              'startup_timeout_s': startup_timeout, 'stall_timeout_s': stall_timeout}
    try:
        proc = subprocess.Popen(command, start_new_session=True)
        result['pid'] = proc.pid
        with (output / 'resource-samples.jsonl').open('a', buffering=1) as samples:
            while True:
                now = time.monotonic()
                if cancelled:
                    result['status'] = 'cancelled'
                    break
                code = proc.poll()
                if code is not None:
                    result.update(status='completed' if code == 0 else 'failed', returncode=code)
                    break
                size = trace.stat().st_size if trace.exists() else 0
                if size < last_size:
                    raise RuntimeError('Trace was truncated during a live attempt')
                if size > last_size:
                    last_size, last_progress = size, now
                threshold = stall_timeout if last_size else startup_timeout
                if now - last_progress >= threshold:
                    result.update(status='stalled' if last_size else 'startup_timeout',
                                  idle_seconds=now - last_progress, trace_bytes=last_size)
                    break
                if sample_resources and now >= next_sample:
                    samples.write(json.dumps(_diagnostics(proc.pid)) + '\n')
                    next_sample = time.monotonic() + 10
                time.sleep(poll)
        if result['status'] != 'completed':
            diagnostic = _diagnostics(proc.pid)
            diagnostic['reason'] = result['status']
            (output / 'failure-diagnostics.json').write_text(json.dumps(diagnostic, indent=2) + '\n')
    except BaseException as exc:
        result.update(status='monitor_error', error=repr(exc))
        raise
    finally:
        if proc is not None:
            _cleanup(proc, grace)
            result.setdefault('returncode', proc.returncode)
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        result['finished_at_unix'] = time.time()
        result['wall_seconds'] = time.monotonic() - start
        (output / 'watchdog-result.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--startup-timeout', type=float, default=1800)
    parser.add_argument('--stall-timeout', type=float, default=600)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        parser.error('Missing child command')
    result = run_monitored(command, args.trace, args.output,
                           startup_timeout=args.startup_timeout, stall_timeout=args.stall_timeout)
    print(json.dumps(result), flush=True)
    sys.exit(0 if result['status'] == 'completed' else 124 if result['status'] in
             ('stalled', 'startup_timeout') else 130 if result['status'] == 'cancelled' else 1)


if __name__ == '__main__':
    main()
