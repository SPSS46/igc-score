"""Anti-hang, checkpoint-resume and graceful-stop guard for long experiments.

Pure standard library. Responsibilities:
  1. Atomic append of one complete JSON result per line (no half-written rows).
  2. Idempotent task keys: finished tasks are never recomputed on resume.
  3. Corrupt-line quarantine so a killed process cannot poison the result table.
  4. Per-task subprocess isolation: a hung CUDA kernel / deadlock can only be
     cleared by killing the process, not by a thread inside it.
  5. Heartbeat watchdog: if the child stops updating heartbeat.json for
     `heartbeat_timeout` seconds (or exceeds `step_timeout`), kill its process
     tree, log the event, and retry a bounded number of times.
  6. STOP flag: user requests graceful stop; guard exits at the next task
     boundary with all completed results intact, and `resume` picks up exactly
     where it left off.

Usage (library): see run_pipeline.py
Usage (control): python run_pipeline.py --status | --stop | --resume
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import traceback
from typing import Any, Callable

_STOP = 'STOP'
_HEARTBEAT = 'heartbeat.json'
_RESULTS = 'results.jsonl'
_CORRUPT = 'results.corrupt.jsonl'
_FAILED = 'failed.jsonl'
_EVENTS = 'watchdog_events.jsonl'
_REPORT = 'run_report.json'
_TMP_TASK = '.current_task.json'

REQUIRED_RESULT_KEYS = ('task_key', 'method', 'scene', 'dataset', 'seed')


def now() -> float:
    return time.time()


def task_key(task: dict) -> str:
    """Stable deterministic key for a single experiment unit."""
    parts = [str(task.get(k, '')) for k in ('dataset', 'scene', 'method', 'seed')]
    return '|'.join(parts)


def _fsync_dir(path: str) -> None:
    try:
        fd = os.open(os.path.dirname(path) or '.', os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def atomic_write(path: str, content: str) -> None:
    """Write a full file via temp file + replace, so readers never see partial data."""
    tmp = path + '.tmp.%d' % os.getpid()
    with open(tmp, 'w', encoding='utf-8', newline='\n') as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(path)


def append_jsonl(path: str, row: dict) -> None:
    """Append exactly one complete JSON line with fsync (crash-safe)."""
    line = (json.dumps(row, ensure_ascii=False, sort_keys=False) + '\n').encode('utf-8')
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        view = memoryview(line)
        written = 0
        while written < len(line):
            written += os.write(fd, view[written:])
        os.fsync(fd)
    finally:
        os.close(fd)
    _fsync_dir(path)


class ResultStore:
    """Crash-safe result log with idempotent task keys and corrupt-line quarantine."""

    def __init__(self, exp_dir: str):
        self.exp_dir = exp_dir
        os.makedirs(exp_dir, exist_ok=True)
        self.results_path = os.path.join(exp_dir, _RESULTS)
        self.corrupt_path = os.path.join(exp_dir, _CORRUPT)
        self.failed_path = os.path.join(exp_dir, _FAILED)
        self.events_path = os.path.join(exp_dir, _EVENTS)
        self.report_path = os.path.join(exp_dir, _REPORT)
        self.stop_path = os.path.join(exp_dir, _STOP)
        self.hb_path = os.path.join(exp_dir, _HEARTBEAT)

    def load(self) -> tuple[dict[str, dict], int]:
        """Return (done rows by task_key, number of quarantined corrupt lines)."""
        done: dict[str, dict] = {}
        corrupt = 0
        if not os.path.exists(self.results_path):
            return done, 0
        with open(self.results_path, 'r', encoding='utf-8', errors='replace') as f:
            for lineno, line in enumerate(f, 1):
                s = line.strip()
                if not s:
                    continue
                try:
                    row = json.loads(s)
                    if not isinstance(row, dict):
                        raise ValueError('not an object')
                    missing = [k for k in REQUIRED_RESULT_KEYS if k not in row]
                    if missing:
                        raise ValueError('missing keys: %s' % ','.join(missing))
                except Exception as e:
                    corrupt += 1
                    append_jsonl(self.corrupt_path, {
                        'line': lineno, 'error': str(e), 'raw': s[:2000], 'at': now(),
                    })
                    continue
                done[str(row['task_key'])] = row
        if corrupt:
            self.repair()
        return done, corrupt

    def repair(self) -> int:
        """Drop corrupt lines from results.jsonl, keeping all valid rows."""
        if not os.path.exists(self.results_path):
            return 0
        kept, dropped = [], 0
        with open(self.results_path, 'r', encoding='utf-8', errors='replace') as f:
            for line in f:
                s = line.strip()
                try:
                    row = json.loads(s)
                    assert isinstance(row, dict)
                    assert all(k in row for k in REQUIRED_RESULT_KEYS)
                    kept.append(s)
                except Exception:
                    dropped += 1
        if dropped:
            atomic_write(self.results_path, '\n'.join(kept) + ('\n' if kept else ''))
        return dropped

    def append_result(self, row: dict) -> bool:
        key = str(row.get('task_key') or task_key(row))
        row = dict(row, task_key=key)
        if key in self.load()[0]:
            return False
        append_jsonl(self.results_path, row)
        return True

    def append_failed(self, row: dict) -> None:
        append_jsonl(self.failed_path, row)

    def append_event(self, row: dict) -> None:
        append_jsonl(self.events_path, row)

    def write_report(self, row: dict) -> None:
        atomic_write(self.report_path, json.dumps(row, ensure_ascii=False, indent=2))

    def stop_requested(self) -> bool:
        return os.path.exists(self.stop_path)

    def request_stop(self) -> None:
        atomic_write(self.stop_path, json.dumps({'requested_at': now(), 'pid': os.getpid()}))

    def clear_stop(self) -> None:
        if os.path.exists(self.stop_path):
            os.remove(self.stop_path)

    def clear_heartbeat(self) -> None:
        try:
            if os.path.exists(self.hb_path):
                os.remove(self.hb_path)
        except OSError:
            pass

    def heartbeat_age(self) -> float | None:
        """Seconds since the last heartbeat update, or None if no heartbeat exists."""
        if not os.path.exists(self.hb_path):
            return None
        try:
            hb = json.load(open(self.hb_path, 'r', encoding='utf-8'))
            age = now() - float(hb.get('updated_at', 0))
            return max(age, now() - os.path.getmtime(self.hb_path))
        except Exception:
            return now() - os.path.getmtime(self.hb_path)


class Heartbeat:
    """Background thread that atomically refreshes heartbeat.json."""

    def __init__(self, store: ResultStore, task: dict, interval: float = 2.0):
        self.store = store
        self.task = task
        self.interval = interval
        self._stop = threading.Event()
        self.thread: threading.Thread | None = None
        self.started_at = now()
        self.step = 'init'

    def set_step(self, step: str) -> None:
        self.step = step
        try:
            self._write()
        except Exception:
            pass

    def _write(self) -> None:
        atomic_write(self.store.hb_path, json.dumps({
            'pid': os.getpid(),
            'task_key': task_key(self.task),
            'task': self.task,
            'step': self.step,
            'started_at': self.started_at,
            'updated_at': now(),
            'elapsed_sec': round(now() - self.started_at, 2),
        }, ensure_ascii=False))

    def start(self) -> None:
        self._write()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self._write()
            except Exception:
                pass

    def stop(self) -> None:
        """Stop refreshing. The file is intentionally left in place so the parent
        watchdog can still measure heartbeat staleness if this process hangs."""
        self._stop.set()
        if self.thread:
            self.thread.join(timeout=2.0)

    def clear(self) -> None:
        try:
            if os.path.exists(self.store.hb_path):
                os.remove(self.store.hb_path)
        except OSError:
            pass


def kill_process_tree(pid: int, proc: subprocess.Popen | None = None, timeout: float = 5.0) -> str:
    """Force-kill a hung child. If Popen handle is available, use it directly
    (TerminateProcess on Windows, no shell tool needed); otherwise fall back to
    taskkill /T /F on Windows or killpg on POSIX.
    """
    if proc is not None:
        try:
            proc.kill()
            return 'proc.kill:%d' % pid
        except Exception:
            pass
    if sys.platform == 'win32':
        cmd = ['taskkill', '/PID', str(pid), '/T', '/F']
        try:
            p = subprocess.run(cmd, capture_output=True, timeout=timeout)
            out = (p.stdout or p.stderr or b'').decode('utf-8', errors='replace').strip()
            return 'taskkill:%s %s' % (p.returncode, out[:160])
        except Exception as e:
            return 'taskkill-error:%s' % str(e)[:160]
    try:
        os.killpg(os.getpgid(pid), 9)
        return 'killpg:9'
    except Exception:
        try:
            os.kill(pid, 9)
            return 'kill:9'
        except Exception as e:
            return 'kill-error:%s' % str(e)[:160]


def run_worker(
    store: ResultStore,
    task: dict,
    call: Callable[[dict, Heartbeat], dict],
    hb_interval: float = 2.0,
) -> dict:
    """Execute one task in the current process with heartbeat + atomic checkpoint.

    Called by guard_worker.py inside the isolated child process.
    """
    hb = Heartbeat(store, task, interval=hb_interval)
    hb.start()
    row = None
    try:
        hb.set_step('running')
        out = call(task, hb)
        row = dict(out, **task, task_key=task_key(task),
                   finished_at=now(), status='ok', pid=os.getpid())
        # validate required fields before writing
        for k in REQUIRED_RESULT_KEYS:
            if k not in row:
                raise ValueError('worker result missing key: %s' % k)
        store.append_result(row)
        return row
    except Exception as e:
        store.append_event({'type': 'worker_error', 'task_key': task_key(task),
                            'error': str(e)[:500], 'trace': traceback.format_exc()[-1200:],
                            'at': now()})
        raise
    finally:
        hb.stop()
        hb.clear()


def run_guarded(
    exp_dir: str,
    tasks: list[dict],
    worker_cmd: list[str],
    heartbeat_timeout: float = 30.0,
    step_timeout: float = 900.0,
    max_restarts: int = 2,
    poll_interval: float = 0.5,
    resume: bool = True,
    on_event: Callable[[dict], None] | None = None,
) -> dict:
    """Run all tasks in isolated children with watchdog, retry and checkpoint resume.

    worker_cmd: command prefix; '--task-file <path>' is appended automatically.
    """
    store = ResultStore(exp_dir)
    done, corrupt = store.load()
    if corrupt:
        msg = {'type': 'corrupt_quarantined', 'count': corrupt, 'at': now()}
        store.append_event(msg)
        if on_event:
            on_event(msg)

    pending = [t for t in tasks if (not resume or task_key(t) not in done)]
    started = now()
    n_ok = 0
    n_fail = 0
    n_restart = 0
    stopped = False
    task_file = os.path.join(exp_dir, _TMP_TASK)

    for task in pending:
        key = task_key(task)
        if store.stop_requested():
            stopped = True
            msg = {'type': 'graceful_stop', 'at_key': key, 'at': now()}
            store.append_event(msg)
            if on_event:
                on_event(msg)
            break

        atomic_write(task_file, json.dumps(task, ensure_ascii=False))
        attempts = 0
        while attempts <= max_restarts:
            if store.stop_requested():
                stopped = True
                break
            attempts += 1
            store.clear_heartbeat()  # stale heartbeat from a killed child must not kill the retry
            t0 = now()
            cmd = list(worker_cmd) + ['--task-file', task_file]
            popen_kw = {}
            if sys.platform == 'win32':
                popen_kw['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                popen_kw['start_new_session'] = True
            proc = subprocess.Popen(cmd, cwd=exp_dir, **popen_kw)
            cause = None
            while True:
                rc = proc.poll()
                age = store.heartbeat_age()
                if rc is not None:
                    break
                elapsed = now() - t0
                if store.stop_requested():
                    cause = 'stop_requested'
                    store.append_event({'type': 'stop_kill', 'task_key': key,
                                        'pid': proc.pid, 'attempt': attempts, 'at': now()})
                    kill_process_tree(proc.pid, proc)
                    break
                if age is not None and age > heartbeat_timeout:
                    cause = 'heartbeat_timeout(%.1fs>%0.1fs)' % (age, heartbeat_timeout)
                    store.append_event({'type': 'hang_kill', 'task_key': key,
                                        'pid': proc.pid, 'attempt': attempts,
                                        'cause': cause, 'at': now()})
                    kill_process_tree(proc.pid, proc)
                    break
                if elapsed > step_timeout:
                    cause = 'step_timeout(%.1fs>%0.1fs)' % (elapsed, step_timeout)
                    store.append_event({'type': 'hang_kill', 'task_key': key,
                                        'pid': proc.pid, 'attempt': attempts,
                                        'cause': cause, 'at': now()})
                    kill_process_tree(proc.pid, proc)
                    break
                time.sleep(poll_interval)
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                kill_process_tree(proc.pid, proc)

            # Check whether the child committed a result before dying/stopping.
            done_now, _ = store.load()
            if key in done_now:
                n_ok += 1
                if cause:
                    n_restart += 1
                msg = {'type': 'task_ok', 'task_key': key, 'attempt': attempts,
                       'cause': cause, 'sec': round(now() - t0, 2), 'at': now()}
                store.append_event(msg)
                if on_event:
                    on_event(msg)
                break

            if cause == 'stop_requested':
                stopped = True
                break

            if attempts <= max_restarts:
                n_restart += 1
                msg = {'type': 'task_retry', 'task_key': key, 'attempt': attempts,
                       'returncode': proc.returncode, 'cause': cause,
                       'at': now()}
                store.append_event(msg)
                if on_event:
                    on_event(msg)
                continue

            n_fail += 1
            fail_row = {'task_key': key, **task, 'attempts': attempts,
                        'returncode': proc.returncode, 'cause': cause, 'at': now()}
            store.append_failed(fail_row)
            msg = {'type': 'task_failed', 'task_key': key, 'cause': cause,
                   'returncode': proc.returncode, 'at': now()}
            store.append_event(msg)
            if on_event:
                on_event(msg)
        if stopped:
            break

    done_final, _ = store.load()
    report = {
        'exp_dir': os.path.abspath(exp_dir),
        'started_at': started,
        'finished_at': now(),
        'elapsed_sec': round(now() - started, 2),
        'total_tasks': len(tasks),
        'done_total': len(done_final),
        'skipped_done': len(tasks) - len(pending),
        'ok_this_run': n_ok,
        'failed_this_run': n_fail,
        'restarts': n_restart,
        'corrupt_lines': corrupt,
        'stopped': stopped,
        'complete': (len(done_final) >= len(tasks)) and n_fail == 0 and not stopped,
        'heartbeat_timeout': heartbeat_timeout,
        'step_timeout': step_timeout,
        'max_restarts': max_restarts,
    }
    store.write_report(report)
    return report
