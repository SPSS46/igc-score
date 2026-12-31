"""Self-test runner for the anti-hang guard (no torch / GPU required).

Simulates three real failure modes:
  - hang_once:   heartbeat freezes while the process stays alive (CUDA/kernel deadlock)
  - crash_once:  child exits with an exception (OOM / driver error)
  - normal:      completes and commits one atomic result row
On the retry after a hang/crash, the task heals so resume can be verified.
"""
from __future__ import annotations

import json
import os
import time

from src.guard import task_key


def _prior_fault(exp_dir: str, key: str, event_type: str) -> bool:
    p = os.path.join(exp_dir, 'watchdog_events.jsonl')
    if not os.path.exists(p):
        return False
    with open(p, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                e = json.loads(line)
            except Exception:
                continue
            if e.get('type') == event_type and e.get('task_key') == key:
                return True
    return False


def run_task(task: dict, hb) -> dict:
    exp_dir = os.path.dirname(os.path.abspath(hb.store.results_path))
    key = task_key(task)

    if task.get('hang_once') and not _prior_fault(exp_dir, key, 'hang_kill'):
        hb.set_step('simulated_deadlock')
        hb.stop()  # freeze heartbeat; parent watchdog must kill this process
        while True:
            time.sleep(10)

    if task.get('crash_once') and not _prior_fault(exp_dir, key, 'task_retry'):
        hb.set_step('simulated_crash')
        raise RuntimeError('simulated OOM / CUDA driver crash')

    hb.set_step('working')
    time.sleep(float(task.get('sleep_sec', 0.15)))
    return {
        'psnr': float(task.get('value', 30.0)),
        'igc_score': round(1.0 / (1.0 + float(task.get('value', 30.0))), 5),
        'E_disp': 0.0, 'E_occ': 0.0, 'E_reproj': 0.0, 'floater_rate': 0.0,
        'device': 'demo', 'peak_mem_mb': 0.0,
    }
