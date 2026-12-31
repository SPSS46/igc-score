"""Isolated single-task worker launched by guard.run_guarded.

The parent watchdog kills this process if it hangs; a result is committed only
after the callable returns a complete, validated dict.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--exp', required=True)
    ap.add_argument('--task-file', required=True)
    ap.add_argument('--runner', default='src.experiment_task:run_task')
    ap.add_argument('--hb-interval', type=float, default=2.0)
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    if root not in sys.path:
        sys.path.insert(0, root)

    from src.guard import ResultStore, run_worker

    mod_name, fn_name = args.runner.split(':', 1)
    call = getattr(importlib.import_module(mod_name), fn_name)
    with open(args.task_file, 'r', encoding='utf-8') as f:
        task = json.load(f)

    store = ResultStore(args.exp)
    row = run_worker(store, task, call, hb_interval=args.hb_interval)
    print('[guard_worker] OK %s' % row['task_key'], flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
