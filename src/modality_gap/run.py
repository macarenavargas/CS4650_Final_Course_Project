"""Explicit, resumable two-model queue. Never invoked by importing the package."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
import signal
import subprocess
import sys

from .common import ROOT
from .models import MODELS


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=list(MODELS), default=list(MODELS))
    parser.add_argument('--datasets', nargs='+', choices=['coco', 'flickr'], default=['coco', 'flickr'])
    args = parser.parse_args()
    logdir = ROOT / 'logs'
    logdir.mkdir(parents=True, exist_ok=True)
    (ROOT / 'results').mkdir(parents=True, exist_ok=True)
    lock = (logdir / 'followup.lock').open('w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Another follow-up queue is already running')
    status_path = ROOT / 'results/followup_status.json'
    state = dict(started_utc=now(), pid=os.getpid(), state='running',
                 jobs=[dict(dataset=ds, model=k, state='queued') for k in args.models for ds in args.datasets])
    child = None

    def save():
        temp = status_path.with_suffix('.tmp')
        temp.write_text(json.dumps(state, indent=2))
        temp.replace(status_path)

    def stop(signum, frame):
        raise KeyboardInterrupt

    def execute(stage, ds='coco', extra=(), logfile=None):
        nonlocal child
        env = dict(os.environ, GAP_DATA=ds, MODALITY_GAP_ROOT=str(ROOT),
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', VECLIB_MAXIMUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
        cmd = [sys.executable, '-m', 'modality_gap', stage, '--dataset', ds, *extra]
        with (logdir / (logfile or f'{stage}_{ds}.log')).open('a') as f:
            f.write(f'\nRUN {now()}\n'); f.flush()
            child = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
            code = child.wait()
            child = None
        return code

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    save()
    try:
        validated = {}
        for job in state['jobs']:
            ds, key = job['dataset'], job['model']
            job.update(started_utc=now(), state='validating', log=str(logdir/f'followup_{ds}_{key}.log'))
            save()
            if key not in validated:
                validated[key] = execute('followup', 'coco', [key, '--smoke'], f'smoke_{key}.log')
            job['preflight_returncode'] = validated[key]
            if validated[key]:
                job.update(state='failed', ended_utc=now()); save(); continue
            job['state'] = 'running'; save()
            code = execute('followup', ds, [key], f'followup_{ds}_{key}.log')
            job.update(returncode=code, state='complete' if code == 0 else 'failed', ended_utc=now())
            save()
            job['analysis_returncode'] = execute('analyze-followup', ds)
            save()
            execute('report')
        state['intervention_returncodes'] = {ds: execute('intervene', ds) for ds in args.datasets}
        ok = all(j['state']=='complete' and j.get('analysis_returncode')==0 for j in state['jobs'])
        ok = ok and all(c==0 for c in state['intervention_returncodes'].values())
        state.update(state='complete' if ok else 'finished_with_errors', ended_utc=now())
    except KeyboardInterrupt:
        state.update(state='paused', stopped_utc=now(), stop_reason='Queue interrupted; saved arrays retained.')
        for job in state['jobs']:
            if job['state'] in ('running', 'queued', 'validating'):
                job['state'] = 'paused'
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait()
        state['pid'] = None
        save()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    execute('report')
    if state['state'] == 'paused':
        raise SystemExit(130)


if __name__ == '__main__':
    main()
