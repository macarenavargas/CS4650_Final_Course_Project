"""Durable sequential GPU queue. Resume by rerunning; completed arrays are skipped.

Each model gets a fresh process. Failures are recorded and do not discard other
jobs. Status is written to results/followup_status.json and each task has a log.
"""
import json
import os
import fcntl
from pathlib import Path
import subprocess
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT.parent / "georc-hallucination-distance/.venv/bin/python"
GME = ROOT / "envs/gme/.venv/bin/python"
STATUS = ROOT / "results/followup_status.json"


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    logdir = ROOT / "logs"
    logdir.mkdir(exist_ok=True)
    lock = (logdir / "followup.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another follow-up queue is already running")
    status = {"started_utc": now(), "pid": os.getpid(), "jobs": [], "state": "running"}
    jobs = [(ds, key) for key in ("qwen3_vl_embedding_2b", "clip_vit_l14", "siglip2_so400m",
                                  "embeddinggemma_2", "jina_v5_omni_small", "gme_2b")
            for ds in ("coco", "flickr")]
    status["jobs"] = [{"dataset": ds, "model": key, "state": "queued"} for ds, key in jobs]
    preflight = {}
    for row in status["jobs"]:
        ds, key = row["dataset"], row["model"]
        env = dict(os.environ, GAP_DATA=ds, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   VECLIB_MAXIMUM_THREADS="1", OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
        log = logdir / f"followup_{ds}_{key}.log"
        row.update(started_utc=now(), state="running", log=str(log))
        STATUS.write_text(json.dumps(status, indent=2))
        if key not in preflight:
            row["state"] = "validating"
            STATUS.write_text(json.dumps(status, indent=2))
            with (logdir / f"smoke_{key}.log").open("a") as f:
                result = subprocess.run([str(GME if key == "gme_2b" else PY), str(ROOT / "scripts/s5_followup.py"), key,
                                         "--smoke"], cwd=ROOT, env=dict(env, GAP_DATA="coco"), stdout=f, stderr=subprocess.STDOUT)
            preflight[key] = result.returncode
        row["preflight_returncode"] = preflight[key]
        if preflight[key]:
            row.update(state="failed", ended_utc=now())
            STATUS.write_text(json.dumps(status, indent=2))
            continue
        row["state"] = "running"
        STATUS.write_text(json.dumps(status, indent=2))
        with log.open("a") as f:
            f.write(f"\nRUN {now()}\n")
            f.flush()
            result = subprocess.run([str(GME if key == "gme_2b" else PY), str(ROOT / "scripts/s5_followup.py"), key],
                                    cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        row.update(state="complete" if result.returncode == 0 else "failed", returncode=result.returncode, ended_utc=now())
        STATUS.write_text(json.dumps(status, indent=2))
        with (logdir / f"followup_analysis_{ds}.log").open("a") as f:
            analysis = subprocess.run([str(PY), str(ROOT / "scripts/s7_followup_analyze.py")], cwd=ROOT, env=env,
                                     stdout=f, stderr=subprocess.STDOUT)
            row["analysis_returncode"] = analysis.returncode
        subprocess.run([str(PY), str(ROOT / "scripts/s8_followup_report.py")], cwd=ROOT)
    # Include all newly embedded models in the direct intervention experiment.
    for ds in ("coco", "flickr"):
        env = dict(os.environ, GAP_DATA=ds, VECLIB_MAXIMUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        with (logdir / f"intervention_{ds}.log").open("a") as f:
            result = subprocess.run([str(PY), str(ROOT / "scripts/s6_intervene.py")], cwd=ROOT, env=env,
                                    stdout=f, stderr=subprocess.STDOUT)
        status.setdefault("intervention_returncodes", {})[ds] = result.returncode
    status.update(state="complete" if all(r["state"] == "complete" and r["analysis_returncode"] == 0 for r in status["jobs"])
                  and all(c == 0 for c in status["intervention_returncodes"].values()) else "finished_with_errors", ended_utc=now())
    STATUS.write_text(json.dumps(status, indent=2))
    subprocess.run([str(PY), str(ROOT / "scripts/s8_followup_report.py")], cwd=ROOT)


if __name__ == "__main__":
    main()
