"""Live progress dashboard for this experiment's runs. Stdlib only; reads files on disk, never calls any API.

  python3 scripts/monitor.py            # serves http://localhost:8765 (auto-refreshes every 5 s)
  python3 scripts/monitor.py --once     # print the status JSON and exit
  python3 scripts/monitor.py --port 8766 # current follow-up dashboard

Shows:
  * follow-up queue: overall saved-step progress, every dataset/model, active condition and recent log
    (reads NPZ zip directories only; never loads embedding arrays)
  * per dataset x model: document-mode embeddings, query-mode embeddings, instruction-sweep conditions done
  * Gemini spend since the baseline in logs/gemini_baseline.json (new cache items x documented price)
  * running pipeline processes, and the tail of every log in logs/ (start runs with output to logs/<name>.log)
"""
import json
import argparse
import os
import re
import subprocess
import sys
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"
CACHE = ROOT.parent / "georc-hallucination-distance" / "results" / "emb" / "gemini_embedding_2_cache.jsonl"
MODELS = ["gemini_embedding_2", "qwen3_vl_embedding_2b", "embeddinggemma_2", "jina_v5_omni_small"]
EMB_KEYS = ["img", "orig", "half", "plus_cap", "plus_offtopic", "lower", "template", "query", "mismatch"]
# Gemini Embedding 2 standard (paid) tier, checked 2026-11-09: $0.20 / 1M text tokens, $0.00012 / image.
PRICE_TXT_PER_TOK, PRICE_IMG = 0.20e-6, 0.00012
_gem = {"pos": None, "txt_chars": 0, "txt": 0, "img": 0}
_checkpoint_keys = {}


def followup_status():
    try:
        queue = json.loads((ROOT / "results/followup_status.json").read_text())
    except (OSError, ValueError):
        return None
    pairs = ["base", "find_image", "find_passage", "retrieve_image", "retrieve_passage",
             "represent_image", "represent_passage", "nonsense"]
    rows = []
    active = None
    alive = False
    try:
        os.kill(queue["pid"], 0)
        alive = True
    except (KeyError, OSError):
        pass
    for job in queue.get("jobs", []):
        ds, key = job["dataset"], job["model"]
        res = ROOT / "results" if ds == "coco" else ROOT / "results/flickr"
        p = res / "followup" / f"{key}.npz"
        keys = npz_keys(p)
        if keys is not None:
            _checkpoint_keys[str(p)] = keys
        keys = keys if keys is not None else _checkpoint_keys.get(str(p), set())
        conditions = (["base", "query", "nonsense"] if key == "embeddinggemma_2" else
                      ["base", "query"] if key == "jina_v5_omni_small" else pairs)
        expected = [f"{side}__{c}" for c in conditions for side in ("text", "image")]
        row = {**job, "steps_done": len(keys & set(expected)), "steps_total": len(expected),
               "conditions": [{"name": c, "text": f"text__{c}" in keys,
                               "image": f"image__{c}" in keys} for c in conditions]}
        rows.append(row)
        if job["state"] in ("running", "validating"):
            missing = [k for k in expected if k not in keys]
            row["current_step"] = missing[0] if missing else "Analysis / finalizing"
            log = LOGS / (f"smoke_{key}.log" if job["state"] == "validating" else f"followup_{ds}_{key}.log")
            try:
                with log.open("rb") as f:
                    f.seek(max(0, log.stat().st_size - 16000))
                    tail = f.read().decode(errors="replace").split("\nRUN ")[-1].splitlines()
                row["log_tail"] = [x for x in tail if x.strip()][-14:]
                row["log_age_s"] = int(time.time() - log.stat().st_mtime)
            except OSError:
                row["log_tail"], row["log_age_s"] = [], None
            active = row
    return {"state": queue["state"], "runner_alive": alive, "active": active, "jobs": rows,
            "jobs_done": sum(j["state"] == "complete" for j in rows), "jobs_total": len(rows),
            "steps_done": sum(j["steps_done"] for j in rows),
            "steps_total": sum(j["steps_total"] for j in rows),
            "started_utc": queue.get("started_utc"),
            "final_analysis": queue["state"] == "running" and active is None and bool(rows),
            "interventions": queue.get("intervention_returncodes", {})}


def npz_keys(p):
    try:
        with zipfile.ZipFile(p) as z:  # cheap: reads only the zip directory
            return {n.removesuffix(".npy") for n in z.namelist()}
    except Exception:
        return None


def sweep_conditions():
    try:
        return json.loads((ROOT / "results" / "sweep" / "conditions.json").read_text())
    except Exception:
        return {}


def gemini_spend():
    base = LOGS / "gemini_baseline.json"
    if not CACHE.exists() or not base.exists():
        return None
    b = json.loads(base.read_text())
    if _gem["pos"] is None:
        _gem["pos"] = b["offset"]
    with open(CACHE, "rb") as f:  # incremental: only parse lines added since the last poll
        f.seek(_gem["pos"])
        while True:
            ln = f.readline()
            if not ln.endswith(b"\n"):
                break
            _gem["pos"] = f.tell()
            h = ln[7:11]
            if h == b"img:":
                _gem["img"] += 1
            else:
                _gem["txt"] += 1
                _gem["txt_chars"] += b.get("avg_text_chars", 90)
    tok = _gem["txt_chars"] / 4
    return {"since": b["note"], "new_images": _gem["img"], "new_texts": _gem["txt"],
            "est_tokens": int(tok), "est_cost_if_billed": round(tok * PRICE_TXT_PER_TOK + _gem["img"] * PRICE_IMG, 3),
            "approved_budget": b.get("approved_budget")}


def processes():
    try:
        out = subprocess.run(["ps", "-Ao", "pid,etime,command"], capture_output=True, text=True).stdout
    except Exception:
        return []
    rows = []
    for ln in out.splitlines():
        m = re.search(r"scripts/(s\d\w*\.py)(.*)$", ln)
        if m and "uv run" not in ln and "python" in ln:
            pid, et = ln.split()[:2]
            env = "flickr" if "flickr" in ln else ""
            rows.append({"pid": pid, "elapsed": et, "script": m.group(1), "args": m.group(2).strip()})
    return rows


def logs():
    out = []
    for p in sorted(LOGS.glob("*.log")):
        try:
            lines = [l for l in p.read_text(errors="replace").splitlines() if l.strip()]
        except Exception:
            continue
        last = lines[-1] if lines else ""
        prog = None
        for l in reversed(lines):
            m = re.search(r"embedded (\d+)/(\d+)", l)
            if m:
                prog = [int(m.group(1)), int(m.group(2))]
                break
        out.append({"name": p.stem, "age_s": int(time.time() - p.stat().st_mtime), "tail": lines[-12:],
                    "done": any(re.search(r"(ALL|GEMINI)_DONE", l) for l in lines[-3:]),
                    "error": any("Traceback" in l for l in lines[-40:]), "batch_progress": prog, "last": last})
    return out


def status():
    conds = sweep_conditions()
    table = []
    for ds in ["coco", "flickr"]:
        res = ROOT / "results" if ds == "coco" else ROOT / "results" / ds
        for m in MODELS:
            ek = npz_keys(res / "emb" / f"{m}.npz") or set()
            sk = npz_keys(res / "sweep" / f"{m}.npz") or set()
            total = len(conds.get(m, {}))
            table.append({"dataset": ds, "model": m,
                          "emb": [len(ek & set(EMB_KEYS)), len(EMB_KEYS)], "query": "orig_query" in ek,
                          "sweep": [len(sk & set(conds.get(m, {}))), total],
                          "sweep_planned": ds == "coco" or m != "gemini_embedding_2"})
    return {"time": datetime.now(ZoneInfo("America/New_York")).strftime("%I:%M:%S %p %Z"),
            "followup": followup_status(), "table": table, "gemini": gemini_spend(),
            "processes": processes(), "logs": logs()}


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Gap Runs Monitor</title><style>
:root{--bg:#fafaf9;--fg:#1c1917;--mut:#78716c;--card:#fff;--line:#e7e5e4;--ok:#15803d;--run:#b45309;--bad:#b91c1c;--bar:#2563eb;--track:#e7e5e4}
@media (prefers-color-scheme:dark){:root{--bg:#0c0a09;--fg:#e7e5e4;--mut:#a8a29e;--card:#1c1917;--line:#292524;--ok:#4ade80;--run:#fbbf24;--bad:#f87171;--bar:#60a5fa;--track:#292524}}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 ui-sans-serif,system-ui,sans-serif}
main{max-width:1100px;margin:0 auto;padding:20px 16px}h1{font-size:24px;margin:0 0 4px}h2{font-size:15px;margin:22px 0 8px}
.mut{color:var(--mut)}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;overflow-x:auto}
table{border-collapse:collapse;width:100%}td,th{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
th{font-weight:600;color:var(--mut);font-size:12px}.bar{display:inline-block;width:110px;height:8px;background:var(--track);border-radius:4px;vertical-align:middle;margin-right:6px;overflow:hidden}
.bar>i{display:block;height:100%;background:var(--bar)}.ok{color:var(--ok)}.run{color:var(--run)}.bad{color:var(--bad)}
.kpis{display:flex;gap:12px;flex-wrap:wrap}.kpi{flex:1 1 160px}.kpi b{display:block;font-size:22px}
pre{margin:6px 0 0;font:12px/1.4 ui-monospace,monospace;white-space:pre-wrap;word-break:break-all;max-height:220px;overflow:auto}
.hero{margin-top:20px;padding:22px}.hero b{font-size:32px}.wide{display:block;width:100%;height:14px;margin:14px 0 8px}.badge{display:inline-block;border-radius:5px;padding:2px 7px;background:var(--track);font-size:12px}.jobs{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:12px}.job h3{margin:0 0 4px;font-size:15px}.job .bar{width:100%;display:block;margin:12px 0 6px}.conditions{display:flex;gap:5px;flex-wrap:wrap;margin-top:10px}.condition{font-size:11px;padding:3px 6px;background:var(--track);border-radius:4px}.condition.done{color:var(--ok)}.condition.partial{color:var(--run)}details{margin-top:22px}summary{cursor:pointer;color:var(--mut)}a{color:var(--bar)}
</style></head><body><main><h1>Modality-gap runs</h1><div class="mut" id="t">loading…</div>
<section id="followup" aria-live="polite"></section>
<details><summary>Earlier pilot experiments and diagnostic logs</summary>
<h2>Gemini spend (since baseline)</h2><div class="card kpis" id="g"></div>
<h2>Pipeline status</h2><div class="card"><table id="tb"></table></div>
<h2>Running processes</h2><div class="card" id="p"></div>
<h2>Logs</h2><div id="l"></div></details></main><script>
const bar=(a,b)=>{const f=b?a/b:0;return `<span class="bar"><i style="width:${(100*f).toFixed(0)}%"></i></span>${a}/${b}`};
const esc=s=>s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const names={qwen3_vl_embedding_2b:'Qwen3-VL 2B',clip_vit_l14:'CLIP ViT-L/14',siglip2_so400m:'SigLIP2',embeddinggemma_2:'EmbeddingGemma 2',jina_v5_omni_small:'Jina v5 omni',gme_2b:'GME 2B'};
function followup(f){if(!f)return '<div class=card>No follow-up queue found.</div>';
 const pct=f.steps_total?100*f.steps_done/f.steps_total:0;
 const active=f.active;
 const state=f.state==='running'&&!f.runner_alive?'Runner unavailable — check the process':f.state.replaceAll('_',' ');
 const age=active?.log_age_s;
 return `<div class="card hero"><span class=badge>${esc(state)}</span><div style="display:flex;justify-content:space-between;align-items:baseline;margin-top:12px"><span>Saved embedding progress</span><b>${pct.toFixed(1)}%</b></div><span class="bar wide" role=progressbar aria-label="Saved embedding progress" aria-valuemin=0 aria-valuemax=100 aria-valuenow="${pct.toFixed(1)}"><i style="width:${pct}%"></i></span><span>${f.steps_done} / ${f.steps_total} saved text & image steps · ${f.jobs_done} / ${f.jobs_total} dataset runs complete</span><p class=mut style="margin-bottom:0">Progress counts saved steps, not elapsed time. Models have different speeds; the bar advances when a complete condition is saved. Final retrieval analysis runs afterward.</p></div>
 <h2>Right now</h2><div class=card>${active?`<strong>${esc(names[active.model]||active.model)} · ${esc(active.dataset.toUpperCase())}</strong><div style="margin-top:6px">${active.state==='validating'?'Small validation run':esc(active.current_step.replace('__',' · '))}</div><div class=mut>Last log update: ${age===null?'not available':age+' seconds ago'}. An unfinished step may take several minutes.</div><pre>${esc((active.log_tail||[]).join('\n'))}</pre>`:f.final_analysis?'Embedding jobs finished; running final retrieval analysis.':`Queue is ${esc(state)}.`}</div>
 <h2>All dataset runs</h2><div class=jobs>${f.jobs.map(j=>`<div class="card job"><h3>${esc(names[j.model]||j.model)} <span class=mut>· ${esc(j.dataset.toUpperCase())}</span></h3><span class="${j.state==='complete'?'ok':j.state==='failed'?'bad':j.state==='running'?'run':'mut'}">${esc(j.state)}</span>${bar(j.steps_done,j.steps_total)} saved steps<div class=conditions>${j.conditions.map(c=>`<span class="condition ${c.text&&c.image?'done':c.text||c.image?'partial':''}" title="${esc(c.name)}: text ${c.text?'saved':'pending'}, image ${c.image?'saved':'pending'}">${c.text&&c.image?'✓ ':c.text||c.image?'◐ ':''}${esc(c.name.replaceAll('_',' '))}</span>`).join('')}</div></div>`).join('')}</div>`;
}
async function tick(){try{const s=await (await fetch('status.json',{cache:'no-store'})).json();
document.getElementById('t').textContent='updated '+s.time+' · refreshes every 5 s';
document.getElementById('followup').innerHTML=followup(s.followup);
const g=s.gemini;document.getElementById('g').innerHTML=g?`<div class=kpi><span class=mut>est. cost if billed</span><b>$${g.est_cost_if_billed.toFixed(3)}</b>${g.approved_budget?'<span class=mut>approved ≈ '+g.approved_budget+'</span>':''}</div>
<div class=kpi><span class=mut>new text items</span><b>${g.new_texts.toLocaleString()}</b><span class=mut>~${(g.est_tokens/1e6).toFixed(2)}M tokens</span></div>
<div class=kpi><span class=mut>new images</span><b>${g.new_images}</b></div><div class=kpi><span class=mut>baseline</span><div>${esc(g.since)}</div></div>`:'<span class=mut>no baseline</span>';
document.getElementById('tb').innerHTML='<tr><th>dataset</th><th>model</th><th>document-mode embeddings</th><th>query mode</th><th>instruction sweep</th></tr>'+
s.table.map(r=>`<tr><td>${r.dataset}</td><td>${r.model}</td><td>${bar(...r.emb)}</td><td class="${r.query?'ok':'mut'}">${r.query?'✓ done':'—'}</td><td>${r.sweep_planned&&r.sweep[1]?bar(...r.sweep):'<span class=mut>not planned</span>'}</td></tr>`).join('');
document.getElementById('p').innerHTML=s.processes.length?'<table><tr><th>pid</th><th>elapsed</th><th>script</th><th>args</th></tr>'+s.processes.map(p=>`<tr><td>${p.pid}</td><td>${p.elapsed}</td><td>${p.script}</td><td>${esc(p.args)}</td></tr>`).join('')+'</table>':'<span class=mut>no pipeline scripts running</span>';
document.getElementById('l').innerHTML=s.logs.map(l=>{const st=l.error?'<span class=bad>error</span>':l.done?'<span class=ok>done</span>':'<span class=run>running</span>';
return `<div class=card style="margin-bottom:10px"><b>${esc(l.name)}</b> · ${st} · <span class=mut>last write ${l.age_s}s ago</span>${l.batch_progress?' · current batch step '+bar(...l.batch_progress):''}<pre>${esc(l.tail.join('\n'))}</pre></div>`}).join('')||'<span class=mut>no logs in logs/</span>';
}catch(e){document.getElementById('t').textContent='monitor server not reachable: '+e}}
tick();setInterval(tick,5000);</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        body, ctype = (json.dumps(status()).encode(), "application/json") if self.path.startswith("/status.json") \
            else (PAGE.encode(), "text/html; charset=utf-8")
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.once:
        print(json.dumps(status(), indent=1))
    else:
        port = args.port
        print(f"monitor on http://localhost:{port}", flush=True)
        ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
