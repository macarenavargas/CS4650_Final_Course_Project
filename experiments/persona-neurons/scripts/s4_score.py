"""Step 4: judge baseline + sweep responses, aggregate per intervention, select up to three."""
import json
import time
from collections import defaultdict

import numpy as np

from common import RESULTS, load_config, read_jsonl, write_jsonl
from judge import judge_records


def main():
    cfg = load_config()
    t0 = time.time()
    base = read_jsonl(RESULTS / "s1_baseline.jsonl")
    sweep = read_jsonl(RESULTS / "s3_sweep.jsonl")
    assert len(sweep) == 576, len(sweep)
    scored = judge_records(base + sweep, cfg)
    write_jsonl(RESULTS / "s4_scored.jsonl", scored)

    agg = defaultdict(list)
    for r in scored:
        agg[r["interventions"][0]["name"]].append(r)
    sel = cfg["selection"]
    rows = []
    for name, rs in agg.items():
        sc = [r["scores"] for r in rs]
        ok = [s for s in sc if s["persona"] is not None]
        p = np.array([s["persona"] for s in ok]); c = np.array([s["coherence"] for s in ok])
        t = np.array([s["task"] for s in ok])
        iv = rs[0]["interventions"][0]
        rows.append({
            "name": name, "layer": iv["layer"], "neuron": iv["neuron"], "direction": iv.get("direction"),
            "dose": iv.get("dose"), "value": iv["value"], "n": len(ok),
            "mean_persona": float(p.mean()), "n_persona_ge2": int((p >= 2).sum()),
            "mean_coherence": float(c.mean()), "mean_task": float(t.mean()),
            "mean_keywords": float(np.mean([r["keyword_count"] for r in rs])),
            "mean_tokens": float(np.mean([r["n_tokens"] for r in rs])),
        })
    for r in rows:
        r["qualifies"] = (r["name"] != "baseline" and r["n_persona_ge2"] >= sel["min_prompts_persona_ge2"]
                          and r["mean_task"] >= sel["min_mean_task"]
                          and r["mean_coherence"] >= sel["min_mean_coherence"])
    rows.sort(key=lambda r: (-r["qualifies"], -r["mean_persona"], -r["mean_task"]))
    selected, used = [], set()
    for r in rows:
        if r["qualifies"] and (r["layer"], r["neuron"]) not in used:
            selected.append(r); used.add((r["layer"], r["neuron"]))
        if len(selected) == sel["n_selected"]:
            break
    json.dump(rows, open(RESULTS / "s4_ranking.json", "w"), indent=2)
    json.dump({"selected": selected, "negative_result": len(selected) == 0,
               "n_qualifying": sum(r["qualifies"] for r in rows),
               "parse_failures": sum(not r["scores"]["judge_parse_ok"] for r in scored),
               "seconds": round(time.time() - t0, 1)},
              open(RESULTS / "s4_selection.json", "w"), indent=2)
    print(f"{'name':28s} pers  n>=2 coh  task  kw")
    for r in rows[:25]:
        print(f"{r['name']:28s} {r['mean_persona']:.2f}  {r['n_persona_ge2']}   {r['mean_coherence']:.2f} "
              f"{r['mean_task']:.2f} {r['mean_keywords']:.1f} {'*' if r['qualifies'] else ''}")
    print("selected:", [r["name"] for r in selected])


if __name__ == "__main__":
    main()
