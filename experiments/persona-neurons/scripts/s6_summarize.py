"""Aggregate results into results/summary.json and print tables used by the report."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import RESULTS, read_jsonl


def stats(rs):
    sc = [r["scores"] for r in rs if r["scores"]["persona"] is not None]
    if not sc:
        return {}
    f = lambda k: float(np.mean([s[k] for s in sc]))
    return {"n": len(sc), "persona": f("persona"), "persona_ge2": int(sum(s["persona"] >= 2 for s in sc)),
            "coherence": f("coherence"), "task": f("task"),
            "keywords": float(np.mean([r["keyword_count"] for r in rs])),
            "tokens": float(np.mean([r["n_tokens"] for r in rs]))}


def main():
    out = {}
    s4 = read_jsonl(RESULTS / "s4_scored.jsonl")
    s5p = RESULTS / "s5_scored.jsonl"
    s5 = read_jsonl(s5p) if s5p.exists() else []

    # sweep: by direction x dose
    g = defaultdict(list)
    for r in s4:
        iv = r["interventions"][0]
        g["baseline" if iv["name"] == "baseline" else f"{iv['direction']}_{iv['dose']}"].append(r)
    out["sweep_by_condition"] = {k: stats(v) for k, v in sorted(g.items())}

    # generalization: by condition class
    if s5:
        sel = json.load(open(RESULTS / "s5_meta.json"))["chosen"]
        cls = defaultdict(list)
        for r in s5:
            c = r["condition"]
            cls[c].append(r)
            if c.startswith("random"):
                cls["random_all"].append(r)
                cls["random_for_" + c.split("_for_")[1]].append(r)
        out["generalization_by_condition"] = {k: stats(v) for k, v in sorted(cls.items())}
        base = {r["prompt_id"]: r["response"] for r in s5 if r["condition"] == "baseline"}
        out["generalization_zero_control_matches"] = all(
            r["response"] == base[r["prompt_id"]] for r in s5 if r["condition"] == "zero_control")
        out["generalization_by_category"] = {
            name: {cat: stats([r for r in s5 if r["condition"] == name and r["category"] == cat])
                   for cat in sorted({r["category"] for r in s5})}
            for name in ["baseline", "persona_system_prompt"] + sel}

    # cost accounting: generate() batches are counted once each
    tot_tok, gen_secs, seen = 0, 0.0, set()
    for f in ["s1_baseline.jsonl", "s3_sweep.jsonl", "s5_generations.jsonl"]:
        p = RESULTS / f
        if not p.exists():
            continue
        for r in read_jsonl(p):
            tot_tok += r["n_tokens"]
            key = (f, r.get("prompt_id"), r.get("system"), r["batch_seconds"])
            if key not in seen:
                seen.add(key); gen_secs += r["batch_seconds"]
    out["generated_tokens_under_study"] = tot_tok
    out["generation_seconds_under_study"] = round(gen_secs, 1)
    json.dump(out, open(RESULTS / "summary.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
