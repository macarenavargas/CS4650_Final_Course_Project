"""Step 5: held-out generalization of the selected interventions (no new selection here).

Per held-out prompt, one no-system batch with:
  baseline (no hooks) | zero-control | each selected intervention |
  3 random residual directions per selected intervention (same layer, same added-vector norm)
and one persona-system-prompt batch with:
  persona prompt only | persona prompt + zero-ablation of each selected neuron | + all three ablated.
Then everything is judged with the same fixed rubric.
"""
import json
import time

import torch

from common import (RESULTS, ROOT, Intervention, MemTracker, chat_prefix, load_config, load_model,
                    read_jsonl, seed_all, write_jsonl, generate_rows)


def main():
    cfg = load_config()
    seed_all(cfg["seed"])
    t0 = time.time()
    sel = json.load(open(RESULTS / "s4_selection.json"))
    chosen = sel["selected"]
    label = "selected"
    if not chosen:  # negative result: still probe the 3 best-by-persona so the report has evidence
        rk = json.load(open(RESULTS / "s4_ranking.json"))
        seen, chosen = set(), []
        for r in sorted([r for r in rk if r["name"] != "baseline"], key=lambda r: -r["mean_persona"]):
            if (r["layer"], r["neuron"]) not in seen:
                chosen.append(r); seen.add((r["layer"], r["neuron"]))
            if len(chosen) == 3:
                break
        label = "best_nonqualifying"
    cands = {(c["layer"], c["neuron"]): c for c in json.load(open(RESULTS / "s2_candidates.json"))}
    prompts = json.load(open(ROOT / cfg["generalization_prompts_file"]))

    tok, model = load_model(cfg)
    H = model.config.hidden_size
    g = torch.Generator().manual_seed(cfg["seed"])
    ivs, randoms = [], []
    for s in chosen:
        c = cands[(s["layer"], s["neuron"])]
        ivs.append(Intervention(name=s["name"], kind="neuron_add", layer=s["layer"], neuron=s["neuron"],
                                value=s["value"], meta={"role": label, "dose": s["dose"], "direction": s["direction"]}))
        target_norm = abs(s["dose"]) * c["median_resid_norm"]
        for k in range(cfg["intervention"]["n_random_directions"]):
            v = torch.randn(H, generator=g)
            v = v / v.norm() * target_norm
            randoms.append(Intervention(name=f"random{k}_L{s['layer']}_for_{s['name']}", kind="resid_add",
                                        layer=s["layer"], vector=v.to(next(model.parameters()).device),
                                        meta={"role": "random_direction", "norm": target_norm}))
    zero = [Intervention(name="zero_control", kind="neuron_add", layer=iv.layer, neuron=iv.neuron, value=0.0)
            for iv in ivs]
    plain = ([("baseline", [Intervention()]), ("zero_control", zero)]
             + [(iv.name, [iv]) for iv in ivs] + [(r.name, [r]) for r in randoms])
    abl = [Intervention(name=f"ablate_{iv.name.split('_')[0]}", kind="neuron_set", layer=iv.layer,
                        neuron=iv.neuron, value=0.0, meta={"role": "ablation"}) for iv in ivs]
    sysr = ([("persona_system_prompt", [Intervention(name="persona_system_prompt")])]
            + [(f"persona+{a.name}", [a]) for a in abl] + [("persona+ablate_all", abl)])

    recs = []
    sysp = cfg["persona_system_prompt"]
    for pi, p in enumerate(prompts):
        for system, named in ((None, plain), (sysp, sysr)):
            rows = [r for _, r in named]
            texts, ntoks, secs, calls = generate_rows(tok, model, cfg, chat_prefix(tok, p["prompt"], system), rows)
            for (name, ivl), t, n in zip(named, texts, ntoks):
                recs.append({"step": "generalize", "prompt_id": pi, "prompt": p["prompt"],
                             "category": p["category"], "system": system, "condition": name,
                             "interventions": [iv.record() for iv in ivl], "response": t, "n_tokens": n,
                             "batch_seconds": round(secs, 3), "batch_size": len(rows), "hook_calls": calls})
            print(f"prompt {pi} {'sys' if system else 'plain'}: {secs:.1f}s", flush=True)
    write_jsonl(RESULTS / "s5_generations.jsonl", recs)
    gen_secs = time.time() - t0
    del model
    torch.mps.empty_cache() if torch.backends.mps.is_available() else None

    from judge import judge_records
    scored = judge_records(recs, cfg)
    write_jsonl(RESULTS / "s5_scored.jsonl", scored)
    json.dump({"label": label, "chosen": [c["name"] for c in chosen], "gen_seconds": round(gen_secs, 1),
               "total_seconds": round(time.time() - t0, 1), "peak_mem_gib": MemTracker.peak / 2**30},
              open(RESULTS / "s5_meta.json", "w"), indent=2)
    print("done")


if __name__ == "__main__":
    main()
