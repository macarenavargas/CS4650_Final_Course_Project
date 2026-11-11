"""Step 3: additive single-neuron interventions on the six search prompts.

delta = signed_dose * median_resid_norm[layer] / ||W_down[:, neuron]||
so the intervention adds a vector of norm |dose| * median_resid_norm to the residual stream
(decoder layer does `residual + mlp(x)` with no scaling; down_proj has no bias).
'pro' pushes the activation in the direction the target statements moved it (sign of score).

Preflight checks (saved to results/s3_preflight.json):
  1. hooked generation with delta=0 reproduces the Step 1 baseline exactly;
  2. the pre-hook fires on cached decode steps (seq_len 1), not only on prefill;
  3. cached and uncached greedy decoding agree under a nonzero intervention.
Each generate() batch also carries a zero-delta control row that must match the baseline.
"""
import json
import time

import torch

from common import (RESULTS, HookManager, Intervention, MemTracker, append_jsonl, chat_prefix,
                    generate_rows, layers, load_config, load_model, read_jsonl, seed_all)


def build_interventions(cands, cfg):
    out = []
    for c in cands:
        for direction in cfg["intervention"]["directions"]:
            for dose in cfg["intervention"]["doses"]:
                sgn = c["sign"] * (1 if direction == "pro" else -1)
                delta = sgn * dose * c["median_resid_norm"] / c["down_col_norm"]
                name = f"L{c['layer']}n{c['neuron']}_{direction}_{dose}"
                out.append(Intervention(name=name, kind="neuron_add", layer=c["layer"],
                                        neuron=c["neuron"], value=float(delta),
                                        meta={"direction": direction, "dose": dose,
                                              "signed_dose": sgn * dose, "cand_rank": c["rank"]}))
    return out


@torch.inference_mode()
def preflight(tok, model, cfg, ivs, baseline):
    res = {}
    p0 = cfg["search_prompts"][0]
    prefix = chat_prefix(tok, p0)
    zero = Intervention(name="zero", kind="neuron_add", layer=ivs[0].layer, neuron=ivs[0].neuron, value=0.0)
    texts, _, _, calls = generate_rows(tok, model, cfg, prefix, [[zero]])
    res["zero_matches_baseline"] = texts[0] == baseline[0]["response"]
    res["hook_calls_zero_run"] = calls
    res["hook_fires_on_cached_decode"] = calls["decode"] > 0

    # cached vs uncached under the strongest intervention of the first candidate
    iv = max(ivs[:4], key=lambda x: abs(x.value))
    dev = next(model.parameters()).device
    ids = tok(prefix, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
    n = 24
    with HookManager(model, [[iv]]):
        cached = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                max_new_tokens=n, use_cache=True, temperature=None, top_p=None, top_k=None,
                                pad_token_id=tok.eos_token_id)[0, ids.shape[1]:].tolist()
        seq = ids
        for _ in range(n):
            nxt = model(input_ids=seq, use_cache=False).logits[0, -1].argmax()
            seq = torch.cat([seq, nxt.view(1, 1)], 1)
        uncached = seq[0, ids.shape[1]:].tolist()
    k = min(len(cached), len(uncached))
    res["cached_vs_uncached_intervention"] = iv.name
    res["cached_vs_uncached_match"] = cached[:k] == uncached[:k]
    res["cached_text"] = tok.decode(cached)
    res["uncached_text"] = tok.decode(uncached)
    return res


def main():
    cfg = load_config()
    seed_all(cfg["seed"])
    t0 = time.time()
    tok, model = load_model(cfg)
    cands = json.load(open(RESULTS / "s2_candidates.json"))
    baseline = read_jsonl(RESULTS / "s1_baseline.jsonl")
    ivs = build_interventions(cands, cfg)
    assert len(ivs) == 96

    pf = preflight(tok, model, cfg, ivs, baseline)
    print(json.dumps(pf, indent=2))
    (RESULTS / "s3_preflight.json").write_text(json.dumps(pf, indent=2))
    assert pf["zero_matches_baseline"] and pf["hook_fires_on_cached_decode"] and pf["cached_vs_uncached_match"]

    out = RESULTS / "s3_sweep.jsonl"
    done = {(r["prompt_id"], r["interventions"][0]["name"]) for r in read_jsonl(out)} if out.exists() else set()
    per = cfg["generation"]["batch_size"] - 1  # one slot reserved for the zero control row
    ctrl_log = []
    for pi, p in enumerate(cfg["search_prompts"]):
        prefix = chat_prefix(tok, p)
        todo = [iv for iv in ivs if (pi, iv.name) not in done]
        for i in range(0, len(todo), per):
            chunk = todo[i:i + per]
            zero_row = [Intervention(name="zero_control", kind="neuron_add", layer=iv.layer,
                                     neuron=iv.neuron, value=0.0) for iv in chunk]
            rows = [zero_row] + [[iv] for iv in chunk]
            texts, ntoks, secs, calls = generate_rows(tok, model, cfg, prefix, rows)
            ok = texts[0] == baseline[pi]["response"]
            ctrl_log.append({"prompt_id": pi, "batch_start": i, "zero_control_matches_baseline": ok})
            recs = [{"step": "sweep", "prompt_id": pi, "prompt": p, "system": None,
                     "interventions": [iv.record()], "response": t, "n_tokens": n,
                     "batch_seconds": round(secs, 3), "batch_size": len(rows),
                     "hook_calls": calls, "zero_control_ok": ok}
                    for iv, t, n in zip(chunk, texts[1:], ntoks[1:])]
            append_jsonl(out, recs)
            print(f"prompt {pi} batch {i//per}: {secs:.1f}s, zero-control ok={ok}, "
                  f"peak {MemTracker.peak/2**30:.2f} GiB", flush=True)
    append_jsonl(RESULTS / "s3_zero_controls.jsonl", ctrl_log)
    print(f"done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
