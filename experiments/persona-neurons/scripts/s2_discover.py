"""Step 2: rank MLP neurons by standardized activation difference (target vs. both controls).

Activation = input to mlp.down_proj, i.e. act_fn(gate_proj(x)) * up_proj(x), pooled (mean) over
the statement's content tokens only. Statements are presented as the assistant reply to a fixed
user turn; template, user, and trailing <|im_end|> tokens are excluded.
Also records per-layer median residual-stream norm (output of each decoder layer) over the
same content tokens, used to set intervention doses.
"""
import json
import time

import numpy as np
import torch

from common import RESULTS, ROOT, chat_prefix, layers, load_config, load_model, read_jsonl, seed_all

GROUPS = ["target", "planner", "assistant"]


@torch.inference_mode()
def main():
    cfg = load_config()
    seed_all(cfg["seed"])
    t0 = time.time()
    tok, model = load_model(cfg)
    dev = next(model.parameters()).device
    L = len(layers(model))
    triples = read_jsonl(ROOT / cfg["discovery"]["triples_file"])
    prefix = chat_prefix(tok, cfg["discovery"]["context_prompt"])
    pre_ids = tok(prefix, add_special_tokens=False).input_ids

    cache = {}
    handles = [layers(model)[l].mlp.down_proj.register_forward_pre_hook(
        (lambda l: lambda m, a: cache.__setitem__(l, a[0][0].float()))(l)) for l in range(L)]

    pooled = {g: [] for g in GROUPS}  # g -> list of [L, I]
    resid_norms = [[] for _ in range(L)]
    token_log = []
    for tr in triples:
        for g in GROUPS:
            full = tok(prefix + tr[g], add_special_tokens=False).input_ids
            assert full[:len(pre_ids)] == pre_ids, "prefix tokenization not stable"
            content = slice(len(pre_ids), len(full))
            out = model(input_ids=torch.tensor([full], device=dev), output_hidden_states=True)
            pooled[g].append(torch.stack([cache[l][content].mean(0) for l in range(L)]).cpu().numpy())
            for l in range(L):
                resid_norms[l].extend(out.hidden_states[l + 1][0, content].float().norm(dim=-1).tolist())
            token_log.append({"id": tr["id"], "group": g,
                              "content_tokens": tok.convert_ids_to_tokens(full[content])})
    for h in handles:
        h.remove()

    A = {g: np.stack(pooled[g]) for g in GROUPS}  # [N, L, I]
    def paired_d(x, y):
        diff = x - y
        return diff.mean(0) / (diff.std(0, ddof=1) + 1e-6)
    d_plan = paired_d(A["target"], A["planner"])
    d_asst = paired_d(A["target"], A["assistant"])
    same = np.sign(d_plan) == np.sign(d_asst)
    score = np.where(same, np.sign(d_plan) * np.minimum(np.abs(d_plan), np.abs(d_asst)), 0.0)

    dc = cfg["discovery"]
    order = np.argsort(-np.abs(score), axis=None)
    chosen, per_layer = [], {}
    for flat in order:
        l, i = np.unravel_index(flat, score.shape)
        if per_layer.get(l, 0) >= dc["max_per_layer"]:
            continue
        chosen.append((int(l), int(i)))
        per_layer[l] = per_layer.get(l, 0) + 1
        if len(chosen) == dc["n_candidates"]:
            break
    assert len({l for l, _ in chosen}) >= dc["min_layers"], "candidates span too few layers"

    med = [float(np.median(r)) for r in resid_norms]
    W = [layers(model)[l].mlp.down_proj.weight for l in range(L)]  # [H, I]
    cands = []
    for rank, (l, i) in enumerate(chosen):
        col_norm = float(W[l][:, i].float().norm())
        cands.append({
            "rank": rank, "layer": l, "neuron": i, "score": float(score[l, i]),
            "sign": int(np.sign(score[l, i])),
            "d_vs_planner": float(d_plan[l, i]), "d_vs_assistant": float(d_asst[l, i]),
            "mean": {g: float(A[g][:, l, i].mean()) for g in GROUPS},
            "std": {g: float(A[g][:, l, i].std(ddof=1)) for g in GROUPS},
            "per_statement": {g: [round(float(v), 4) for v in A[g][:, l, i]] for g in GROUPS},
            "down_col_norm": col_norm, "median_resid_norm": med[l],
        })
    # Permutation null: within each triple, randomly pick which statement plays "target".
    rng = np.random.default_rng(cfg["seed"])
    stack = np.stack([A[g] for g in GROUPS], 1)  # [N, 3, L, I]
    null_max, null_24th = [], []
    for _ in range(50):
        perm = np.array([rng.permutation(3) for _ in range(stack.shape[0])])
        P = stack[np.arange(stack.shape[0])[:, None], perm]  # permuted groups
        a, b = paired_d(P[:, 0], P[:, 1]), paired_d(P[:, 0], P[:, 2])
        s = np.where(np.sign(a) == np.sign(b), np.minimum(np.abs(a), np.abs(b)), 0.0)
        top = np.sort(s, axis=None)[::-1]
        null_max.append(float(top[0])); null_24th.append(float(top[23]))
    perm_null = {"n_perm": 50, "max_abs_score_mean": float(np.mean(null_max)),
                 "max_abs_score_p95": float(np.percentile(null_max, 95)),
                 "rank24_abs_score_mean": float(np.mean(null_24th)),
                 "observed_max": float(np.abs(score).max()),
                 "observed_rank24": float(abs(cands[-1]["score"])) if cands else None,
                 "frac_null_max_ge_observed_max": float(np.mean(np.array(null_max) >= np.abs(score).max()))}
    print("permutation null:", perm_null)
    (RESULTS / "s2_permutation_null.json").write_text(json.dumps(perm_null, indent=2))
    (RESULTS / "s2_candidates.json").write_text(json.dumps(cands, indent=2))
    (RESULTS / "s2_layer_stats.json").write_text(json.dumps({
        "median_resid_norm": med,
        "n_resid_tokens_per_layer": len(resid_norms[0]),
        "top_abs_score_per_layer": [float(np.abs(score[l]).max()) for l in range(L)],
        "n_neurons_abs_score_gt_1": [int((np.abs(score[l]) > 1).sum()) for l in range(L)],
    }, indent=2))
    with open(RESULTS / "s2_content_tokens.jsonl", "w") as f:
        for r in token_log:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    np.save(RESULTS / "s2_score.npy", score.astype(np.float32))

    print("median residual norm per layer:", [round(m, 1) for m in med])
    print("layers used:", sorted(per_layer.items()))
    for c in cands:
        print(f"L{c['layer']:2d} n{c['neuron']:4d} score={c['score']:+.2f} "
              f"(vsP {c['d_vs_planner']:+.2f}, vsA {c['d_vs_assistant']:+.2f}) "
              f"means T/P/A={c['mean']['target']:+.3f}/{c['mean']['planner']:+.3f}/{c['mean']['assistant']:+.3f}")
    print(f"done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
