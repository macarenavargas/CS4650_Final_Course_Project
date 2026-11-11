"""Modality-gap analysis: is there a shared "image minus text" vector, and does removing it help detection?

Part 1, geometry (per model, image vs PRIMARY expert chain of the same scene):
  - centroid gap ||mu_img - mu_txt||, cosine between centroids, within-modality spread
  - offset share: ||mean(D)||^2 / mean(||D||^2) with D_i = img_i - txt_i
      (fraction of the pair-difference energy that is one constant vector; 1 = pure offset)
  - mean cos(D_i, g) on held-out games (how well one vector describes each pair's difference)
  - split-half stability: cos(g_A, g_B) for random halves of the games (50 splits)
  - 1-D separability: accuracy of telling image from text by projection onto g alone (held-out)

Part 2, does gap correction change the hallucination detector? Similarity variants, all fit on
TRAINING games (5-fold GroupKFold by game) from images + primary expert chains only:
  raw        cos(img, txt)
  center     cos(img - mu_img, txt - mu_txt)            (remove each modality's centroid)
  shift      cos(img - g, txt)                          (move images into the text region)
  ridge      cos(W img, txt), W = ridge map image->expert-text (cross-modal translation)
Evaluated on held-out games: expert retrieval top-1, paired win rates, AUROC (raw score and retrieval).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
VARIANTS = ["raw", "center", "shift", "ridge"]


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def load(key, scenes, all_scenes, tag):
    emb = ROOT / "results" / "emb"
    p = next((q for q in [emb / f"{key}.npz", emb / f"{key}{tag}.npz"] if q.exists()), None)
    if p is None:
        return None
    d = np.load(p)
    img = {str(i): v for i, v in zip(d["image_ids"], d["image_vecs"])}
    txt = {str(i): v for i, v in zip(d["text_ids"], d["text_vecs"])}
    by = {s["scene_id"]: s for s in all_scenes}
    prim = lambda s: txt[f"{s['scene_id']}|expert{s['expert_primary_k']}"]
    V = {"img": np.stack([img[s["scene_id"]] for s in scenes]),
         "expert": np.stack([prim(s) for s in scenes]),
         "paraphrased": np.stack([txt[f"{s['scene_id']}|paraphrased"] for s in scenes]),
         "hallucinated_trunc": np.stack([txt[f"{s['scene_id']}|hallucinated_trunc"] for s in scenes]),
         "hallucinated": np.stack([txt[f"{s['scene_id']}|hallucinated"] for s in scenes]),
         "diff_country": np.stack([prim(by[s["diff_country_src"]]) for s in scenes])}
    sc_mask = np.array([s["same_country_src"] is not None for s in scenes])
    V["same_country"] = np.stack([prim(by[s["same_country_src"]]) if s["same_country_src"] else np.zeros_like(V["expert"][0])
                                  for s in scenes])
    return V, sc_mask, p.name


def geometry(V, games, rng):
    I, T = V["img"], V["expert"]
    mu_i, mu_t = I.mean(0), T.mean(0)
    g = mu_i - mu_t
    D = I - T
    out = {
        "centroid_gap_norm": float(np.linalg.norm(g)),
        "cos_between_centroids": float(unit(mu_i) @ unit(mu_t)),
        "spread_img": float(np.linalg.norm(I - mu_i, axis=1).mean()),
        "spread_txt": float(np.linalg.norm(T - mu_t, axis=1).mean()),
        "offset_share_of_pair_diff_energy": float((g @ g) / (D * D).sum(1).mean()),
        "mean_matched_cos": float((I * T).sum(1).mean()),
    }
    # held-out consistency + 1-D separability
    cons, acc = [], []
    for tr, te in GroupKFold(5).split(I, groups=games):
        gt = I[tr].mean(0) - T[tr].mean(0)
        cons.extend(unit(D[te]) @ unit(gt))
        thr = ((I[tr] @ unit(gt)).mean() + (T[tr] @ unit(gt)).mean()) / 2
        acc.extend(list((I[te] @ unit(gt)) > thr) + list((T[te] @ unit(gt)) <= thr))
    out["heldout_mean_cos_pairdiff_to_gap"] = float(np.mean(cons))
    out["heldout_1d_gap_projection_modality_acc"] = float(np.mean(acc))
    ug = np.unique(games)
    stab = []
    for _ in range(50):
        a = set(rng.choice(ug, len(ug) // 2, replace=False))
        m = np.array([x in a for x in games])
        ga, gb = I[m].mean(0) - T[m].mean(0), I[~m].mean(0) - T[~m].mean(0)
        stab.append(unit(ga) @ unit(gb))
    out["split_half_gap_cos_mean"] = float(np.mean(stab))
    out["split_half_gap_cos_min"] = float(np.min(stab))
    return out


def transformed(V, tr, variant):
    """Return (image_side, text_side_fn) using parameters fit on training scenes `tr` only."""
    I, T = V["img"], V["expert"]
    mu_i, mu_t = I[tr].mean(0), T[tr].mean(0)
    if variant == "raw":
        return unit(I), lambda X: unit(X)
    if variant == "center":
        return unit(I - mu_i), lambda X: unit(X - mu_t)
    if variant == "shift":
        return unit(I - (mu_i - mu_t)), lambda X: unit(X)
    if variant == "ridge":
        r = Ridge(alpha=1.0, fit_intercept=True).fit(I[tr], T[tr])
        return unit(r.predict(I)), lambda X: unit(X)
    raise ValueError(variant)


def detection(V, sc_mask, games):
    n = len(games)
    conds = ["expert", "paraphrased", "hallucinated_trunc", "hallucinated", "same_country", "diff_country"]
    res = {}
    for var in VARIANTS:
        S = {c: np.full(n, np.nan) for c in conds}
        RP = {c: np.full(n, np.nan) for c in ["expert", "paraphrased", "hallucinated_trunc", "hallucinated"]}
        for tr, te in GroupKFold(5).split(V["img"], groups=games):
            Ih, f = transformed(V, tr, var)
            for c in conds:
                S[c][te] = (Ih[te] * f(V[c][te])).sum(1)
            for c in RP:                            # retrieval: rank true image among ALL images
                Q = f(V[c][te]) @ Ih.T
                true = Q[np.arange(len(te)), te]
                RP[c][te] = (Q < true[:, None]).sum(1) / (n - 1)
        r = {"expert_retrieval_top1": float((RP["expert"] == 1.0).mean())}
        for c in ["paraphrased", "hallucinated_trunc", "same_country", "diff_country"]:
            ok = sc_mask if c == "same_country" else np.ones(n, bool)
            r[f"win_expert_vs_{c}"] = float((S["expert"][ok] > S[c][ok]).mean())
        r["p_halluc_trunc_closer_than_same_country"] = float((S["hallucinated_trunc"][sc_mask] > S["same_country"][sc_mask]).mean())
        y = np.r_[np.ones(n), np.zeros(n)]
        for neg in ["hallucinated_trunc", "hallucinated"]:
            for pos in ["expert", "paraphrased"]:
                r[f"auroc_{pos}_vs_{neg}_score"] = float(roc_auc_score(y, np.r_[S[pos], S[neg]]))
                r[f"auroc_{pos}_vs_{neg}_retrieval"] = float(roc_auc_score(y, np.r_[RP[pos], RP[neg]]))
        res[var] = r
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-games", type=int, default=None)
    a = ap.parse_args()
    all_scenes = [json.loads(l) for l in open(ROOT / "data" / "scenes.jsonl")]
    scenes, tag = all_scenes, ""
    if a.n_games:
        from s1_embed import subset_games
        keep = subset_games(a.n_games)
        scenes, tag = [s for s in all_scenes if s["game"] in keep], f"_games{a.n_games}"
    games = np.array([s["game"] for s in scenes])
    out = {}
    for m in CFG["models"]:
        loaded = load(m["key"], scenes, all_scenes, tag)
        if loaded is None:
            print("skip (no embeddings):", m["key"])
            continue
        V, sc_mask, fname = loaded
        rng = np.random.default_rng(CFG["seed"])
        out[m["key"]] = {"embeddings_file": fname, "n_scenes": len(scenes),
                         "geometry": geometry(V, games, rng), "detection": detection(V, sc_mask, games)}
    (ROOT / "results" / f"modality_gap{tag}.json").write_text(json.dumps(out, indent=2))

    print("\nGEOMETRY")
    print(f"{'model':24s} {'gap|':>7s} {'cosCent':>8s} {'sprImg':>7s} {'sprTxt':>7s} {'offShare':>9s} {'cos(D,g)':>9s} {'1D-acc':>7s} {'stab':>6s}")
    for k, v in out.items():
        G = v["geometry"]
        print(f"{k:24s} {G['centroid_gap_norm']:7.3f} {G['cos_between_centroids']:8.3f} {G['spread_img']:7.3f} {G['spread_txt']:7.3f} "
              f"{G['offset_share_of_pair_diff_energy']:9.3f} {G['heldout_mean_cos_pairdiff_to_gap']:9.3f} "
              f"{G['heldout_1d_gap_projection_modality_acc']:7.3f} {G['split_half_gap_cos_mean']:6.3f}")
    print("\nDETECTION (held-out games)")
    print(f"{'model':24s} {'variant':7s} {'top1':>5s} {'winHT':>6s} {'winSC':>6s} {'HT>SC':>6s} {'AUC E/HT':>9s} {'AUC E/HT ret':>13s} {'AUC P/HT':>9s}")
    for k, v in out.items():
        for var, r in v["detection"].items():
            print(f"{k:24s} {var:7s} {r['expert_retrieval_top1']:5.2f} {r['win_expert_vs_hallucinated_trunc']:6.2f} "
                  f"{r['win_expert_vs_same_country']:6.2f} {r['p_halluc_trunc_closer_than_same_country']:6.2f} "
                  f"{r['auroc_expert_vs_hallucinated_trunc_score']:9.2f} {r['auroc_expert_vs_hallucinated_trunc_retrieval']:13.2f} "
                  f"{r['auroc_paraphrased_vs_hallucinated_trunc_score']:9.2f}")


if __name__ == "__main__":
    main()
