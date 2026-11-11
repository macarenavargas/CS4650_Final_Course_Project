"""Evaluate style-equalized (LLM claim-extracted) chains.

Usage: uv run python s4_rewrite_eval.py <rewrite_dir> <output_file_name> [model_key ...]

Reads <rewrite_dir>/key.jsonl (id -> scene_id, cond) and <rewrite_dir>/<output_file_name>
(id -> claims, claims_masked). For each open model: embeds the rewritten texts, reuses that model's
saved image embeddings, and reports for expert vs hallucinated claims:
  - text-only: leave-one-game-out logistic regression AUROC, and typicality AUROC
    (cos to the mean of OTHER games' rewritten expert claims) -> did rewriting remove the style cue?
  - image: paired win rate P[cos(img, expert) > cos(img, halluc)], AUROC on raw score, and
    retrieval-percentile AUROC (true image ranked among all 500 images; style-proof),
    for raw and centered similarity (centroids fit on OTHER games only).
Compared with the same scenes' ORIGINAL (formatting-stripped, full-length) chains.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s1_embed import CFG, KINDS, ROOT, l2  # noqa: E402

OPEN = ["embeddinggemma_2", "qwen3_vl_embedding_2b", "jina_v5_omni_small"]


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def evaluate(I_scene, E, H, games, I_all, scene_idx, mu_img_all, mu_txt_fn):
    """I_scene: images of pilot scenes; E/H: text vecs; I_all: all 500 images (for retrieval)."""
    n = len(games)
    y = np.r_[np.ones(n), np.zeros(n)]
    g2 = np.r_[games, games]
    X = np.vstack([E, H])
    p = cross_val_predict(LogisticRegression(max_iter=3000), X, y, cv=LeaveOneGroupOut(), groups=g2,
                          method="predict_proba")[:, 1]
    typ = np.zeros(2 * n)
    for gm in np.unique(games):
        te, tr = games == gm, games != gm
        c = unit(E[tr].mean(0))
        typ[np.r_[te, np.zeros(n, bool)]] = unit(E[te]) @ c
        typ[np.r_[np.zeros(n, bool), te]] = unit(H[te]) @ c
    out = {"text_only_logreg_auroc": roc_auc_score(y, p), "text_only_typicality_auroc": roc_auc_score(y, typ)}
    for var in ["raw", "center"]:
        sE, sH, rE, rH = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        for gm in np.unique(games):
            te, tr = games == gm, games != gm
            if var == "raw":
                Ia, f = unit(I_all), unit
            else:
                mt = mu_txt_fn(tr)
                Ia, f = unit(I_all - mu_img_all), (lambda Z, mt=mt: unit(Z - mt))
            Is = Ia[scene_idx[te]]
            sE[te], sH[te] = (Is * f(E[te])).sum(1), (Is * f(H[te])).sum(1)
            for V, R in ((E, rE), (H, rH)):
                Q = f(V[te]) @ Ia.T
                true = Q[np.arange(te.sum()), scene_idx[te]]
                R[te] = (Q < true[:, None]).sum(1) / (len(Ia) - 1)
        out[f"{var}_win_expert"] = float((sE > sH).mean())
        out[f"{var}_auroc_score"] = roc_auc_score(y, np.r_[sE, sH])
        out[f"{var}_auroc_retrieval"] = roc_auc_score(y, np.r_[rE, rH])
    return {k: round(float(v), 3) for k, v in out.items()}


def main():
    rdir = ROOT / sys.argv[1]
    outname = sys.argv[2]
    models = sys.argv[3:] or OPEN
    key = {r["id"]: r for r in map(json.loads, open(rdir / "key.jsonl"))}
    rew = {r["id"]: r for r in map(json.loads, open(rdir / outname))}
    assert set(key) == set(rew), "rewrite output ids do not match key"
    all_scenes = [json.loads(l) for l in open(ROOT / "data" / "scenes.jsonl")]
    by = {s["scene_id"]: s for s in all_scenes}
    lookup = {(k["scene_id"], k["cond"]): i for i, k in key.items()}
    all_sids = sorted({k["scene_id"] for k in key.values()})
    # drop scenes where either rewrite has no visual claims (e.g. the "hallucinated" chain is a refusal)
    sids = [s for s in all_sids if rew[lookup[(s, "expert")]]["claims"] and rew[lookup[(s, "hallucinated")]]["claims"]]
    print("dropped (empty claims):", sorted(set(all_sids) - set(sids)))
    games = np.array([by[s]["game"] for s in sids])
    sent = lambda t: [x for x in __import__("re").split(r"(?<=[.!?])\s+", t.strip()) if x]

    def lenmatch(field):  # hallucinated claims cut to the expert's number of claim sentences
        return [" ".join(sent(rew[lookup[(s, "hallucinated")]][field])[:len(sent(rew[lookup[(s, "expert")]][field]))])
                for s in sids]
    texts = {
        "claims": ([rew[lookup[(s, "expert")]]["claims"] for s in sids], [rew[lookup[(s, "hallucinated")]]["claims"] for s in sids]),
        "claims_lenmatch": ([rew[lookup[(s, "expert")]]["claims"] for s in sids], lenmatch("claims")),
        "masked_lenmatch": ([rew[lookup[(s, "expert")]]["claims_masked"] for s in sids], lenmatch("claims_masked")),
    }
    wc = lambda L: float(np.median([len(t.split()) for t in L]))
    print(f"pilot: {len(sids)} scenes, {len(np.unique(games))} games | median words expert {wc(texts['claims'][0])}, "
          f"halluc {wc(texts['claims'][1])} | empty: expert {sum(not t for t in texts['claims'][0])}, "
          f"halluc {sum(not t for t in texts['claims'][1])}")
    results = {}
    for mk in models:
        m = next(x for x in CFG["models"] if x["key"] == mk)
        d = np.load(ROOT / "results" / "emb" / f"{mk}.npz")
        img_ids = [str(x) for x in d["image_ids"]]
        I_all = d["image_vecs"]
        tid = {str(t): i for i, t in enumerate(d["text_ids"])}
        T = d["text_vecs"]
        scene_idx = np.array([img_ids.index(s) for s in sids])
        # centroids for "center": images over ALL scenes (unlabeled), text from other games' expert chains
        mu_img_all = I_all.mean(0)
        enc = KINDS[m["kind"]](m)
        res = {}
        orig_E = np.stack([T[tid[f"{s}|expert{by[s]['expert_primary_k']}"]] for s in sids])
        orig_H = np.stack([T[tid[f"{s}|hallucinated"]] for s in sids])
        res["original"] = evaluate(I_all[scene_idx], orig_E, orig_H, games, I_all, scene_idx, mu_img_all,
                                   lambda tr: orig_E[tr].mean(0))
        for name, (te, th) in texts.items():
            E = l2(enc.texts([t or "(no visual claims)" for t in te]))
            H = l2(enc.texts([t or "(no visual claims)" for t in th]))
            res[name] = evaluate(I_all[scene_idx], E, H, games, I_all, scene_idx, mu_img_all,
                                 lambda tr, E=E: E[tr].mean(0))
        results[mk] = res
        del enc
    (rdir / f"eval_{Path(outname).stem}.json").write_text(json.dumps(results, indent=2))
    cols = ["text_only_logreg_auroc", "text_only_typicality_auroc", "raw_win_expert", "raw_auroc_score",
            "raw_auroc_retrieval", "center_win_expert", "center_auroc_score", "center_auroc_retrieval"]
    print(f"{'model':24s} {'texts':14s} " + " ".join(f"{c.replace('text_only_', 'txt_').replace('_auroc', '')[:13]:>13s}" for c in cols))
    for mk, res in results.items():
        for name, r in res.items():
            print(f"{mk:24s} {name:14s} " + " ".join(f"{r[c]:13.2f}" for c in cols))


if __name__ == "__main__":
    main()
