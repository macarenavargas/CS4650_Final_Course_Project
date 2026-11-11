"""Analyze image<->chain similarity per model. Writes results/analysis.json and results/tables.md.

Conditions (per scene, image fixed):
  expert, paraphrased, hallucinated, hallucinated_trunc (length-matched),
  same_country (another scene's expert chain, same country), diff_country (different country).

Analyses
 A. Paired: win rate P[cos(img, expert) > cos(img, X)], mean diff, Wilcoxon, game-cluster bootstrap CI.
 B. Unpaired detector (no reference chain): AUROC for hallucinated vs expert using
    (1) raw cosine, (2) image-calibrated z = (cos - mean_img)/sd_img against all other scenes' expert chains,
    (3) retrieval percentile of the true image among all 500 images for the text.
 C. Text-only baselines: word count AUROC; logistic regression on text embeddings only
    (5-fold GroupKFold by game). If these match B, the image adds nothing.
"""
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
COND = ["paraphrased", "hallucinated", "hallucinated_trunc", "same_country", "diff_country"]
rng = np.random.default_rng(CFG["seed"])


def cluster_boot(diff, groups, n=2000):
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    stats = []
    for _ in range(n):
        pick = rng.choice(ug, len(ug))
        d = np.concatenate([diff[idx[g]] for g in pick])
        stats.append(((d > 0).mean(), d.mean()))
    s = np.array(stats)
    return {"win_ci": np.percentile(s[:, 0], [2.5, 97.5]).round(3).tolist(),
            "diff_ci": np.percentile(s[:, 1], [2.5, 97.5]).round(4).tolist()}


def analyze(key, scenes, npz, all_scenes):
    d = np.load(npz)
    img = {str(i): v for i, v in zip(d["image_ids"], d["image_vecs"])}
    txt = {str(i): v for i, v in zip(d["text_ids"], d["text_vecs"])}
    sid = [s["scene_id"] for s in scenes]
    games = np.array([s["game"] for s in scenes])
    by = {s["scene_id"]: s for s in all_scenes}
    prim = lambda s: txt[f"{s['scene_id']}|expert{s['expert_primary_k']}"]
    vec = {
        "expert": [prim(s) for s in scenes],
        "paraphrased": [txt[f"{s['scene_id']}|paraphrased"] for s in scenes],
        "hallucinated": [txt[f"{s['scene_id']}|hallucinated"] for s in scenes],
        "hallucinated_trunc": [txt[f"{s['scene_id']}|hallucinated_trunc"] for s in scenes],
        "same_country": [prim(by[s["same_country_src"]]) if s["same_country_src"] else None for s in scenes],
        "diff_country": [prim(by[s["diff_country_src"]]) for s in scenes],
    }
    I = np.stack([img[x] for x in sid])
    sim = {c: np.array([I[j] @ v if v is not None else np.nan for j, v in enumerate(vs)]) for c, vs in vec.items()}
    res = {"n_scenes": len(scenes), "mean_cos": {c: float(np.nanmean(v)) for c, v in sim.items()}, "paired": {}}

    # A. paired
    for c in COND:
        ok = ~np.isnan(sim[c])
        diff = sim["expert"][ok] - sim[c][ok]
        w = wilcoxon(diff)
        res["paired"][c] = {"n": int(ok.sum()), "win_rate": float((diff > 0).mean()),
                            "mean_diff": float(diff.mean()), "wilcoxon_p": float(w.pvalue),
                            "paired_d": float(diff.mean() / diff.std(ddof=1)), **cluster_boot(diff, games[ok])}
    # hallucinated vs same-country real chain: which is closer to the image?
    ok = ~np.isnan(sim["same_country"])
    for h in ["hallucinated", "hallucinated_trunc"]:
        diff = sim[h][ok] - sim["same_country"][ok]
        res["paired"][f"{h}_minus_same_country"] = {
            "n": int(ok.sum()), "win_rate": float((diff > 0).mean()), "mean_diff": float(diff.mean()),
            "wilcoxon_p": float(wilcoxon(diff).pvalue), **cluster_boot(diff, games[ok])}

    # B. unpaired detectors
    E = np.stack(vec["expert"])
    S_all = I @ E.T                                    # image x expert-text
    off = ~np.eye(len(sid), dtype=bool)
    mu = np.array([S_all[j][off[j]].mean() for j in range(len(sid))])
    sd = np.array([S_all[j][off[j]].std() for j in range(len(sid))])

    def retrieval_pct(V):                              # fraction of other images scoring below the true one
        S = np.stack(V) @ I.T
        true = S[np.arange(len(sid)), np.arange(len(sid))]
        return ((S < true[:, None]).sum(1)) / (len(sid) - 1)

    det = {}
    for neg in ["hallucinated", "hallucinated_trunc"]:
        for pos in ["expert", "paraphrased"]:
            y = np.r_[np.ones(len(sid)), np.zeros(len(sid))]
            raw = np.r_[sim[pos], sim[neg]]
            z = np.r_[(sim[pos] - mu) / sd, (sim[neg] - mu) / sd]
            rp = np.r_[retrieval_pct(vec[pos]), retrieval_pct(vec[neg])]
            det[f"{pos}_vs_{neg}"] = {"auroc_raw_cos": float(roc_auc_score(y, raw)),
                                      "auroc_img_calibrated_z": float(roc_auc_score(y, z)),
                                      "auroc_retrieval_pct": float(roc_auc_score(y, rp))}
    res["detector"] = det
    res["retrieval_top1"] = {c: float((retrieval_pct(vec[c]) == 1.0).mean())
                             for c in ["expert", "paraphrased", "hallucinated", "hallucinated_trunc"]}

    # C. text-only baselines (same texts, no image)
    words = {c: np.array([len(t.split()) for t in [(by[x]["expert"][str(by[x]["expert_primary_k"])]
                                                     if c == "expert" else by[x][c]) for x in sid]])
             for c in ["expert", "hallucinated", "hallucinated_trunc"]}
    words["paraphrased"] = np.array([len(by[x]["paraphrased"].split()) for x in sid])
    tb = {}
    for pos in ["expert", "paraphrased"]:
        for neg in ["hallucinated", "hallucinated_trunc"]:
            y = np.r_[np.ones(len(sid)), np.zeros(len(sid))]
            X = np.vstack([np.stack(vec[pos]), np.stack(vec[neg])])
            g = np.r_[games, games]
            p = cross_val_predict(LogisticRegression(C=1.0, max_iter=2000), X, y, cv=GroupKFold(5), groups=g,
                                  method="predict_proba")[:, 1]
            tb[f"{pos}_vs_{neg}"] = {
                "auroc_shorter_is_factual": float(roc_auc_score(y, -np.r_[words[pos], words[neg]])),
                "auroc_text_embedding_logreg": float(roc_auc_score(y, p))}
    res["text_only"] = tb
    return res


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-games", type=int, default=None,
                    help="restrict ALL models to the seeded game subset used by s1_embed --n-games")
    a = ap.parse_args()
    all_scenes = [json.loads(l) for l in open(ROOT / "data" / "scenes.jsonl")]
    scenes = all_scenes
    tag = ""
    if a.n_games:
        from s1_embed import subset_games
        keep = subset_games(a.n_games)
        scenes = [s for s in all_scenes if s["game"] in keep]
        tag = f"_games{a.n_games}"
    out, rows = {}, []
    for m in CFG["models"]:
        emb = ROOT / "results" / "emb"
        p = next((q for q in [emb / f"{m['key']}.npz", emb / f"{m['key']}{tag}.npz"] if q.exists()), None)
        if p is None:
            print("skip (no embeddings):", m["key"])
            continue
        r = analyze(m["key"], scenes, p, all_scenes)
        r["embeddings_file"] = p.name
        out[m["key"]] = r
        pr, dt, tb = r["paired"], r["detector"], r["text_only"]
        rows.append(f"| {m['key']} | " + " | ".join(
            f"{pr[c]['win_rate']:.2f} [{pr[c]['win_ci'][0]:.2f}, {pr[c]['win_ci'][1]:.2f}]" for c in COND)
            + f" | {pr['hallucinated_trunc_minus_same_country']['win_rate']:.2f}"
            + f" | {dt['expert_vs_hallucinated_trunc']['auroc_raw_cos']:.2f} / {dt['expert_vs_hallucinated_trunc']['auroc_img_calibrated_z']:.2f} / {dt['expert_vs_hallucinated_trunc']['auroc_retrieval_pct']:.2f}"
            + f" | {tb['expert_vs_hallucinated_trunc']['auroc_text_embedding_logreg']:.2f} |")
    (ROOT / "results" / f"analysis{tag}.json").write_text(json.dumps(out, indent=2))
    hdr = ("| model | win vs paraphrased | win vs hallucinated | win vs halluc. (len-matched) | win vs same-country | "
           "win vs diff-country | P[halluc_trunc closer than same-country] | AUROC expert vs halluc_trunc: raw / z / retrieval | "
           "text-only AUROC |\n|" + "---|" * 9)
    table = hdr + "\n" + "\n".join(rows)
    (ROOT / "results" / f"tables{tag}.md").write_text(table + "\n")
    print(table)
    print(json.dumps({k: {"mean_cos": v["mean_cos"], "retrieval_top1": v["retrieval_top1"],
                          "detector": v["detector"], "text_only": v["text_only"]} for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
