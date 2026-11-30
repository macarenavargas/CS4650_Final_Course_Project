"""What does the image<->text gap direction encode? Per model:

1. Gap basics: |g| with g = mean(img) - mean(caption); matched cosine; retrieval R@1 both ways.
2. Edits: for each text edit, how far it moves captions along the unit gap direction g_hat, as the
   fraction of the image-text gap it closes (+ = toward images); share of the edit's displacement that
   lies along g_hat; change in matched image-caption cosine.
3. Natural variation: across an image's 5 human captions (content held ~fixed), do longer captions sit
   further toward the image side? Do mismatched captions sit at the same gap position as matched ones?
4. Does removing the gap direction / centering each modality change retrieval?
Output: printed tables + results/analysis.json
"""
import json
from pathlib import Path

from .models import MODELS

import numpy as np
from scipy.stats import spearmanr, wilcoxon

from .common import DATA, RES
VARIANTS = ["half", "plus_cap", "plus_offtopic", "lower", "template", "query", "mismatch"]
data = json.loads((DATA / "items.json").read_text())
items = data["items"]
img_index = {c: i for i, c in enumerate(data["images"])}
cap_img = np.array([img_index[it["img"]] for it in items])
nwords = np.array([it["n_words"] for it in items])


def l2(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def r_at_1(I, T):
    S = T @ I.T                                   # captions x images
    t2i = (S.argmax(1) == cap_img).mean()
    i2t = (cap_img[S.argmax(0)] == np.arange(len(I))).mean()
    return t2i, i2t


out = {}
for f in sorted((RES / "emb").glob("*.npz")):
    if f.stem not in MODELS:
        continue
    E = dict(np.load(f))
    key = f.stem
    I, T = E["img"], E["orig"]
    g = I.mean(0) - T.mean(0)
    gh = g / np.linalg.norm(g)
    Ic = I[cap_img]
    m_cos = (Ic * T).sum(1)
    gap_len = I.mean(0) @ gh - T.mean(0) @ gh
    t2i, i2t = r_at_1(I, T)
    res = {"gap_norm": float(np.linalg.norm(g)), "matched_cos": float(m_cos.mean()),
           "img_img_cos": float((I @ I.T)[np.triu_indices(len(I), 1)].mean()),
           "txt_txt_cos": float((T[:500] @ T[:500].T)[np.triu_indices(500, 1)].mean()),
           "R1_t2i": float(t2i), "R1_i2t": float(i2t)}
    print(f"\n=== {key} ===")
    print(f"|gap| {res['gap_norm']:.3f} | matched img-cap cos {res['matched_cos']:.3f} | mean img-img cos "
          f"{res['img_img_cos']:.3f} | cap-cap cos {res['txt_txt_cos']:.3f} | R@1 t2i {t2i:.2f} i2t {i2t:.2f}")

    print(f"{'edit':14s} {'gap closed':>11s} {'p':>8s} {'along-gap share':>16s} {'d matched cos':>14s}")
    res["edits"] = {}
    for v in VARIANTS + (["orig_query"] if "orig_query" in E else []):
        Tv = E[v]
        d = Tv - T
        dproj = d @ gh
        closed = dproj / gap_len
        share = np.abs(dproj) / np.maximum(np.linalg.norm(d, axis=1), 1e-9)
        dcos = (Ic * Tv).sum(1) - m_cos
        p = wilcoxon(dproj).pvalue
        res["edits"][v] = {"gap_closed": float(closed.mean()), "p": float(p), "along_share": float(share.mean()),
                           "d_matched_cos": float(dcos.mean())}
        print(f"{v:14s} {closed.mean():+11.1%} {p:8.0e} {share.mean():16.2f} {dcos.mean():+14.3f}")

    # natural variation within image
    proj = T @ gh
    rhos = []
    for i in range(len(I)):
        idx = np.where(cap_img == i)[0]
        if len(set(nwords[idx])) > 1:
            rhos.append(spearmanr(nwords[idx], proj[idx])[0])
    rhos = np.array([r for r in rhos if np.isfinite(r)])
    resid = proj - np.array([proj[cap_img == c].mean() for c in cap_img])
    rho_mc = spearmanr(resid, m_cos - np.array([m_cos[cap_img == c].mean() for c in cap_img]))[0]
    mis_proj = E["mismatch"] @ gh
    res["natural"] = {"within_image_rho_len_proj_mean": float(rhos.mean()), "frac_positive": float((rhos > 0).mean()),
                      "within_image_rho_proj_matchedcos": float(rho_mc),
                      "mismatch_minus_orig_proj_in_gap_units": float((mis_proj - proj).mean() / gap_len)}
    print(f"within-image: rho(caption length, gap position) mean {rhos.mean():+.2f} ({(rhos > 0).mean():.0%} of images positive)")
    print(f"within-image: rho(gap position, matched cos) {rho_mc:+.2f}")
    print(f"mismatched captions vs matched, gap position diff: {res['natural']['mismatch_minus_orig_proj_in_gap_units']:+.1%} of gap")

    # remove gap direction / centering
    rm = lambda X: l2(X - np.outer(X @ gh, gh))
    t2i_rm, i2t_rm = r_at_1(rm(I), rm(T))
    t2i_c, i2t_c = r_at_1(l2(I - I.mean(0)), l2(T - T.mean(0)))
    res["retrieval_after"] = {"remove_gap_dir": [float(t2i_rm), float(i2t_rm)], "center": [float(t2i_c), float(i2t_c)]}
    print(f"R@1 t2i/i2t: raw {t2i:.2f}/{i2t:.2f} | gap direction removed {t2i_rm:.2f}/{i2t_rm:.2f} | centered {t2i_c:.2f}/{i2t_c:.2f}")
    if "orig_query" in E:
        q_t2i, q_i2t = r_at_1(I, E["orig_query"])
        res["retrieval_query_mode"] = [float(q_t2i), float(q_i2t)]
        print(f"R@1 with captions in QUERY mode: t2i {q_t2i:.2f} i2t {q_i2t:.2f} "
              f"(|gap| {np.linalg.norm(I.mean(0) - E['orig_query'].mean(0)):.3f} vs document mode {res['gap_norm']:.3f})")
    out[key] = res
(RES / "analysis.json").write_text(json.dumps(out, indent=1))
