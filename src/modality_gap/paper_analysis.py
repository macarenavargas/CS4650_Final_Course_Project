"""Paper analyses on cached embeddings; no model is loaded.

1. Centering absorption: does per-modality mean-centering remove an
   instruction's retrieval gain? Gains are text-to-image R@1 changes relative to
   the base condition, computed raw and after centering both modalities.
2. Sweep regression: across instruction conditions, does projected gap closure
   predict the R@1 change, also after residualizing on the matched-cosine change?
3. Paired image-cluster bootstrap CIs (2,000 draws, seed 4650) for every R@1
   change. Captions are resampled with their image.
4. Gap diagnostics: for text-to-image retrieval, adding alpha*g to every query
   before normalization ranks images by t.i + alpha*(g.i); the shift acts as an
   image-level prior b_i = g.i. We report whether that prior favours the correct
   image over the strongest wrong image, plus variance shares along g.

All statistics are conditional on the fixed 400-image galleries. Centering uses
each gallery's own means (transductive). Output: <RES>/paper_analysis.json.
"""
import json

import numpy as np
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm

from .common import DATA, DATASET, RES
from .models import MODELS

SEED = 4650
N_BOOT = 2000
MIN_GAIN = 0.01   # absorbed fraction is reported only when |raw gain| >= 1 pp


def l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def center(x):
    return l2(x - x.mean(0))


def load_labels(data_dir=DATA):
    d = json.loads((data_dir / "items.json").read_text())
    index = {im: i for i, im in enumerate(d["images"])}
    return np.array([index[it["img"]] for it in d["items"]])


def caption_hits(I, T, labels):
    """Per-caption text-to-image top-1 hit (0/1)."""
    return ((T @ I.T).argmax(1) == labels).astype(float)


def per_image(values, labels, n_images):
    return np.bincount(labels, weights=values, minlength=n_images) / np.bincount(labels, minlength=n_images)


def boot_indices(n_images, seed=SEED, n_boot=N_BOOT):
    return np.random.default_rng(seed).integers(0, n_images, size=(n_boot, n_images))


def ci(cluster_values, boot):
    return np.quantile(cluster_values[boot].mean(1), [.025, .975]).tolist()


def delta(hits_a, hits_b, labels, boot):
    """Paired change hits_a - hits_b with an image-cluster bootstrap CI."""
    d = per_image(hits_a - hits_b, labels, boot.shape[1])
    return float(d.mean()), ci(d, boot), d


def centering_absorption(I_base, T_base, conditions, labels, boot):
    """conditions: {name: (I_c, T_c)}. Images may be shared with the base."""
    base_raw = caption_hits(I_base, T_base, labels)
    base_cen = caption_hits(center(I_base), center(T_base), labels)
    rows = {}
    for name, (Ic, Tc) in conditions.items():
        raw = caption_hits(Ic, Tc, labels)
        cen = caption_hits(center(Ic), center(Tc), labels)
        g_raw, ci_raw, d_raw = delta(raw, base_raw, labels, boot)
        g_cen, ci_cen, d_cen = delta(cen, base_cen, labels, boot)
        diff = d_raw - d_cen
        rows[name] = {
            "R1_raw": float(raw.mean()), "R1_centered": float(cen.mean()),
            "gain_raw": g_raw, "gain_raw_ci95": ci_raw,
            "gain_centered": g_cen, "gain_centered_ci95": ci_cen,
            "gain_removed_by_centering": float(diff.mean()), "gain_removed_ci95": ci(diff, boot),
            "absorbed_fraction": float(1 - g_cen / g_raw) if abs(g_raw) >= MIN_GAIN else None,
        }
    return {"base_R1_raw": float(base_raw.mean()), "base_R1_centered": float(base_cen.mean()), "rows": rows}


def sweep_rows(I, T, S, labels, boot):
    g = I.mean(0) - T.mean(0)
    norm = np.linalg.norm(g)
    gh = g / norm
    matched = (I[labels] * T).sum(1)
    base_hits = caption_hits(I, T, labels)
    rows = {}
    for name, Tc in S.items():
        if name == "base":
            continue
        dR, dR_ci, _ = delta(caption_hits(I, Tc, labels), base_hits, labels, boot)
        rows[name] = {
            "projected_gap_closed": float((Tc - T).mean(0) @ gh / norm),
            "actual_gap_norm": float(np.linalg.norm(I.mean(0) - Tc.mean(0))),
            "actual_gap_change": float(np.linalg.norm(I.mean(0) - Tc.mean(0)) / norm - 1),
            "d_matched_cos": float(((I[labels] * Tc).sum(1) - matched).mean()),
            "R1": float(caption_hits(I, Tc, labels).mean()),
            "dR1": dR, "dR1_ci95": dR_ci,
        }
    return {"base_gap_norm": float(norm), "base_R1": float(base_hits.mean()), "rows": rows}


def residualize(y, x):
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def sweep_regression(rows):
    names = sorted(rows)
    closed = np.array([rows[c]["projected_gap_closed"] for c in names])
    dR = np.array([rows[c]["dR1"] for c in names])
    dcos = np.array([rows[c]["d_matched_cos"] for c in names])
    rho, p_rho = spearmanr(closed, dR)
    r, p_r = pearsonr(closed, dR)
    pr, p_pr = pearsonr(residualize(closed, dcos), residualize(dR, dcos))
    rc, p_rc = pearsonr(dcos, dR)
    return {"n_conditions": len(names),
            "spearman_closed_vs_dR1": [float(rho), float(p_rho)],
            "pearson_closed_vs_dR1": [float(r), float(p_r)],
            "pearson_dcos_vs_dR1": [float(rc), float(p_rc)],
            "partial_pearson_closed_vs_dR1_given_dcos": [float(pr), float(p_pr)],
            "note": "Conditions are not independent samples; p-values are descriptive."}


def gap_diagnostics(I, T, labels):
    """Mechanism of the text-side gap shift for text-to-image retrieval."""
    g = I.mean(0) - T.mean(0)
    gh = g / np.linalg.norm(g)
    S = T @ I.T
    n = len(I)
    correct = S[np.arange(len(T)), labels]
    S_wrong = S.copy()
    S_wrong[np.arange(len(T)), labels] = -np.inf
    wrong = S_wrong.argmax(1)
    margin = correct - S_wrong.max(1)
    prior = I @ g                                   # b_i: image-level prior added by alpha=1
    db = prior[labels] - prior[wrong]               # prior advantage of correct over strongest wrong image
    fail, ok = margin <= 0, margin > 0
    hubs = np.bincount(S.argmax(1), minlength=n) - np.bincount(labels, minlength=n)
    var_share = lambda X: float(((X - X.mean(0)) @ gh).var() / (X - X.mean(0)).var(0).sum())
    alphas = [-1, -.5, 0, .5, 1, 1.5, 2]
    return {
        "prior_std": float(prior.std()),
        "margin_abs_median": float(np.median(np.abs(margin))),
        "failures": int(fail.sum()),
        "frac_failures_prior_favours_correct": float((db[fail] > 0).mean()),
        "frac_successes_prior_favours_wrong": float((db[ok] < 0).mean()),
        "spearman_prior_vs_hubness": float(spearmanr(prior, hubs)[0]),
        "text_variance_share_along_gap": var_share(T),
        "image_variance_share_along_gap": var_share(I),
        "uniform_share": 1 / I.shape[1],
        "R1_t2i_by_alpha_prior_form": {str(a): float(((S + a * prior).argmax(1) == labels).mean()) for a in alphas},
    }


def analyze_model(key, res=RES, data_dir=DATA):
    labels = load_labels(data_dir)
    emb = np.load(res / "emb" / f"{key}.npz")
    I, T = emb["img"], emb["orig"]
    boot = boot_indices(len(I))
    S = dict(np.load(res / "sweep" / f"{key}.npz"))
    T_sweep = S["base"]
    out = {"sweep": sweep_rows(I, T_sweep, S, labels, boot)}
    out["sweep_regression"] = sweep_regression(out["sweep"]["rows"])
    out["sweep_centering"] = centering_absorption(
        I, T_sweep, {c: (I, Tc) for c, Tc in S.items() if c != "base"}, labels, boot)
    F = dict(np.load(res / "followup" / f"{key}.npz"))
    conds = [k.split("__", 1)[1] for k in F if k.startswith("text__") and k != "text__base"
             and f"image__{k.split('__', 1)[1]}" in F]
    Ib, Tb = F["image__base"], F["text__base"]
    out["followup_text_centering"] = centering_absorption(Ib, Tb, {c: (Ib, F[f"text__{c}"]) for c in conds}, labels, boot)
    out["followup_both_centering"] = centering_absorption(
        Ib, Tb, {c: (F[f"image__{c}"], F[f"text__{c}"]) for c in conds}, labels, boot)
    out["gap_diagnostics"] = gap_diagnostics(I, T, labels)
    return out


def main():
    out = {}
    for key in tqdm(MODELS, desc=f"paper analyses ({DATASET})"):
        if not (RES / "sweep" / f"{key}.npz").exists():
            continue
        out[key] = analyze_model(key)
        s = out[key]
        reg = s["sweep_regression"]
        print(f"\n=== {DATASET} / {key} ===")
        print(f"sweep: n={reg['n_conditions']} spearman(closed,dR1)={reg['spearman_closed_vs_dR1'][0]:+.2f} "
              f"partial|dcos={reg['partial_pearson_closed_vs_dR1_given_dcos'][0]:+.2f}")
        for block in ("followup_text_centering", "followup_both_centering"):
            for c, r in s[block]["rows"].items():
                print(f"{block:24s} {c:18s} gain raw {r['gain_raw']*100:+5.1f}pp  centered {r['gain_centered']*100:+5.1f}pp  "
                      f"absorbed {r['absorbed_fraction'] if r['absorbed_fraction'] is None else round(r['absorbed_fraction'], 2)}")
        d = s["gap_diagnostics"]
        print(f"prior favours correct on {d['frac_failures_prior_favours_correct']:.0%} of {d['failures']} failures; "
              f"favours wrong on {d['frac_successes_prior_favours_wrong']:.0%} of successes; "
              f"text var share along gap {d['text_variance_share_along_gap']:.3f}")
    (RES / "paper_analysis.json").write_text(json.dumps(out, indent=1))
    print(RES / "paper_analysis.json")


if __name__ == "__main__":
    main()
