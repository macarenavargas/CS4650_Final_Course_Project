"""Analyze the instruction sweep (sweep.py). Per model and condition, relative to document mode ("base"):
  gap_closed   mean shift along g_hat as a fraction of the doc-mode image-text gap (+ = toward images)
  along_share  mean |shift . g_hat| / |shift| per caption
  shift_norm   norm of the mean shift vector
  d_cos        change in matched image-caption cosine
  R1           text->image R@1 against the fixed document-mode images
Shared direction: cosine between conditions' mean shift vectors (excluding base); summarized within/between groups.
Output: printed tables + <RES>/sweep_analysis.json
"""
import json
import sys
from itertools import combinations
from pathlib import Path

from .models import MODELS

import numpy as np

from .common import DATA, DATASET, RES  # noqa: E402

data = json.loads((DATA / "items.json").read_text())
img_index = {c: i for i, c in enumerate(data["images"])}
cap_img = np.array([img_index[it["img"]] for it in data["items"]])
conds = json.loads((RES / "sweep" / "conditions.json").read_text())


def r1(I, T):
    return float(((T @ I.T).argmax(1) == cap_img).mean())


out = {}
for f in sorted((RES / "sweep").glob("*.npz")):
    if f.stem not in MODELS:
        continue
    key = f.stem
    S = dict(np.load(f))
    I = np.load(RES / "emb" / f"{key}.npz")["img"]
    T = S["base"]
    g = I.mean(0) - T.mean(0)
    gh = g / np.linalg.norm(g)
    gap_len = float(g @ gh)
    Ic = I[cap_img]
    m_cos = (Ic * T).sum(1)
    print(f"\n=== {DATASET} / {key} ===  |gap| {np.linalg.norm(g):.3f}  base R@1 {r1(I, T):.3f}")
    print(f"{'condition':22s} {'group':8s} {'closed':>8s} {'along':>6s} {'|shift|':>8s} {'d_cos':>7s} {'R@1':>6s}  cos(shift,g)")
    rows, shifts = {}, {}
    for c, (grp, slot, pre) in conds[key].items():
        if c not in S:
            continue
        Tc = S[c]
        d = Tc - T
        dp = d @ gh
        ms = d.mean(0)
        shifts[c] = ms
        nrm = np.linalg.norm(d, axis=1)
        rows[c] = {"group": grp, "gap_closed": float(dp.mean() / gap_len),
                   "along_share": float(np.mean(np.abs(dp) / np.maximum(nrm, 1e-9))) if c != "base" else 0.0,
                   "shift_norm": float(np.linalg.norm(ms)), "d_cos": float(((Ic * Tc).sum(1) - m_cos).mean()),
                   "R1": r1(I, Tc),
                   "cos_shift_g": float(ms @ gh / max(np.linalg.norm(ms), 1e-9)) if c != "base" else 0.0}
        r = rows[c]
        print(f"{c:22s} {grp:8s} {r['gap_closed']:+8.1%} {r['along_share']:6.2f} {r['shift_norm']:8.3f} "
              f"{r['d_cos']:+7.3f} {r['R1']:6.3f}  {r['cos_shift_g']:+.2f}")
    # shared direction among instruction-slot conditions
    names = [c for c in shifts if c != "base"]
    U = np.array([shifts[c] / np.linalg.norm(shifts[c]) for c in names])
    C = U @ U.T
    grp = {c: rows[c]["group"] for c in names}
    within, between = [], []
    for a, b in combinations(range(len(names)), 2):
        (within if grp[names[a]] == grp[names[b]] else between).append(C[a, b])
    slot_names = [c for c in names if grp[c] != "intext"]
    Us = np.array([shifts[c] / np.linalg.norm(shifts[c]) for c in slot_names])
    # top principal direction of the (unnormalized) slot shifts: how much of their variance is one direction?
    M = np.array([shifts[c] for c in slot_names])
    sv = np.linalg.svd(M, compute_uv=False)
    pc1 = float(sv[0] ** 2 / (sv ** 2).sum())
    mean_pair = float(np.mean((Us @ Us.T)[np.triu_indices(len(slot_names), 1)]))
    print(f"mean shift-direction cosine among instruction-slot conditions: {mean_pair:+.2f}; "
          f"PC1 explains {pc1:.0%} of their shift energy")
    print(f"pairwise cos within group {np.mean(within):+.2f}, between groups {np.mean(between):+.2f}")
    # in-slot vs in-text with the same words
    pairs = [(a, b) for a, b in [("img_find", "intext_img_find"), ("txt_websearch", "intext_websearch"),
                                 ("classify_topic", "intext_classify"), ("nonsense", "intext_nonsense"),
                                 ("search_result", "intext_search_result"), ("retrieval_query", "intext_query"),
                                 ("query_nonsense", "intext_nonsense")] if a in rows and b in rows]
    for a, b in pairs:
        print(f"  slot {a:16s} {rows[a]['gap_closed']:+6.1%}   vs  in-text {b:22s} {rows[b]['gap_closed']:+6.1%}")
    out[key] = {"rows": rows, "shift_cos": {"names": names, "matrix": C.round(3).tolist()},
                "mean_pair_cos_slot": mean_pair, "pc1_share_slot": pc1,
                "within_group_cos": float(np.mean(within)), "between_group_cos": float(np.mean(between))}
(RES / "sweep_analysis.json").write_text(json.dumps(out, indent=1))
