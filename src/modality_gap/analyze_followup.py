"""Analyze completed conditions only; usable while the checkpointed run proceeds."""
import json
from .models import MODELS

import numpy as np
from .common import DATA, RES


def retrieval(I, T, labels):
    S = T @ I.T
    return {"R1_t2i": float((S.argmax(1) == labels).mean()),
            "R1_i2t": float((labels[S.argmax(0)] == np.arange(len(I))).mean())}


def main():
    d = json.loads((DATA / "items.json").read_text())
    index = {im: i for i, im in enumerate(d["images"])}
    labels = np.array([index[it["img"]] for it in d["items"]])
    out = {}
    for p in sorted((RES / "followup").glob("*.npz")):
        if p.stem not in MODELS:
            continue
        E = dict(np.load(p))
        if not {"text__base", "image__base"} <= E.keys():
            continue
        I, T = E["image__base"], E["text__base"]
        g = I.mean(0)-T.mean(0)
        norm = np.linalg.norm(g)
        gh = g/norm
        ref = RES / "emb" / p.name
        base_agreement = None
        if ref.exists():
            R = np.load(ref)
            base_agreement = {"text_min_cos": float((T*R["orig"]).sum(1).min()),
                              "image_min_cos": float((I*R["img"]).sum(1).min())}
            assert min(base_agreement.values()) > .99, (p, base_agreement)
        rows = {}
        for name in E:
            side, c = name.split("__", 1)
            if side != "text" or f"image__{c}" not in E:
                continue
            Tc, Ic = E[name], E[f"image__{c}"]
            dt, di = Tc-T, Ic-I
            rows[c] = {
                "text_projected_gap_closed": float(dt.mean(0)@gh/norm),
                "image_projected_shift": float(di.mean(0)@gh/norm),
                "both_projected_gap_closed": float((dt.mean(0)-di.mean(0))@gh/norm),
                "actual_gap_norm_fixed_images": float(np.linalg.norm(I.mean(0)-Tc.mean(0))),
                "actual_gap_norm_both": float(np.linalg.norm(Ic.mean(0)-Tc.mean(0))),
                "text_shift_norm": float(np.linalg.norm(dt.mean(0))),
                "image_shift_norm": float(np.linalg.norm(di.mean(0))),
                "fixed_images": retrieval(I, Tc, labels),
                "both_instructed": retrieval(Ic, Tc, labels),
            }
        pairs = {}
        for verb in ("find", "retrieve", "represent"):
            ca, cb = f"{verb}_image", f"{verb}_passage"
            if ca not in rows or cb not in rows:
                continue
            diff = (E[f"text__{ca}"]-E[f"text__{cb}"])@gh/norm
            cluster = np.array([diff[labels == j].mean() for j in range(len(I))])
            boot = np.random.default_rng(4650).integers(0, len(I), size=(2000, len(I)))
            pairs[verb] = {"image_minus_passage_projected": float(diff.mean()),
                           "ci95_image_cluster_bootstrap": np.quantile(cluster[boot].mean(1), [.025,.975]).tolist(),
                           "R1_t2i_difference_fixed_images": rows[ca]["fixed_images"]["R1_t2i"]-rows[cb]["fixed_images"]["R1_t2i"]}
        out[p.stem] = {"base_gap_norm": float(norm), "base_agreement": base_agreement,
                       "rows": rows, "paired_wording": pairs}
        print(p.stem, "conditions", len(rows), "pairs", pairs, flush=True)
    (RES / "followup_analysis.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
