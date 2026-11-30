"""2-D geometry views of the modality gap from cached embeddings; no model is loaded.

1. Joint PCA of images + base captions: variance share of the top components and
   |cos(PC_k, g)|, plus 2-D scores for plotting.
2. Gap-aligned plane for the instruction sweep, in gap units: x = position along g
   (caption centroid 0, image centroid 1); y = main off-gap direction of the
   instruction shifts (top singular vector of the shifts with their g component
   removed). In-text controls are excluded.

Output: <RES>/geometry.json
"""
import json

import numpy as np
from tqdm import tqdm

from .common import DATASET, RES
from .models import MODELS


def joint_pca(I, T, k=4):
    X = np.vstack([I, T])
    Xc = X - X.mean(0)
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    explained = s ** 2 / (s ** 2).sum()
    g = I.mean(0) - T.mean(0)
    return {"explained": explained[:k].tolist(),
            "abs_cos_pc_gap": (np.abs(Vt[:k] @ g) / np.linalg.norm(g)).tolist(),
            "gap_norm": float(np.linalg.norm(g)),
            "n_images": len(I),
            "scores": np.round(Xc @ Vt[:2].T, 5).tolist()}   # rows: images, then captions


def gap_plane(I, T, conditions, groups):
    """conditions: {name: caption embeddings under that instruction}; T = base captions."""
    mu_T = T.mean(0)
    g = I.mean(0) - mu_T
    gh = g / np.linalg.norm(g)
    names = [c for c in conditions if c != "base" and groups[c] != "intext"]
    D = np.array([conditions[c].mean(0) - mu_T for c in names])
    R = D - np.outer(D @ gh, gh)
    _, s, Vt = np.linalg.svd(R, full_matrices=False)
    v = Vt[0] if Vt[0] @ R.sum(0) >= 0 else -Vt[0]
    x, y = D @ g / (g @ g), D @ v / np.linalg.norm(g)
    return {"points": {c: {"x": float(a), "y": float(b), "group": groups[c]} for c, a, b in zip(names, x, y)},
            "off_gap_energy_captured": float(s[0] ** 2 / (s ** 2).sum())}


def main():
    groups_all = json.loads((RES / "sweep" / "conditions.json").read_text())
    out = {}
    for key in tqdm(MODELS, desc=f"geometry ({DATASET})"):
        emb = np.load(RES / "emb" / f"{key}.npz")
        sweep = dict(np.load(RES / "sweep" / f"{key}.npz"))
        groups = {c: v[0] for c, v in groups_all[key].items()}
        out[key] = {"pca": joint_pca(emb["img"], emb["orig"]),
                    "gap_plane": gap_plane(emb["img"], sweep["base"], sweep, groups)}
        p = out[key]["pca"]
        tqdm.write(f"{key}: PC1 {p['explained'][0]:.3f} |cos(PC1,g)| {p['abs_cos_pc_gap'][0]:.2f}; "
                   f"off-gap axis captures {out[key]['gap_plane']['off_gap_energy_captured']:.0%}")
    (RES / "geometry.json").write_text(json.dumps(out))
    print(RES / "geometry.json")


if __name__ == "__main__":
    main()
