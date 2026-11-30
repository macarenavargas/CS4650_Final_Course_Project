"""Direct gap interventions, with directions estimated on disjoint images.

Two fixed image folds, seed 4650. Retrieval is within each held-out fold (200
images, 1000 captions), so these R@1 values must not be compared to the pilot's
400-image gallery. Normalize after each intervention. Orthogonal random shifts
of the same pre-normalization length are negative controls (10 fixed seeds).
This tests a geometric intervention, not the training-time origin of the gap.
"""
import json
import numpy as np
from tqdm import tqdm
from .common import DATA, RES
from .models import MODELS


def l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def hits(I, T, labels):
    S = T @ I.T
    return (S.argmax(1) == labels).astype(float), (labels[S.argmax(0)] == np.arange(len(I))).astype(float)


def main():
    d = json.loads((DATA / "items.json").read_text())
    index = {im: i for i, im in enumerate(d["images"])}
    labels = np.array([index[it["img"]] for it in d["items"]])
    n = len(index)
    perm = np.random.default_rng(4650).permutation(n)
    folds = np.array_split(perm, 2)
    sources = {p.stem: p for p in (RES / "emb").glob("*.npz")}
    sources.update({p.stem: p for p in (RES / "followup").glob("*.npz")})
    out = {"protocol": {"seed": 4650, "folds": [x.tolist() for x in folds],
                        "alphas": [-1, -.5, 0, .25, .5, 1, 1.5, 2], "random_controls": 10}, "models": {}}
    for key, p in sources.items():
        if key not in MODELS:
            continue
        E = dict(np.load(p))
        I, T = (E["img"], E["orig"]) if "img" in E else (E["image__base"], E["text__base"])
        all_rows = {}
        for fold, test in enumerate(folds):
            train = folds[1-fold]
            tr = np.isin(labels, train)
            te = np.isin(labels, test)
            local = {int(v): j for j, v in enumerate(test)}
            lab = np.array([local[int(v)] for v in labels[te]])
            g = I[train].mean(0) - T[tr].mean(0)
            gh = g / np.linalg.norm(g)
            Ii, Ti = I[test], T[te]
            rng = np.random.default_rng(4650+fold)
            directions = {"gap": g}
            for j in range(10):
                v = rng.normal(size=len(g))
                v -= (v @ gh) * gh
                directions[f"orthogonal_{j}"] = v / np.linalg.norm(v) * np.linalg.norm(g)
            for direction, v in tqdm(directions.items(), desc=f"{key} fold {fold}", leave=False):
                for alpha in out["protocol"]["alphas"]:
                    Tv = l2(Ti + alpha*v)
                    ht, hi = hits(Ii, Tv, lab)
                    # Per-image caption averages preserve caption clustering.
                    cluster = np.array([ht[lab == j].mean() for j in range(len(test))])
                    row = all_rows.setdefault(f"{direction}:{alpha}", {"t": [], "i": [], "closed": []})
                    row["t"].extend(cluster.tolist())
                    row["i"].extend(hi.tolist())
                    row["closed"].append(float(((Tv-Ti).mean(0) @ gh)/np.linalg.norm(g)))
            print(key, "fold", fold, "done", flush=True)
        baseline = np.array(all_rows["gap:0"]["t"])
        boot = np.random.default_rng(4650).integers(0, n, size=(2000, n))
        rows = {}
        for name, r in all_rows.items():
            delta = np.array(r["t"])-baseline
            ci = np.quantile(delta[boot].mean(1), [.025, .975])
            rows[name] = {"R1_t2i": float(np.mean(r["t"])), "R1_i2t": float(np.mean(r["i"])),
                          "delta_t2i": float(delta.mean()), "delta_t2i_ci95": ci.tolist(),
                          "projected_gap_closed": float(np.mean(r["closed"]))}
        out["models"][key] = rows
        print(key, "baseline", rows["gap:0"]["R1_t2i"], "alpha=1", rows["gap:1"], flush=True)
        (RES / "intervention.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
