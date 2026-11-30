"""Checkpointed local follow-ups. Each model is loaded in its own process.

Usage: uv run modality-gap followup MODEL --dataset coco [--smoke]
Outputs are separate from the original pilot. Both datasets use all 400 images
and 2000 captions. Only Qwen3-VL and EmbeddingGemma are included.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .common import DATA, IMAGES, RES, ROOT
from .models import KINDS, MODELS

PAIRS = {
    "find_image": "Find an image that matches this description.",
    "find_passage": "Find a passage that matches this description.",
    "retrieve_image": "Retrieve a relevant image for this input.",
    "retrieve_passage": "Retrieve a relevant passage for this input.",
    "represent_image": "Represent this input for retrieving an image.",
    "represent_passage": "Represent this input for retrieving a passage.",
    "nonsense": "Zorp quindle vasht meeble trov.",
}


def validate_smoke(E, images, items):
    index = {im: j for j, im in enumerate(images)}
    labels = np.array([index[it["img"]] for it in items])
    S = E["text__base"] @ E["image__base"].T
    r1 = (S.argmax(1) == labels).mean()
    matched = S[np.arange(len(labels)), labels].mean()
    off = S[np.arange(len(images))[None, :] != labels[:, None]].mean()
    assert r1 >= .5 and matched > off, (r1, matched, off)
    print(f"SMOKE_OK R@1={r1:.3f} matched={matched:.3f} off={off:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=list(MODELS))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    key = a.model
    d = json.loads((DATA / "items.json").read_text())
    images = d["images"][:8] if a.smoke else d["images"]
    items = [it for it in d["items"] if it["img"] in set(images)]
    ts = [it["orig"] for it in items]
    paths = [str(IMAGES / f"{i}.jpg") for i in images]
    out = RES / ("followup_smoke" if a.smoke else "followup")
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{key}.npz"
    meta_path = p.with_suffix(".json")
    m = MODELS[key]
    kind = m["kind"]
    conditions = ({"base": None, **PAIRS} if kind == "qwen3vl" else
                  {"base": "title: none | text: ", "query": "task: search result | query: ",
                   "nonsense": "task: zorp quindle vasht | query: "})
    config = {"model": m, "conditions": conditions, "images": images,
              "items_sha256": hashlib.sha256((DATA / "items.json").read_bytes()).hexdigest(),
              "dual_prefix": False, "n_captions": len(items)}
    if meta_path.exists():
        assert json.loads(meta_path.read_text())["config"] == config, "Checkpoint config changed"
    E = dict(np.load(p)) if p.exists() else {}
    ref = RES / "emb" / f"{key}.npz"
    if not a.smoke and ref.exists() and not E:
        R = np.load(ref)
        E.update({"text__base": R["orig"], "image__base": R["img"]})
        np.savez(p, **E)
    todo = [c for c in conditions if any(f"{side}__{c}" not in E for side in ("text", "image"))]
    if not todo:
        if a.smoke:
            validate_smoke(E, images, items)
        print(key, "ALL_DONE (cached)", flush=True)
        return
    t0 = time.time()
    enc = KINDS[kind](m)
    import torch
    import transformers
    versions = {"torch": torch.__version__, "transformers": transformers.__version__}
    meta_path.write_text(json.dumps({"config": config, "versions": versions}, indent=2))
    for c in tqdm(todo, desc=f"{key} follow-up conditions"):
        prompt = conditions[c]
        for side in ("text", "image"):
            name = f"{side}__{c}"
            if name in E:
                continue
            if kind == "qwen3vl":
                inputs = [{"text": t} for t in ts] if side == "text" else [{"image": p} for p in paths]
                kw = {"prompt": prompt} if prompt else {}
                v = enc.m.encode(inputs, batch_size=m["batch_size"], normalize_embeddings=True, **kw)
            elif side == "text":
                v = enc.m.encode(ts, prompt=prompt, batch_size=m["batch_size"], normalize_embeddings=True)
            elif c != "base":
                E[name] = E["image__base"]
                continue
            else:
                v = enc.images(paths)
            v = np.asarray(v, dtype=np.float32)
            assert len(v) == (len(ts) if side == "text" else len(paths))
            assert np.isfinite(v).all()
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            E[name] = v
            tmp = p.with_suffix(".tmp.npz")
            np.savez(tmp, **E)
            tmp.replace(p)
            tqdm.write(f"{key} {name} {v.shape} {time.time()-t0:.0f}s")
        # Persist reused image arrays too.
        np.savez(p, **E)
    print(key, "ALL_DONE", flush=True)
    if a.smoke:
        validate_smoke(E, images, items)


if __name__ == "__main__":
    main()
