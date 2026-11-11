"""Checkpointed local follow-ups. One model per process to isolate Jina's patch.

Usage: GAP_DATA=coco python scripts/s5_followup.py MODEL [--smoke]
Outputs are separate from the original pilot. Both datasets use all 400 images
and 2000 captions. Dual encoders get words in the input, never a fictitious slot.
"""
import argparse
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

from common import DATA, IMAGES, RES, ROOT
from wrappers import LOCAL_KINDS, LOCAL_MODELS

PAIRS = {
    "find_image": "Find an image that matches this description.",
    "find_passage": "Find a passage that matches this description.",
    "retrieve_image": "Retrieve a relevant image for this input.",
    "retrieve_passage": "Retrieve a relevant passage for this input.",
    "represent_image": "Represent this input for retrieving an image.",
    "represent_passage": "Represent this input for retrieving a passage.",
    "nonsense": "Zorp quindle vasht meeble trov.",
}


def original_module():
    spec = importlib.util.spec_from_file_location("pilot_embed", ROOT / "scripts/s1_embed.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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
    ap.add_argument("model")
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
    if key in LOCAL_MODELS:
        m = LOCAL_MODELS[key]
        kind = m["kind"]
    else:
        mod = original_module()
        m = mod.MODELS[key]
        kind = m["kind"]
    assert kind != "gemini", "No API calls in this follow-up"
    # Images only receive mechanisms supported by the wrappers/model docs.
    if kind in ("qwen3vl", "gme", "dual"):
        conditions = {"base": None, **PAIRS}
    elif kind == "embeddinggemma":
        conditions = {"base": "title: none | text: ", "query": "task: search result | query: ",
                      "nonsense": "task: zorp quindle vasht | query: "}
    elif kind == "jina_v5":
        conditions = {"base": "Document: ", "query": "Query: "}
    else:
        raise ValueError(kind)
    config = {"model": m, "conditions": conditions, "images": images,
              "items_sha256": hashlib.sha256((DATA / "items.json").read_bytes()).hexdigest(),
              "dual_prefix": kind == "dual", "n_captions": len(items)}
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
    enc = LOCAL_KINDS[kind](m) if key in LOCAL_MODELS else mod.KINDS[kind](m)
    import torch
    import transformers
    versions = {"torch": torch.__version__, "transformers": transformers.__version__}
    meta_path.write_text(json.dumps({"config": config, "versions": versions}, indent=2))
    for c in todo:
        prompt = conditions[c]
        for side in ("text", "image"):
            name = f"{side}__{c}"
            if name in E:
                continue
            if kind == "dual":
                # No instruction input for images. Their baseline is held fixed.
                v = enc.texts([(prompt + " " if prompt else "") + t for t in ts]) if side == "text" else (
                    E["image__base"] if "image__base" in E else enc.images(paths))
            elif kind == "gme":
                v = enc.texts(ts, prompt=prompt) if side == "text" else enc.images(paths, prompt=prompt)
            else:
                if kind == "qwen3vl":
                    inputs = [{"text": t} for t in ts] if side == "text" else [{"image": p} for p in paths]
                    kw = {"prompt": prompt} if prompt else {}
                elif kind == "embeddinggemma":
                    if side == "text":
                        inputs, kw = ts, {"prompt": prompt}
                    else:
                        from PIL import Image
                        inputs = [Image.open(p).convert("RGB") for p in paths]
                        kw = {}  # Model docs specify raw images, no text prompt.
                        if c != "base":
                            E[name] = E["image__base"]
                            continue
                else:
                    inputs = ts if side == "text" else paths
                    kw = {"prompt": prompt, "task": "retrieval"}
                v = enc.m.encode(inputs, batch_size=m["batch_size"], normalize_embeddings=True, **kw)
            v = np.asarray(v, dtype=np.float32)
            assert len(v) == (len(ts) if side == "text" else len(paths))
            assert np.isfinite(v).all()
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            E[name] = v
            tmp = p.with_suffix(".tmp.npz")
            np.savez(tmp, **E)
            tmp.replace(p)
            print(key, name, v.shape, f"{time.time()-t0:.0f}s", flush=True)
        # Persist reused image arrays too.
        np.savez(p, **E)
    print(key, "ALL_DONE", flush=True)
    if a.smoke:
        validate_smoke(E, images, items)


if __name__ == "__main__":
    main()
