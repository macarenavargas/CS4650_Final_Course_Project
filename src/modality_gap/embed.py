"""Embed images and every caption variant with local open multimodal embedders (no API calls).

Self-contained wrappers and pinned revisions are defined in models.py.
Output: results/emb/<key>.npz with img (N_img, d), and one (N_cap, d) array per variant; all L2-normalized.
Usage: uv run modality-gap embed --dataset flickr [model_key ...]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .common import DATA, IMAGES, RES, ROOT  # noqa: E402
from .models import KINDS, MODELS, select_models


VARIANTS = ["orig", "half", "plus_cap", "plus_offtopic", "lower", "template", "query", "mismatch"]


def main():
    keys = select_models(sys.argv[1:])
    data = json.loads((DATA / "items.json").read_text())
    paths = [str(IMAGES / f"{i}.jpg") for i in data["images"]]
    out_dir = RES / "emb"
    out_dir.mkdir(parents=True, exist_ok=True)
    for key in keys:
        out = out_dir / f"{key}.npz"
        if out.exists():
            print("skip", key)
            continue
        t0 = time.time()
        m = MODELS[key]
        enc = KINDS[m["kind"]](m)
        arrs = {"img": np.asarray(enc.images(paths), dtype=np.float32)}
        print(f"{key}: images {arrs['img'].shape} in {time.time() - t0:.0f}s", flush=True)
        for v in tqdm(VARIANTS, desc=f"{key} caption variants"):
            arrs[v] = np.asarray(enc.texts([it[v] for it in data["items"]]), dtype=np.float32)
            tqdm.write(f"  {v} done ({time.time() - t0:.0f}s)")
        np.savez(out, **arrs)
        del enc


if __name__ == "__main__":
    main()
