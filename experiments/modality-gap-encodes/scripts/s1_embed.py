"""Embed images and every caption variant with local open multimodal embedders (no API calls).

Reuses the model wrappers from ../georc-hallucination-distance/scripts/s1_embed.py (same pinned revisions).
Output: results/emb/<key>.npz with img (N_img, d), and one (N_cap, d) array per variant; all L2-normalized.
Usage: [GAP_DATA=flickr] uv run --project ../georc-hallucination-distance python scripts/s1_embed.py [model_key ...]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from common import DATA, IMAGES, RES, ROOT  # noqa: E402
sys.path.insert(0, str(ROOT.parent / "georc-hallucination-distance" / "scripts"))
from s1_embed import KINDS  # noqa: E402

MODELS = {
    # API model (user-approved spend). ~360 calls (50 texts / 10 images per call); cached per item, resumable.
    "gemini_embedding_2": {"kind": "gemini", "key": "gemini_embedding_2", "name": "gemini-embedding-2", "batch_size": 50},
    "embeddinggemma_2": {"kind": "embeddinggemma", "name": "google/embeddinggemma-2",
                         "revision": "f9972ac22e696a105c482202646979e33e4b5a1e", "batch_size": 8},
    "qwen3_vl_embedding_2b": {"kind": "qwen3vl", "name": "Qwen/Qwen3-VL-Embedding-2B", "revision": "9f2f7e71", "batch_size": 4},
    "jina_v5_omni_small": {"kind": "jina_v5", "name": "jinaai/jina-embeddings-v5-omni-small",
                           "revision": "950200abde3a3bcf3d5bdfe5d28fb5bb5e7dfbb0", "batch_size": 8},
}
def jina_last(keys):
    """Jina v5's remote code monkeypatches SentenceTransformer.encode process-wide (for non-string inputs), which
    breaks image encoding of any model loaded after it in the same process. Load Jina last (or run one model per
    process)."""
    return sorted(keys, key=lambda k: k == "jina_v5_omni_small")


VARIANTS = ["orig", "half", "plus_cap", "plus_offtopic", "lower", "template", "query", "mismatch"]


def main():
    keys = jina_last(sys.argv[1:] or list(MODELS))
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
        for v in VARIANTS:
            arrs[v] = np.asarray(enc.texts([it[v] for it in data["items"]]), dtype=np.float32)
            print(f"  {v} done ({time.time() - t0:.0f}s)", flush=True)
        np.savez(out, **arrs)
        del enc


if __name__ == "__main__":
    main()
