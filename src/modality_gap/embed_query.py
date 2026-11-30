"""Add a QUERY-mode embedding of the original captions ("orig_query") to each results/emb/<key>.npz.

Document mode (embed.py) follows each model's documented document/corpus convention. Query mode follows
each model's documented query convention (checked 2026-11-09):
  qwen3_vl_embedding_2b : custom instruction via prompt= (card: task-specific instructions give +1-5%)
  embeddinggemma_2: prompt_name="SearchQuery" (text only)
Images keep their document-mode embedding. Run after embed.py has written the model's npz.
"""
import json
import sys
from pathlib import Path

import numpy as np

from .common import DATA, RES, ROOT  # noqa: E402
from .models import KINDS, MODELS, select_models


QWEN_INSTR = "Find an image that matches this description."


def encode_query(key, enc, ts):
    if key == "qwen3_vl_embedding_2b":
        # prompt= fails with dict inputs; plain strings are identical to {"text": t} without a prompt (cos 1.00)
        return enc.m.encode(ts, prompt=QWEN_INSTR, batch_size=enc.bs, normalize_embeddings=True)
    if key == "embeddinggemma_2":
        return enc.m.encode(ts, prompt_name="SearchQuery", batch_size=enc.bs, normalize_embeddings=True)
    raise KeyError(key)


def main():
    keys = select_models(sys.argv[1:])
    items = json.loads((DATA / "items.json").read_text())["items"]
    for key in keys:
        p = RES / "emb" / f"{key}.npz"
        if not p.exists():
            print("no document-mode file yet:", key)
            continue
        E = dict(np.load(p))
        if "orig_query" in E:
            print("skip", key)
            continue
        enc = KINDS[MODELS[key]["kind"]](MODELS[key])
        E["orig_query"] = np.asarray(encode_query(key, enc, [it["orig"] for it in items]), dtype=np.float32)
        np.savez(p, **E)
        print("added orig_query:", key, E["orig_query"].shape, flush=True)
        del enc


if __name__ == "__main__":
    main()
