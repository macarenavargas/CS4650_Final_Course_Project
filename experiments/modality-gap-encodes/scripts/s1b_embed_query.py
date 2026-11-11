"""Add a QUERY-mode embedding of the original captions ("orig_query") to each results/emb/<key>.npz.

Document mode (s1_embed.py) follows each model's documented document/corpus convention. Query mode follows
each model's documented query convention (checked 2026-11-09):
  qwen3_vl_embedding_2b : custom instruction via prompt= (card: task-specific instructions give +1-5%)
  jina_v5_omni_small    : encode_query() with the retrieval adapter (card: role applies to every modality)
  embeddinggemma_2      : prompt_name="SearchQuery" -> "task: search result | query: {text}" (text only)
  gemini_embedding_2    : "task: search result | query: {text}" in the text (docs: no task_type for this
                          model; task goes in the prompt). ~40 API calls, user-approved.
Images keep their document-mode embedding. Run after s1_embed.py has written the model's npz.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, RES, ROOT  # noqa: E402
import importlib.util  # noqa: E402

# Both experiments have a file named s1_embed.py; load this experiment's under another module name.
# (It inserts the GeoRC scripts dir on sys.path and imports KINDS from GeoRC's s1_embed.)
_spec = importlib.util.spec_from_file_location("gap_s1_embed", ROOT / "scripts" / "s1_embed.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
KINDS, MODELS, jina_last = _mod.KINDS, _mod.MODELS, _mod.jina_last

QWEN_INSTR = "Find an image that matches this description."


def encode_query(key, enc, ts):
    if key == "qwen3_vl_embedding_2b":
        # prompt= fails with dict inputs; plain strings are identical to {"text": t} without a prompt (cos 1.00)
        return enc.m.encode(ts, prompt=QWEN_INSTR, batch_size=enc.bs, normalize_embeddings=True)
    if key == "jina_v5_omni_small":
        return enc.m.encode_query(ts, batch_size=enc.bs, normalize_embeddings=True)
    if key == "embeddinggemma_2":
        return enc.m.encode(ts, prompt_name="SearchQuery", batch_size=enc.bs, normalize_embeddings=True)
    if key == "gemini_embedding_2":
        return enc.texts([f"task: search result | query: {t}" for t in ts])
    raise KeyError(key)


def main():
    keys = jina_last(sys.argv[1:] or list(MODELS))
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
