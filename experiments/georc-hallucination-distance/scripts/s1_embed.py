"""Embed every scene image and every chain text with one model; cache to results/emb/<key>.npz.

Usage: uv run python s1_embed.py <model_key> [--limit N]

Prompting is fixed per model and identical across conditions (expert/paraphrased/hallucinated),
so it cannot create a difference between them:
  gemini_embedding_2   : no task type; image bytes and text passed as separate Content items
  embeddinggemma_2     : text with prompt_name="Document" (title: none); image raw (no prefix, per model card)
  qwen3_vl_embedding_2b: default instruction "Represent the user's input." for both modalities
  jina_v5_omni_small   : encode_document() for both modalities
All vectors are L2-normalized before saving.
"""
import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
EMB = ROOT / "results" / "emb"


def subset_games(n_games):
    """Seeded random subset of games; also includes games of their control (same/diff-country) scenes."""
    import random
    scenes = [json.loads(l) for l in open(ROOT / "data" / "scenes.jsonl")]
    games = sorted({s["game"] for s in scenes})
    return set(random.Random(CFG["seed"]).sample(games, n_games))


def load_items(limit=None, n_games=None):
    scenes = [json.loads(l) for l in open(ROOT / "data" / "scenes.jsonl")]
    control_only = []
    if n_games:
        keep = subset_games(n_games)
        by = {s["scene_id"]: s for s in scenes}
        main = [s for s in scenes if s["game"] in keep]
        ids = {s["scene_id"] for s in main}
        # control chains are other scenes' PRIMARY expert chains: embed only those texts
        ctrl = {s[k] for s in main for k in ("same_country_src", "diff_country_src") if s[k]} - ids
        scenes, control_only = main, [by[x] for x in sorted(ctrl)]
    if limit:
        scenes = scenes[:limit]
    images = [(s["scene_id"], str(ROOT / s["image"])) for s in scenes]
    texts = []
    for s in scenes:
        for k, t in s["expert"].items():
            texts.append((f"{s['scene_id']}|expert{k}", t))
        texts.append((f"{s['scene_id']}|paraphrased", s["paraphrased"]))
        texts.append((f"{s['scene_id']}|hallucinated", s["hallucinated"]))
        texts.append((f"{s['scene_id']}|hallucinated_trunc", s["hallucinated_trunc"]))
    for s in control_only:
        k = str(s["expert_primary_k"])
        texts.append((f"{s['scene_id']}|expert{k}", s["expert"][k]))
    return images, texts


def l2(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ model wrappers
class Gemini:
    def __init__(self, m):
        from google import genai
        if "GEMINI_API_KEY" not in os.environ:
            for ln in (ROOT / ".env").read_text().splitlines():
                k, _, v = ln.partition("=")
                os.environ.setdefault(k.strip(), v.strip())
        self.client, self.name, self.bs = genai.Client(), m["name"], m["batch_size"]
        # Persistent per-item cache keyed by content hash, so quota errors never lose progress.
        self.cache_path = EMB / f"{m['key']}_cache.jsonl"
        self.cache = {}
        if self.cache_path.exists():
            for ln in open(self.cache_path):
                r = json.loads(ln)
                self.cache[r["h"]] = r["v"]
        print(f"gemini cache: {len(self.cache)} items", flush=True)

    @staticmethod
    def _hash(kind, payload: bytes):
        import hashlib
        return kind + ":" + hashlib.sha256(payload).hexdigest()

    def _call(self, contents):
        from google.genai import errors
        for attempt in range(8):
            try:
                r = self.client.models.embed_content(model=self.name, contents=contents)
                assert len(r.embeddings) == len(contents)
                return [e.values for e in r.embeddings]
            except errors.APIError as e:
                msg = str(e)
                if getattr(e, "code", None) == 429 and "per day" in msg.lower():
                    raise SystemExit(f"Daily Gemini quota exhausted; {len(self.cache)} items cached. "
                                     "Rerun after the quota resets to continue.")
                if getattr(e, "code", None) in (429, 500, 503) and attempt < 7:
                    time.sleep(min(60, 2 ** attempt * 2))
                    continue
                raise

    def _embed(self, keys, make_content, bs):
        todo = [i for i, k in enumerate(keys) if k not in self.cache]
        with open(self.cache_path, "a") as f:
            for s in range(0, len(todo), bs):
                idx = todo[s:s + bs]
                vecs = self._call([make_content(i) for i in idx])
                for i, v in zip(idx, vecs):
                    self.cache[keys[i]] = v
                    f.write(json.dumps({"h": keys[i], "v": v}) + "\n")
                f.flush()
                print(f"  embedded {s + len(idx)}/{len(todo)} new items", flush=True)
        return [self.cache[k] for k in keys]

    def images(self, paths):
        from google.genai import types
        data = [Path(p).read_bytes() for p in paths]
        keys = [self._hash("img", d) for d in data]
        return self._embed(keys, lambda i: types.Content(parts=[types.Part.from_bytes(
            data=data[i], mime_type="image/jpeg")]), 10)

    def texts(self, ts):
        from google.genai import types
        keys = [self._hash("txt", t.encode()) for t in ts]
        return self._embed(keys, lambda i: types.Content(parts=[types.Part(text=ts[i])]), self.bs)


class EmbeddingGemma2:
    def __init__(self, m):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(m["name"], revision=m["revision"], device=device(),
                                     config_kwargs={"audio_config": None})
        self.bs = m["batch_size"]

    def images(self, paths):
        from PIL import Image
        return self.m.encode([Image.open(p) for p in paths], batch_size=self.bs, normalize_embeddings=True)

    def texts(self, ts):
        return self.m.encode(ts, prompt_name="Document", batch_size=self.bs, normalize_embeddings=True)


class Qwen3VL:
    def __init__(self, m):
        import torch
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(m["name"], revision=m["revision"], device=device(),
                                     model_kwargs={"torch_dtype": torch.bfloat16})
        self.bs = m["batch_size"]

    def images(self, paths):
        return self.m.encode([{"image": p} for p in paths], batch_size=self.bs, normalize_embeddings=True)

    def texts(self, ts):
        return self.m.encode([{"text": t} for t in ts], batch_size=self.bs, normalize_embeddings=True)


class JinaV5:
    def __init__(self, m):
        import torch
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(m["name"], revision=m["revision"], device=device(), trust_remote_code=True,
                                     model_kwargs={"modality": "vision", "torch_dtype": torch.bfloat16,
                                                   "default_task": "retrieval"})
        self.bs = m["batch_size"]

    def images(self, paths):
        return self.m.encode_document(paths, batch_size=self.bs, normalize_embeddings=True)

    def texts(self, ts):
        return self.m.encode_document(ts, batch_size=self.bs, normalize_embeddings=True)


KINDS = {"gemini": Gemini, "embeddinggemma": EmbeddingGemma2, "qwen3vl": Qwen3VL, "jina_v5": JinaV5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-games", type=int, default=None, help="seeded random subset of games (+ their controls)")
    a = ap.parse_args()
    m = next(x for x in CFG["models"] if x["key"] == a.model)
    images, texts = load_items(a.limit, a.n_games)
    EMB.mkdir(parents=True, exist_ok=True)
    suffix = (f"_limit{a.limit}" if a.limit else "") + (f"_games{a.n_games}" if a.n_games else "")
    out = EMB / f"{a.model}{suffix}.npz"
    t0 = time.time()
    enc = KINDS[m["kind"]](m)
    t_load = time.time() - t0
    t1 = time.time()
    iv = l2(enc.images([p for _, p in images]))
    t_img = time.time() - t1
    t2 = time.time()
    tv = l2(enc.texts([t for _, t in texts]))
    t_txt = time.time() - t2
    np.savez(out, image_ids=np.array([i for i, _ in images]), image_vecs=iv,
             text_ids=np.array([i for i, _ in texts]), text_vecs=tv)
    meta = {"model": m, "n_images": len(images), "n_texts": len(texts), "dim": int(iv.shape[1]),
            "seconds": {"load": round(t_load, 1), "images": round(t_img, 1), "texts": round(t_txt, 1)},
            "python": platform.python_version()}
    try:
        import torch, transformers, sentence_transformers
        meta["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__,
                            "sentence_transformers": sentence_transformers.__version__}
        if torch.backends.mps.is_available():
            meta["mps_driver_alloc_gib"] = round(torch.mps.driver_allocated_memory() / 2**30, 2)
    except Exception:
        pass
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
