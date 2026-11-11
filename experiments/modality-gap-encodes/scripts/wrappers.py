"""Extra model wrappers for this experiment (on top of ../georc-hallucination-distance/scripts/s1_embed.py KINDS).

Interface: texts(ts, prompt=None) and images(paths, prompt=None) -> L2-normalized arrays. prompt=None means the model's
documented default / document mode. Prompting conventions (docs checked 2026-11-10):

  gme_2b  Alibaba-NLP/gme-Qwen2-VL-2B-Instruct (Qwen2-VL, free-text instruction in the system prompt).
          sentence-transformers: pass inputs as dicts {'text'|'image', 'prompt'}; "Do not pass `prompt` as the argument
          to `encode`". Without a prompt the default instruction "You are a helpful assistant." is used (corpus side and
          images). Documented text->image query instruction: "Find an image that matches the given text."
  siglip2 google/siglip2-so400m-patch14-384 (dual encoder, no instruction mechanism). Text padded to max_length=64 as
          in training (transformers SigLIP docs); tokenizer lowercases.
  clip    openai/clip-vit-large-patch14 (dual encoder, no instruction mechanism). Text max 77 tokens.
"""
import numpy as np


def _device():
    import torch
    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def _l2(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class GME:
    def __init__(self, m):
        from sentence_transformers import SentenceTransformer
        from huggingface_hub import snapshot_download
        # The pinned remote loader already supplies torch_dtype=float16. Passing
        # another dtype raises a TypeError that ST masks with its legacy loader.
        # Its custom constructor also drops tokenizer_args (including revision).
        # Loading the resolved pinned snapshot keeps every nested load pinned.
        snapshot = snapshot_download(m["name"], revision=m["revision"], local_files_only=True)
        self.m = SentenceTransformer(snapshot, device=_device(), trust_remote_code=True)
        self.bs = m["batch_size"]

    def _enc(self, inputs):
        return _l2(self.m.encode(inputs, batch_size=self.bs, normalize_embeddings=True))

    def texts(self, ts, prompt=None):
        return self._enc([dict(text=t, prompt=prompt) if prompt else dict(text=t) for t in ts])

    def images(self, paths, prompt=None):
        # GME accepts paths and opens them itself. ST 4.1's length sorter tries
        # len(first_dict_value), so PIL objects fail before GME can tokenize.
        return self._enc([dict(image=p, prompt=prompt) if prompt else dict(image=p) for p in paths])


class DualEncoder:
    """SigLIP2 / CLIP via transformers get_text_features / get_image_features. No instruction slot."""

    def __init__(self, m):
        import torch
        from transformers import AutoModel, AutoProcessor
        self.dev = _device()
        self.m = AutoModel.from_pretrained(m["name"], revision=m["revision"], dtype=torch.float32).to(self.dev).eval()
        self.p = AutoProcessor.from_pretrained(m["name"], revision=m["revision"])
        self.bs, self.text_kw = m["batch_size"], m["text_kw"]

    @staticmethod
    def _feat(out):
        # transformers may return a tensor or a model output with pooler_output
        return out if hasattr(out, "shape") else out.pooler_output

    def texts(self, ts, prompt=None):
        import torch
        assert prompt is None, "dual encoders have no instruction slot; put text in the caption instead"
        out = []
        for s in range(0, len(ts), self.bs):
            x = self.p(text=ts[s:s + self.bs], return_tensors="pt", truncation=True, **self.text_kw).to(self.dev)
            with torch.no_grad():
                out.append(self._feat(self.m.get_text_features(**x)).float().cpu().numpy())
        return _l2(np.concatenate(out))

    def images(self, paths, prompt=None):
        import torch
        from PIL import Image
        assert prompt is None
        out = []
        for s in range(0, len(paths), self.bs):
            ims = [Image.open(p).convert("RGB") for p in paths[s:s + self.bs]]
            x = self.p(images=ims, return_tensors="pt").to(self.dev)
            with torch.no_grad():
                out.append(self._feat(self.m.get_image_features(**x)).float().cpu().numpy())
        return _l2(np.concatenate(out))


LOCAL_KINDS = {"gme": GME, "dual": DualEncoder}
LOCAL_MODELS = {
    "gme_2b": {"kind": "gme", "name": "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct", "revision": "9cfa6413f704a7c1cf5064d240748e10c876b286", "batch_size": 8},
    "siglip2_so400m": {"kind": "dual", "name": "google/siglip2-so400m-patch14-384", "revision": "e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
                       "batch_size": 32, "text_kw": {"padding": "max_length", "max_length": 64}},
    "clip_vit_l14": {"kind": "dual", "name": "openai/clip-vit-large-patch14", "revision": "32bd64288804d66eefd0ccbe215aa642df71cc41",
                     "batch_size": 32, "text_kw": {"padding": True, "max_length": 77}},
}
