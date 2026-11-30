"""Only the two study models. Constructors load weights; importing this module does not."""
MODELS = {
    "qwen3_vl_embedding_2b": {
        "kind": "qwen3vl", "name": "Qwen/Qwen3-VL-Embedding-2B",
        # Retain the historical pinned prefix for checkpoint metadata compatibility.
        # Resolves to 9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda.
        "revision": "9f2f7e71", "batch_size": 4,
    },
    "embeddinggemma_2": {
        "kind": "embeddinggemma", "name": "google/embeddinggemma-2",
        "revision": "f9972ac22e696a105c482202646979e33e4b5a1e", "batch_size": 8,
    },
}


def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


class EmbeddingGemma2:
    def __init__(self, config):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(config["name"], revision=config["revision"], device=device(),
                                     config_kwargs={"audio_config": None})
        self.bs = config["batch_size"]

    def images(self, paths):
        from PIL import Image
        images = [Image.open(p) for p in paths]
        try:
            return self.m.encode(images, batch_size=self.bs, normalize_embeddings=True)
        finally:
            for im in images:
                im.close()

    def texts(self, texts):
        return self.m.encode(texts, prompt_name="Document", batch_size=self.bs, normalize_embeddings=True)


class Qwen3VL:
    def __init__(self, config):
        import torch
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(config["name"], revision=config["revision"], device=device(),
                                     model_kwargs={"torch_dtype": torch.bfloat16})
        self.bs = config["batch_size"]

    def images(self, paths):
        return self.m.encode([{"image": p} for p in paths], batch_size=self.bs, normalize_embeddings=True)

    def texts(self, texts):
        return self.m.encode([{"text": t} for t in texts], batch_size=self.bs, normalize_embeddings=True)


KINDS = {"qwen3vl": Qwen3VL, "embeddinggemma": EmbeddingGemma2}


def select_models(keys=None):
    selected = list(keys or MODELS)
    unknown = set(selected) - MODELS.keys()
    if unknown:
        raise SystemExit(f"Models outside this study: {sorted(unknown)}. Choose from {list(MODELS)}.")
    return selected
