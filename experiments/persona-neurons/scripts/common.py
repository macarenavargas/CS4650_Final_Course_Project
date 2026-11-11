"""Shared helpers: config, model loading, chat formatting, intervention hooks, generation, logging."""
from __future__ import annotations

import json
import random
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def load_config() -> dict:
    return yaml.safe_load((ROOT / "config.yaml").read_text())


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device_of(cfg) -> torch.device:
    want = cfg["model"]["device"]
    if want == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if want == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(cfg):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    m = cfg["model"]
    tok = AutoTokenizer.from_pretrained(m["name"], revision=m["revision"])
    model = AutoModelForCausalLM.from_pretrained(
        m["name"], revision=m["revision"], dtype=getattr(torch, m["dtype"])
    )
    model.to(device_of(cfg)).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def layers(model):
    return model.model.layers


def chat_prefix(tok, user: str, system: str | None = None) -> str:
    msgs = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": user}
    ]
    return tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


# ---------------------------------------------------------------- interventions
@dataclass
class Intervention:
    """One row's intervention. kind: none | neuron_add | neuron_set | resid_add."""

    name: str = "baseline"
    kind: str = "none"
    layer: int | None = None
    neuron: int | None = None
    value: float = 0.0  # delta for neuron_add, target value for neuron_set
    vector: torch.Tensor | None = None  # resid_add: full vector added to MLP output
    meta: dict = field(default_factory=dict)

    def record(self) -> dict:
        d = {"name": self.name, "kind": self.kind, "layer": self.layer,
             "neuron": self.neuron, "value": self.value}
        d.update(self.meta)
        return d


class HookManager:
    """Installs per-row hooks for a batch where row b gets interventions rows[b] (a list)."""

    def __init__(self, model, rows: list[list[Intervention]]):
        self.model, self.rows = model, rows
        self.handles = []
        self.calls = {"prefill": 0, "decode": 0}

    def _pre_hook(self, layer_idx):
        rows = self.rows

        def hook(mod, args):
            (a,) = args
            a = a.clone()
            for b, ivs in enumerate(rows):
                for iv in ivs:
                    if iv.layer != layer_idx:
                        continue
                    if iv.kind == "neuron_add":
                        a[b, :, iv.neuron] += iv.value
                    elif iv.kind == "neuron_set":
                        a[b, :, iv.neuron] = iv.value
            self.calls["decode" if a.shape[1] == 1 else "prefill"] += 1
            return (a,)

        return hook

    def _post_hook(self, layer_idx):
        rows = self.rows

        def hook(mod, args, out):
            out = out.clone()
            for b, ivs in enumerate(rows):
                for iv in ivs:
                    if iv.layer == layer_idx and iv.kind == "resid_add":
                        out[b] += iv.vector.to(out.dtype)
            return out

        return hook

    def __enter__(self):
        need_pre = {iv.layer for ivs in self.rows for iv in ivs if iv.kind.startswith("neuron")}
        need_post = {iv.layer for ivs in self.rows for iv in ivs if iv.kind == "resid_add"}
        for l in need_pre:
            self.handles.append(layers(self.model)[l].mlp.down_proj.register_forward_pre_hook(self._pre_hook(l)))
        for l in need_post:
            self.handles.append(layers(self.model)[l].mlp.register_forward_hook(self._post_hook(l)))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []


# ---------------------------------------------------------------- generation
class MemTracker:
    peak = 0

    @classmethod
    def sample(cls):
        if torch.backends.mps.is_available():
            cls.peak = max(cls.peak, torch.mps.driver_allocated_memory())
        elif torch.cuda.is_available():
            cls.peak = max(cls.peak, torch.cuda.max_memory_allocated())
        return cls.peak


@torch.inference_mode()
def generate_rows(tok, model, cfg, prefix: str, rows: list[list[Intervention]]):
    """Generate one greedy continuation of `prefix` per row, each with its own interventions.

    All rows share the same prompt, so there is no padding. Returns (texts, n_tokens, seconds, calls).
    """
    dev = next(model.parameters()).device
    ids = tok(prefix, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
    ids = ids.repeat(len(rows), 1)
    attn = torch.ones_like(ids)
    g = cfg["generation"]
    t0 = time.time()
    with HookManager(model, rows) as hm:
        out = model.generate(
            input_ids=ids, attention_mask=attn, do_sample=False,
            max_new_tokens=g["max_new_tokens"], pad_token_id=tok.pad_token_id or tok.eos_token_id,
            use_cache=True, temperature=None, top_p=None, top_k=None,
        )
    if dev.type == "mps":
        torch.mps.synchronize()
    secs = time.time() - t0
    MemTracker.sample()
    gen = out[:, ids.shape[1]:]
    texts, ntoks = [], []
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.pad_token_id}
    for row in gen.tolist():
        n = len(row)
        for i, t in enumerate(row):
            if t in eos:
                n = i
                break
        ntoks.append(n)
        texts.append(tok.decode(row[:n], skip_special_tokens=True).strip())
    return texts, ntoks, secs, dict(hm.calls)


def run_prompt_batches(tok, model, cfg, prefix, named_rows, extra=None):
    """named_rows: list of list[Intervention]. Chunks into batches; returns list of records."""
    bs = cfg["generation"]["batch_size"]
    recs = []
    for i in range(0, len(named_rows), bs):
        chunk = named_rows[i:i + bs]
        texts, ntoks, secs, calls = generate_rows(tok, model, cfg, prefix, chunk)
        for ivs, t, n in zip(chunk, texts, ntoks):
            recs.append({
                "interventions": [iv.record() for iv in ivs],
                "response": t, "n_tokens": n,
                "batch_seconds": round(secs, 3), "batch_size": len(chunk),
                "hook_calls": calls, **(extra or {}),
            })
    return recs


# ---------------------------------------------------------------- io
def write_jsonl(path: Path, recs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, recs):
    with open(path, "a") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path):
    return [json.loads(l) for l in open(path) if l.strip()]


def env_record(cfg) -> dict:
    import platform

    import transformers
    import accelerate
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "accelerate": accelerate.__version__, "numpy": np.__version__,
        "device": str(device_of(cfg)), "model": cfg["model"], "seed": cfg["seed"],
        "generation": cfg["generation"],
    }
