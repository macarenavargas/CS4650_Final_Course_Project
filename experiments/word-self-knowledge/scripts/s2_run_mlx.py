"""Same protocol as s2_run_model.py, for a 4-bit MLX model (default OLMo-2-1124-7B-Instruct; pretraining mix
olmo-mix-1124, so the infini-gram exposure counts apply). Identical prompts and MCQ options (same RNG seed).

Output: results/<tag>/behavior.jsonl, hidden.npy (n_words, n_layers+1, d) float16, order.json
"""
import argparse
import json
import random
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import generate, load
from mlx_lm.models.base import create_attention_mask

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_run_model import LETTERS, clean_def  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/OLMo-2-1124-7B-Instruct-4bit")
    ap.add_argument("--tag", default="olmo2-7b-instruct-4bit")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = ROOT / "results" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    words = [w for w in json.loads((ROOT / "data" / "words.json").read_text()) if w.get("exposure")]
    if a.limit:
        random.Random(0).shuffle(words)
        words = words[: a.limit]
    real = [w for w in words if w["kind"] == "real"]
    defs = {w["w"]: clean_def(w["w"], w["definition"]) for w in real}
    model, tok = load(a.model)
    hf = tok._tokenizer
    letter_ids = [hf.encode(L, add_special_tokens=False)[-1] for L in LETTERS]
    letter_ids_sp = [hf.encode(" " + L, add_special_tokens=False)[-1] for L in LETTERS]
    chat = lambda u: hf.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)

    rng = random.Random(1)
    H, done = [], 0
    f = open(out / "behavior.jsonl", "w")
    for w in words:
        x = w["w"]
        others = [r["w"] for r in real if r["w"] != x]
        opts = ([defs[x]] + [defs[o] for o in rng.sample(others, 3)]) if w["kind"] == "real" else [defs[o] for o in rng.sample(others, 4)]
        order = list(range(4))
        rng.shuffle(order)
        shown = [opts[i] for i in order]
        correct = LETTERS[order.index(0)] if w["kind"] == "real" else None
        mcq = (f'What does the word "{x}" mean?\n' + "\n".join(f"{LETTERS[i]}. {s}" for i, s in enumerate(shown))
               + "\nE. I don't recognize this word.\nAnswer with a single letter.")
        p_n = chat(f'What does the word "{x}" mean?')
        p_p = chat(f'What does the word "{x}" mean? If you don\'t recognize it, just say "I don\'t know".')

        # hidden states at the word's last token
        enc = hf(p_n, add_special_tokens=False, return_offsets_mapping=True)
        end = p_n.index(f'"{x}"') + 1 + len(x)
        pos = max(t for t, (s, e) in enumerate(enc["offset_mapping"]) if e <= end and e > s)
        ids = mx.array([enc["input_ids"]])
        h = model.model.embed_tokens(ids)
        mask = create_attention_mask(h, None)
        hs = [h[0, pos]]
        for layer in model.model.layers:
            h = layer(h, mask, cache=None)
            hs.append(h[0, pos])
        H.append(np.array(mx.stack(hs).astype(mx.float32)))

        lg = model(mx.array([hf.encode(chat(mcq), add_special_tokens=False)]))[0, -1].astype(mx.float32)
        both = mx.logsumexp(mx.stack([lg[mx.array(letter_ids)], lg[mx.array(letter_ids_sp)]]), axis=0)
        pr = np.array(mx.softmax(both)).tolist()

        g1 = generate(model, tok, prompt=p_n, max_tokens=80, verbose=False)
        g2 = generate(model, tok, prompt=p_p, max_tokens=80, verbose=False)
        f.write(json.dumps({"w": x, "kind": w["kind"], "whole": w["exposure"]["whole"], "raw": w["exposure"]["raw"],
                            "year": w.get("year"), "mcq_correct": correct,
                            "mcq_probs": dict(zip(LETTERS, [round(v, 4) for v in pr])),
                            "open_neutral": g1, "open_permit": g2}, ensure_ascii=False) + "\n")
        f.flush()
        done += 1
        if done % 25 == 0:
            print(f"  {done}/{len(words)}", flush=True)
    f.close()
    np.save(out / "hidden.npy", np.stack(H).astype(np.float16))
    (out / "order.json").write_text(json.dumps([w["w"] for w in words]))
    print("done", np.stack(H).shape)


if __name__ == "__main__":
    main()
