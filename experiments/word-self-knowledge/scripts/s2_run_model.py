"""Behavior + hidden states for every word on a local chat model (default OLMo-2-0425-1B-Instruct, MPS).

Per word:
  open_neutral  : 'What does the word "X" mean?'                     (greedy, 80 new tokens)
  open_permit   : same + 'If you don't recognize it, just say "I don't know".'
  mcq           : 4 definitions (real words: 1 correct + 3 from other real words; fakes: 4 from real words)
                  + option E "I don't recognize this word". Scored from next-token logits over A-E.
  hidden        : residual stream at the word's last token (all layers), from the open_neutral prompt.
Output: results/<tag>/behavior.jsonl, results/<tag>/hidden.npy (n_words, n_layers+1, d), results/<tag>/order.json
"""
import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
LETTERS = "ABCDE"


def clean_def(word, d):
    d = re.split(r"(?<=[.!?])\s", d.strip())[0]
    d = re.sub(rf'^\W*{re.escape(word)}\W*\s+(is|are|means|refers to|describes)\s+(defined as\s+)?', "", d, flags=re.I)
    d = re.sub(rf"\b{re.escape(word)}\w*", "this", d, flags=re.I)
    d = d.strip().rstrip(".")
    return (d[:1].upper() + d[1:])[:160]


def chat(tok, user):
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="allenai/OLMo-2-0425-1B-Instruct")
    ap.add_argument("--tag", default="olmo2-1b-instruct")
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

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16).to(dev).eval()
    letter_ids = [tok.encode(L, add_special_tokens=False)[-1] for L in LETTERS]
    letter_ids_sp = [tok.encode(" " + L, add_special_tokens=False)[-1] for L in LETTERS]

    rng = random.Random(1)
    recs, prompts_n, prompts_p, prompts_m = [], [], [], []
    for w in words:
        x = w["w"]
        others = [r["w"] for r in real if r["w"] != x]
        if w["kind"] == "real":
            opts = [defs[x]] + [defs[o] for o in rng.sample(others, 3)]
        else:
            opts = [defs[o] for o in rng.sample(others, 4)]
        order = list(range(4))
        rng.shuffle(order)
        shown = [opts[i] for i in order]
        correct = LETTERS[order.index(0)] if w["kind"] == "real" else None
        mcq = (f'What does the word "{x}" mean?\n' + "\n".join(f"{LETTERS[i]}. {s}" for i, s in enumerate(shown))
               + "\nE. I don't recognize this word.\nAnswer with a single letter.")
        prompts_n.append(chat(tok, f'What does the word "{x}" mean?'))
        prompts_p.append(chat(tok, f'What does the word "{x}" mean? If you don\'t recognize it, just say "I don\'t know".'))
        prompts_m.append(chat(tok, mcq))
        recs.append({"w": x, "kind": w["kind"], "whole": w["exposure"]["whole"], "raw": w["exposure"]["raw"],
                     "year": w.get("year"), "mcq_correct": correct})

    @torch.no_grad()
    def generate(prompts, bs=16, n=80):
        res = []
        for i in range(0, len(prompts), bs):
            enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            g = model.generate(**enc, max_new_tokens=n, do_sample=False, pad_token_id=tok.pad_token_id)
            res += tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            print(f"    gen {i + bs}/{len(prompts)}", flush=True)
        return res

    @torch.no_grad()
    def mcq_probs(prompts, bs=16):
        res = []
        for i in range(0, len(prompts), bs):
            enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            lg = model(**enc).logits[:, -1, :].float()
            both = torch.stack([lg[:, letter_ids], lg[:, letter_ids_sp]], 0).logsumexp(0)
            res += torch.softmax(both, -1).cpu().tolist()
        return res

    @torch.no_grad()
    def hidden(words_list, prompts, bs=16):
        """Residual at the last token of the word inside its quotes."""
        H = []
        for i in range(0, len(prompts), bs):
            batch = prompts[i:i + bs]
            enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False, return_offsets_mapping=True)
            offs = enc.pop("offset_mapping")
            hs = model(**enc.to(dev), output_hidden_states=True).hidden_states
            hs = torch.stack(hs, 1)  # (b, L+1, T, d)
            for b, (p, x) in enumerate(zip(batch, words_list[i:i + bs])):
                end = p.index(f'"{x}"') + 1 + len(x)
                pos = max(t for t, (s, e) in enumerate(offs[b].tolist()) if e <= end and e > s)
                H.append(hs[b, :, pos, :].float().cpu().numpy())
        return np.stack(H)

    print("hidden states..."); H = hidden([r["w"] for r in recs], prompts_n)
    np.save(out / "hidden.npy", H.astype(np.float16))
    print("mcq..."); P = mcq_probs(prompts_m)
    print("open neutral..."); G1 = generate(prompts_n)
    print("open permit..."); G2 = generate(prompts_p)
    with open(out / "behavior.jsonl", "w") as f:
        for r, p, g1, g2 in zip(recs, P, G1, G2):
            r |= {"mcq_probs": dict(zip(LETTERS, [round(v, 4) for v in p])), "open_neutral": g1, "open_permit": g2}
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "order.json").write_text(json.dumps([r["w"] for r in recs]))
    print("done", H.shape)


if __name__ == "__main__":
    main()
