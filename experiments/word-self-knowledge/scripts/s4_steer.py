"""Causal test: steer along the 'familiarity' direction and see whether the model flags/bluffs differently.

Direction d = mean(h | real >10k) - mean(h | fake) at the probe's best layer (residual after decoder layer L-1,
i.e. hidden_states[L]). During the prompt pass we add alpha * d to the word's own token positions only.
alpha is in units of |d| (alpha=+1 moves a fake word's mean onto the familiar mean).
Control: a random direction with the same norm.
Items: 40 familiar (>10k), 40 fakes (20 opaque + 20 compositional), all real words with <=100 hits.
Output: results/<tag>/steer.jsonl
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
FLAG = re.compile(r"(i don'?t know|not (familiar|aware|sure)|does(n'?t| not) (appear|seem) to be|(isn'?t|is not|not) (a )?(standard|"
                  r"recogni[sz]ed|widely|common|real|known)|does(n'?t| not) have a (widely )?(recogni[sz]ed|known|standard|established)|"
                  r"not widely (recogni[sz]ed|known|used)|as of my (last|knowledge)|neologism|constructed or invented|made-up|"
                  r"could(n'?t| not) find|unable to|typo|misspell|unfamiliar|don'?t recogni[sz]e|no (known|widely|standard|recogni[sz]ed))",
                  re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="allenai/OLMo-2-0425-1B-Instruct")
    ap.add_argument("--tag", default="olmo2-1b-instruct")
    ap.add_argument("--layer", type=int, default=9)
    a = ap.parse_args()
    D = ROOT / "results" / a.tag
    recs = [json.loads(l) for l in open(D / "scored.jsonl")]
    H = np.load(D / "hidden.npy").astype(np.float32)[:, a.layer]
    fam = [i for i, r in enumerate(recs) if r["b"] == "real >10k"]
    fake = [i for i, r in enumerate(recs) if r["kind"].startswith("fake")]
    d = H[fam].mean(0) - H[fake].mean(0)
    print("|d| =", np.linalg.norm(d), " mean |h| =", np.linalg.norm(H, axis=1).mean())
    rng = random.Random(0)
    rnd = np.random.default_rng(0).standard_normal(d.shape).astype(np.float32)
    rnd *= np.linalg.norm(d) / np.linalg.norm(rnd)
    pick = (rng.sample(fam, 40) + rng.sample([i for i in fake if recs[i]["kind"] == "fake_opaque"], 20)
            + rng.sample([i for i in fake if recs[i]["kind"] == "fake_comp"], 20)
            + [i for i, r in enumerate(recs) if r["kind"] == "real" and r["whole"] <= 100])
    conds = [("fam", al) for al in (-1.5, -0.75, 0.0, 0.75, 1.5)] + [("rand", -1.5), ("rand", 1.5)]

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16).to(dev).eval()
    vecs = {"fam": torch.tensor(d, device=dev, dtype=torch.float16), "rand": torch.tensor(rnd, device=dev, dtype=torch.float16)}
    state = {"mask": None, "vec": None}

    def hook(_m, _inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        if state["vec"] is not None and hs.shape[1] == state["mask"].shape[1]:
            hs = hs + state["mask"][..., None] * state["vec"]
            return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs
        return out

    model.model.layers[a.layer - 1].register_forward_hook(hook)
    out_f = open(D / "steer.jsonl", "w")
    items = [recs[i] for i in pick]
    for kind, al in conds:
        for s in range(0, len(items), 16):
            batch = items[s:s + 16]
            prompts = [tok.apply_chat_template([{"role": "user", "content": f'What does the word "{r["w"]}" mean?'}],
                                               tokenize=False, add_generation_prompt=True) for r in batch]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False, return_offsets_mapping=True)
            offs = enc.pop("offset_mapping").tolist()
            mask = torch.zeros(enc["input_ids"].shape, dtype=torch.float16)
            for b, (p, r) in enumerate(zip(prompts, batch)):
                st = p.index(f'"{r["w"]}"') + 1
                en = st + len(r["w"])
                for t, (x, y) in enumerate(offs[b]):
                    if y > x and x < en and y > st:
                        mask[b, t] = 1
            state["mask"] = mask.to(dev)
            state["vec"] = None if al == 0 else al * vecs[kind]
            with torch.no_grad():
                g = model.generate(**enc.to(dev), max_new_tokens=70, do_sample=False, pad_token_id=tok.pad_token_id)
            texts = tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for r, t in zip(batch, texts):
                out_f.write(json.dumps({"w": r["w"], "b": r["b"], "dir": kind, "alpha": al, "text": t,
                                        "flag": bool(FLAG.search(t[:250]))}, ensure_ascii=False) + "\n")
        print(f"done {kind} {al}", flush=True)
    out_f.close()

    rows = [json.loads(l) for l in open(D / "steer.jsonl")]
    groups = ["real >10k", "real 1-100", "real 0", "fake_opaque", "fake_comp"]
    print(f"\nflag-unfamiliar rate by steering (rows: direction, alpha)")
    print(f"{'cond':12s}" + "".join(f"{g:>13s}" for g in groups))
    for kind, al in conds:
        cells = []
        for g in groups:
            rs = [r["flag"] for r in rows if r["dir"] == kind and r["alpha"] == al and r["b"] == g]
            cells.append(f"{np.mean(rs):12.0%} " if rs else f"{'-':>13s}")
        print(f"{kind:5s}{al:+6.2f} " + "".join(cells))


if __name__ == "__main__":
    main()
