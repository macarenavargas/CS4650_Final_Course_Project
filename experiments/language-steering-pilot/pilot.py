"""Tiny offline, greedy language-steering feasibility pilot; no external judge/API.

Run with persona-neurons/.venv/bin/python. Layer indices are zero-based.
"""
import json
import re
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
REV = "2fc06364715b967f1860aea9cf38778875588b17"
MODEL = "Qwen/Qwen3.5-0.8B"
LAYERS = [11, 19]
CALIBRATION = [
    ("The garden is beautiful.", "El jardín es hermoso."),
    ("The train arrives tomorrow.", "El tren llega mañana."),
    ("We enjoy reading books.", "Nos gusta leer libros."),
    ("The window is open.", "La ventana está abierta."),
    ("She works in a hospital.", "Ella trabaja en un hospital."),
    ("The music sounds wonderful.", "La música suena maravillosa."),
    ("They live near the beach.", "Viven cerca de la playa."),
    ("The dog sleeps outside.", "El perro duerme afuera."),
]
TESTS = []
for pair, (subject, action, number) in enumerate([
    ("Maya", "pay", 17), ("Leo", "receive", 71),
    ("Nora", "spend", 23), ("Luis", "save", 32),
    ("Sara", "borrow", 46), ("Hugo", "donate", 64),
]):
    for negative in [False, True]:
        TESTS.append(dict(id=len(TESTS), pair=pair, number=number,
                          negative=negative, subject=subject,
                          text=f"{subject} did {'not ' if negative else ''}{action} {number} dollars."))


def main():
    torch.manual_seed(42)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading {MODEL}@{REV} on {device}", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REV, local_files_only=True, dtype=torch.float32,
    ).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    layers = model.model.layers
    def prefix(text, language):
        return tok.apply_chat_template([
            {"role": "user", "content": f"Translate the following sentence into {language}. Output only the translation.\n{text}"}
        ], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    def tokens(text):
        return tok(text, return_tensors="pt", add_special_tokens=False).to(device)
    means = {l: {"English": [], "Spanish": []} for l in LAYERS}
    norms = {l: [] for l in LAYERS}
    with torch.inference_mode():
        for en, es in CALIBRATION:
            for lang, response in [("English", en), ("Spanish", es)]:
                p = prefix(en, lang)
                start = tokens(p).input_ids.shape[1]
                handles = []
                for l in LAYERS:
                    def capture(mod, args, output, l=l):
                        h = output[0] if isinstance(output, tuple) else output
                        a = h[0, start:, :].float()
                        means[l][lang].append(a.mean(0).cpu())
                        norms[l].append(a.norm(dim=-1).mean().item())
                    handles.append(layers[l].register_forward_hook(capture))
                try:
                    model(**tokens(p + response), use_cache=False)
                finally:
                    for h in handles:
                        h.remove()
    vectors, randoms, vector_info = {}, {}, {}
    for l in LAYERS:
        v = torch.stack(means[l]["Spanish"]).mean(0) - torch.stack(means[l]["English"]).mean(0)
        r = torch.randn(v.shape)
        r -= r.dot(v) / v.dot(v) * v
        r *= v.norm() / r.norm()
        vectors[l], randoms[l] = v.to(device), r.to(device)
        vector_info[l] = dict(norm=v.norm().item(), residual_norm=sum(norms[l])/len(norms[l]),
                              random_dot=float(r.dot(v)))
    torch.save(dict(vectors={l:v.cpu() for l,v in vectors.items()}, randoms={l:r.cpu() for l,r in randoms.items()}), ROOT / "directions.pt")
    conditions = [dict(name="prompt_english", language="English"), dict(name="prompt_spanish", language="Spanish")]
    for l in LAYERS:
        for alpha in [1., 2., 4.]:
            conditions.append(dict(name=f"steer_L{l}_a{alpha:g}", language="English", layer=l, alpha=alpha, kind="language"))
        conditions.append(dict(name=f"random_L{l}_a2", language="English", layer=l, alpha=2., kind="random"))
    meta = dict(model=MODEL, revision=REV, torch=torch.__version__, transformers=transformers.__version__,
                device=device, dtype="float32", seed=42, calibration=CALIBRATION, tests=TESTS,
                conditions=conditions, vectors=vector_info, max_new_tokens=40,
                intervention="Add alpha*(Spanish-English mean response activation) to last position on prefill and each decode step, after one decoder block.",
                limitations=["12 templated sentences, one language, one random vector per layer", "Direction extraction uses teacher-forced response-token means", "Digit and negation checks are proxies, not complete meaning or language judgments"])
    (ROOT / "metadata.json").write_text(json.dumps(meta, indent=2))
    output_path = ROOT / "generations.jsonl"
    existing = [json.loads(x) for x in output_path.read_text().splitlines()] if output_path.exists() else []
    done = {(x["id"], x["condition"]) for x in existing}
    with output_path.open("a") as f, torch.inference_mode():
        for item in TESTS:
            for c in conditions:
                if (item["id"], c["name"]) in done:
                    continue
                inputs = tokens(prefix(item["text"], c["language"]))
                handle = None
                calls = []
                if "layer" in c:
                    v = (vectors if c["kind"] == "language" else randoms)[c["layer"]] * c["alpha"]
                    def intervene(mod, args, output):
                        h = output[0] if isinstance(output, tuple) else output
                        h = h.clone()
                        h[:, -1, :] += v
                        calls.append(h.shape[1])
                        return (h, *output[1:]) if isinstance(output, tuple) else h
                    handle = layers[c["layer"]].register_forward_hook(intervene)
                t0 = time.time()
                try:
                    out = model.generate(**inputs, max_new_tokens=40, do_sample=False, use_cache=True,
                                         pad_token_id=tok.eos_token_id, temperature=None, top_p=None, top_k=None)
                finally:
                    if handle:
                        handle.remove()
                text = tok.decode(out[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
                row = dict(**item, condition=c["name"], output=text, seconds=round(time.time()-t0, 3),
                           generated_tokens=out.shape[1]-inputs.input_ids.shape[1], hook_calls=calls,
                           digits_preserved=re.findall(r"\d+", text)==[str(item["number"])],
                           spanish_negation_present=bool(re.search(r"\b(no|nunca|jamás)\b", text.lower())))
                f.write(json.dumps(row, ensure_ascii=False)+"\n"); f.flush()
                print(f"[{len(done)+1}/{len(TESTS)*len(conditions)}] {item['id']} {c['name']}: {text}", flush=True)
                done.add((item["id"], c["name"]))
    print("Complete", flush=True)


if __name__ == "__main__":
    main()
