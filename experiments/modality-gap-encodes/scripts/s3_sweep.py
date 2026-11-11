"""Instruction sweep: re-embed the ORIGINAL captions under many task instructions; images stay fixed (document mode).

Each model's instruction mechanism follows its docs (checked 2026-11-09):
  qwen3_vl_embedding_2b : free-text instruction (system slot) via prompt=; default "Represent the user's input."
  embeddinggemma_2      : text prefix "task: {task} | query: "; documented tasks from model.prompts, plus
                          undocumented task strings; document format "title: none | text: "
  jina_v5_omni_small    : 4 LoRA adapters (retrieval / text-matching / clustering / classification); text prefix
                          "Query: " or "Document: " (non-retrieval adapters only use "Document: ")
Gemini is not swept here (API spend needs approval).

Each condition = (instruction in the model's instruction slot) and optionally text prepended to the caption
itself ("intext_*" controls: same words, but inside the caption under the default/document instruction).
Groups: base (document mode), img_ret (retrieve images), txt_ret (retrieve text), task (other tasks),
junk (non-instruction / nonsense), intext (control).

Output: <RES>/sweep/<key>.npz (one (N_cap, d) array per condition) + <RES>/sweep/conditions.json
Usage: [GAP_DATA=flickr] uv run --project ../georc-hallucination-distance python scripts/s3_sweep.py [model_key ...]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, RES, ROOT  # noqa: E402
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("gap_s1_embed", ROOT / "scripts" / "s1_embed.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
KINDS, MODELS, jina_last = _mod.KINDS, _mod.MODELS, _mod.jina_last

QWEN_DEFAULT = "Represent the user's input."
QWEN = {  # name: (group, instruction, text prefix inside caption)
    "base": ("base", QWEN_DEFAULT, ""),
    "img_find": ("img_ret", "Find an image that matches this description.", ""),
    "img_retrieve": ("img_ret", "Retrieve images that are relevant to the given caption.", ""),
    "img_represent": ("img_ret", "Represent this caption for retrieving matching photos.", ""),
    "txt_websearch": ("txt_ret", "Given a web search query, retrieve relevant passages that answer the query.", ""),
    "txt_similar": ("txt_ret", "Retrieve semantically similar text.", ""),
    "classify_topic": ("task", "Classify the topic of the given text.", ""),
    "cluster": ("task", "Identify the main category of the given text for clustering.", ""),
    "sentiment": ("task", "Determine the sentiment of the given text.", ""),
    "translate": ("task", "Translate the given text into French.", ""),
    "imagine": ("task", "Imagine the scene described by this text.", ""),
    "weather": ("junk", "The weather is nice today.", ""),
    "nonsense": ("junk", "Zorp quindle vasht meeble trov.", ""),
    "intext_img_find": ("intext", QWEN_DEFAULT, "Find an image that matches this description. "),
    "intext_websearch": ("intext", QWEN_DEFAULT, "Given a web search query, retrieve relevant passages that answer the query. "),
    "intext_classify": ("intext", QWEN_DEFAULT, "Classify the topic of the given text. "),
    "intext_nonsense": ("intext", QWEN_DEFAULT, "Zorp quindle vasht meeble trov. "),
}

GDOC = "title: none | text: "
GEMMA = {  # name: (group, prompt prefix, "")
    "base": ("base", GDOC, ""),
    "search_result": ("txt_ret", "task: search result | query: ", ""),
    "question_answering": ("txt_ret", "task: question answering | query: ", ""),
    "fact_checking": ("txt_ret", "task: fact checking | query: ", ""),
    "code_retrieval": ("txt_ret", "task: code retrieval | query: ", ""),
    "classification": ("task", "task: classification | query: ", ""),
    "clustering": ("task", "task: clustering | query: ", ""),
    "sentence_similarity": ("task", "task: sentence similarity | query: ", ""),
    "image_retrieval": ("img_ret", "task: image retrieval | query: ", ""),
    "find_image": ("img_ret", "task: find an image that matches this description | query: ", ""),
    "translation": ("task", "task: translation to french | query: ", ""),
    "weather": ("junk", "task: the weather is nice today | query: ", ""),
    "nonsense": ("junk", "task: zorp quindle vasht | query: ", ""),
    "query_only": ("junk", "query: ", ""),
    "intext_search_result": ("intext", GDOC, "task: search result | query: "),
    "intext_nonsense": ("intext", GDOC, "Zorp quindle vasht meeble trov. "),
}

JINA = {  # name: (group, (adapter, prefix), "")
    "base": ("base", ("retrieval", "Document: "), ""),
    "retrieval_query": ("img_ret", ("retrieval", "Query: "), ""),
    "text_matching": ("task", ("text-matching", "Document: "), ""),
    "clustering": ("task", ("clustering", "Document: "), ""),
    "classification": ("task", ("classification", "Document: "), ""),
    "no_prefix": ("junk", ("retrieval", ""), ""),
    "query_find_image": ("img_ret", ("retrieval", "Query: Find an image that matches this description. "), ""),
    "query_nonsense": ("junk", ("retrieval", "Query: Zorp quindle vasht meeble trov. "), ""),
    "intext_query": ("intext", ("retrieval", "Document: "), "Query: "),
    "intext_nonsense": ("intext", ("retrieval", "Document: "), "Zorp quindle vasht meeble trov. "),
}
# Gemini Embedding 2 (user-approved spend, ~320 calls): no task_type; task goes in the text (docs checked
# 2026-11-09). Retrieval queries "task: {t} | query: ", documents "title: none | text: ", symmetric tasks
# "task: {t} | query: ". Our document-mode baseline used the raw caption, so "doc_titled" tests the documented
# document format. "base" and "search_result" are already cached (free).
GEMINI = {
    "base": ("base", "", ""),
    "doc_titled": ("base", "title: none | text: ", ""),
    "search_result": ("txt_ret", "task: search result | query: ", ""),
    "question_answering": ("txt_ret", "task: question answering | query: ", ""),
    "fact_checking": ("txt_ret", "task: fact checking | query: ", ""),
    "classification": ("task", "task: classification | query: ", ""),
    "clustering": ("task", "task: clustering | query: ", ""),
    "sentence_similarity": ("task", "task: sentence similarity | query: ", ""),
    "image_retrieval": ("img_ret", "task: image retrieval | query: ", ""),
    "nonsense": ("junk", "task: zorp quindle vasht | query: ", ""),
}
SWEEPS = {"qwen3_vl_embedding_2b": QWEN, "embeddinggemma_2": GEMMA, "jina_v5_omni_small": JINA,
          "gemini_embedding_2": GEMINI}


def encode(key, enc, ts, slot):
    kw = dict(batch_size=16, normalize_embeddings=True)
    if key == "gemini_embedding_2":
        return enc.texts([slot + t for t in ts])  # prefix is plain text for Gemini
    if key == "jina_v5_omni_small":
        task, prefix = slot
        return enc.m.encode(ts, prompt=prefix, task=task, **kw)
    return enc.m.encode(ts, prompt=slot, **kw)  # qwen: instruction; gemma: prefix string


def main():
    keys = jina_last(sys.argv[1:] or list(SWEEPS))
    items = json.loads((DATA / "items.json").read_text())["items"]
    orig = [it["orig"] for it in items]
    out_dir = RES / "sweep"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "conditions.json").write_text(json.dumps(
        {k: {c: [g, s if isinstance(s, str) else list(s), pre] for c, (g, s, pre) in v.items()}
         for k, v in SWEEPS.items()}, indent=1))
    for key in keys:
        p = out_dir / f"{key}.npz"
        E = dict(np.load(p)) if p.exists() else {}
        todo = [c for c in SWEEPS[key] if c not in E]
        if not todo:
            print("skip", key)
            continue
        t0 = time.time()
        enc = KINDS[MODELS[key]["kind"]](MODELS[key])
        ref = np.load(RES / "emb" / f"{key}.npz")["orig"]
        for c in todo:
            g, slot, pre = SWEEPS[key][c]
            E[c] = np.asarray(encode(key, enc, [pre + t for t in orig], slot), dtype=np.float32)
            if c == "base":  # must reproduce the stored document-mode embedding
                cs = (E[c] * ref).sum(1)
                print(f"  base vs stored orig: min cos {cs.min():.4f}", flush=True)
                assert cs.min() > 0.99, "sweep base does not reproduce the document-mode embedding"
            np.savez(p, **E)
            print(f"{key} {c} done ({time.time() - t0:.0f}s)", flush=True)
        del enc


if __name__ == "__main__":
    main()
