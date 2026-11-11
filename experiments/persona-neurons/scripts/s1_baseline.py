"""Step 1: unchanged greedy responses to the six search prompts (no system prompt)."""
import json
import time

from common import (RESULTS, Intervention, MemTracker, env_record, generate_rows,
                    load_config, load_model, seed_all, write_jsonl, chat_prefix)


def main():
    cfg = load_config()
    seed_all(cfg["seed"])
    t0 = time.time()
    tok, model = load_model(cfg)
    (RESULTS / "env.json").write_text(json.dumps(env_record(cfg), indent=2))
    recs = []
    for pi, p in enumerate(cfg["search_prompts"]):
        texts, ntoks, secs, calls = generate_rows(tok, model, cfg, chat_prefix(tok, p), [[Intervention()]])
        recs.append({"step": "baseline", "prompt_id": pi, "prompt": p, "system": None,
                     "interventions": [Intervention().record()], "response": texts[0],
                     "n_tokens": ntoks[0], "batch_seconds": round(secs, 3), "batch_size": 1})
        print(f"--- [{pi}] {p}\n{texts[0]}\n")
    write_jsonl(RESULTS / "s1_baseline.jsonl", recs)
    print(f"done in {time.time()-t0:.1f}s, peak mem {MemTracker.peak/2**30:.2f} GiB")


if __name__ == "__main__":
    main()
