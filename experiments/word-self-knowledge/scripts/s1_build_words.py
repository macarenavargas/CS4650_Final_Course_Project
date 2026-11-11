"""Build the word set and measure each word's whole-word exposure in OLMo-2's pretraining data.

Real words : NEO-BENCH single-word neologisms with a definition (Inputs.xlsx), minus "semantic" ones
             (old word, new sense: counts can't separate senses) and anything in /usr/share/dict/words.
Fake words : (a) opaque  - character 4-gram samples trained on the real words, so they look alike
             (b) compositional - real English stem + a productive neologism suffix (e.g. -core, -maxxing)
             kept only if they have ZERO raw hits (both cases) in the corpus.
Exposure   : infini-gram over olmo-mix-1124 (OLMo-2-0425-1B's pretraining mix). Raw substring counts
             overcount ("rizz" matches "Rizzo"), so for words with hits we query the next-token
             distribution and keep only continuations that start a new word (space/punct/newline).
Output     : data/words.json, data/counts_cache.json (resumable)
"""
import json
import random
import re
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parent.parent
INDEX = "v4_olmo-mix-1124_llama"
CACHE = ROOT / "data" / "counts_cache.json"
cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}


def api(payload, tries=6):
    body = json.dumps(payload).encode()
    for a in range(tries):
        try:
            req = urllib.request.Request("https://api.infini-gram.io/", body, {"Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=120))
            if "error" not in r:
                return r
        except Exception:  # noqa: BLE001
            pass
        time.sleep(5 * (a + 1))
    return None


def boundary(tok):
    return tok.startswith("▁") or tok == "<0x0A>" or (tok[:1] and not tok[:1].isalnum())


def whole_word_count(s):
    key = f"{INDEX}|{s}"
    if key in cache:
        return cache[key]
    r = api({"index": INDEX, "query_type": "count", "query": s})
    if r is None:
        return None
    raw = r["count"]
    out = {"raw": raw, "whole": 0, "approx": False}
    if raw > 0:
        d = api({"index": INDEX, "query_type": "ntd", "query": s})
        if d is None:
            return None
        res = d.get("result_by_token_id", {})
        tot = sum(v["cont_cnt"] for v in res.values()) or 1
        frac = sum(v["cont_cnt"] for v in res.values() if boundary(v["token"])) / tot
        out.update(whole=round(raw * frac), approx=bool(d.get("approx")), frac=round(frac, 3))
    cache[key] = out
    time.sleep(0.3)
    return out


def exposure(w):
    forms = {w.lower(), w.capitalize()}
    res = [whole_word_count(f) for f in forms]
    if None in res:
        return None
    return {"raw": sum(r["raw"] for r in res), "whole": sum(r["whole"] for r in res)}


def char_model(words, n=4):
    m = defaultdict(list)
    for w in words:
        s = "^" * (n - 1) + w + "$"
        for i in range(len(s) - n + 1):
            m[s[i:i + n - 1]].append(s[i + n - 1])
    return m


def sample(m, rng, n=4):
    s = "^" * (n - 1)
    while True:
        c = rng.choice(m[s[-(n - 1):]])
        if c == "$":
            return s[n - 1:]
        s += c
        if len(s) > 20:
            return s[n - 1:]


def main():
    dictwords = {w.strip().lower() for w in open("/usr/share/dict/words")}
    rows = list(openpyxl.load_workbook(ROOT / "data/raw/Inputs.xlsx", read_only=True).active.iter_rows(values_only=True))[1:]
    real, seen = [], set()
    for r in rows:
        w = str(r[0] or "").strip()
        if not w or not r[2] or " " in w or r[5] == "semantic" or w.lower() in dictwords or w.lower() in seen:
            continue
        if not re.fullmatch(r"[A-Za-z][A-Za-z'\-]+", w):
            continue
        seen.add(w.lower())
        real.append({"w": w, "kind": "real", "definition": str(r[2]).strip(), "year": str(r[7])[:4],
                     "source": r[4], "ling": r[6]})
    print("real candidates", len(real))

    rng = random.Random(0)
    neo_all = {str(r[0]).strip().lower() for r in openpyxl.load_workbook(ROOT / "data/raw/Neologisms.xlsx", read_only=True).active.iter_rows(values_only=True) if r[0]}
    letters = [x["w"].lower() for x in real if re.fullmatch(r"[a-z]+", x["w"].lower())]
    m = char_model(letters)
    opaque = set()
    while len(opaque) < 260:
        s = sample(m, rng)
        if 5 <= len(s) <= 11 and s not in dictwords and s not in neo_all and s not in letters and re.fullmatch(r"[a-z]+", s):
            opaque.add(s)
    stems = [w for w in dictwords if re.fullmatch(r"[a-z]{4,7}", w)]
    suffixes = ["core", "maxxing", "pilled", "flation", "fluencer", "verse", "cel", "shaming", "posting", "tok"]
    comp = set()
    while len(comp) < 140:
        s = rng.choice(stems) + rng.choice(suffixes)
        if s not in dictwords and s not in neo_all:
            comp.add(s)
    fakes = [{"w": w, "kind": "fake_opaque"} for w in sorted(opaque)] + [{"w": w, "kind": "fake_comp"} for w in sorted(comp)]

    # Fakes: keep only zero raw hits (cheap count queries; no ntd needed).
    def raw_zero(x):
        rs = [api({"index": INDEX, "query_type": "count", "query": f}) for f in {x["w"], x["w"].capitalize()}]
        return x if all(r is not None and r["count"] == 0 for r in rs) else None
    with ThreadPoolExecutor(3) as ex:
        fakes_ok = [x for x in ex.map(raw_zero, fakes) if x]
    print("fakes with zero hits:", sum(f["kind"] == "fake_opaque" for f in fakes_ok), "opaque,",
          sum(f["kind"] == "fake_comp" for f in fakes_ok), "compositional")

    def job(x):
        e = exposure(x["w"])
        return x | ({"exposure": e} if e else {"exposure": None})
    out = []
    with ThreadPoolExecutor(3) as ex:
        for i, x in enumerate(ex.map(job, real)):
            out.append(x)
            if i % 25 == 0:
                CACHE.write_text(json.dumps(cache))
                print(f"  counted {i}/{len(real)}", flush=True)
    CACHE.write_text(json.dumps(cache))
    for f in fakes_ok:
        f["exposure"] = {"raw": 0, "whole": 0}
    (ROOT / "data" / "words.json").write_text(json.dumps(out + fakes_ok, indent=1, ensure_ascii=False))
    print("failed counts:", sum(x["exposure"] is None for x in out))


if __name__ == "__main__":
    main()
