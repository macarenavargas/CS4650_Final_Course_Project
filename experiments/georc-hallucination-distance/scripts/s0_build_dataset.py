"""Build scenes.jsonl from the raw GeoRC download.

One record per scene (game x round) with: image path, country code, lat/lng, all expert chains for
that round, the paraphrased and hallucinated chains, and two random-chain controls drawn from other
scenes' expert chains (same country / different country). Also writes downscaled JPEG images.
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
RAW = ROOT / CFG["dataset"]["raw_dir"]
OUT = ROOT / "data"
ROUND_RE = re.compile(r"^\s*[#*]*\s*Round\s*([1-5])\s*[:*]*\s*$", re.I | re.M)


def split_rounds(text: str) -> dict[int, str]:
    """Split an expert file into {round: chain}. Returns {} if there are no round headers."""
    marks = list(ROUND_RE.finditer(text))
    out = {}
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        out[int(m.group(1))] = text[m.end():end].strip()
    return out


def normalize(text: str) -> str:
    """Remove formatting cues so conditions differ only in content."""
    lines = []
    for ln in text.splitlines():
        ln = re.sub(r"^\s*(?:[-*•]+|\d+[.)])\s*", "", ln)       # bullets / numbering
        ln = ln.replace("**", "").replace("__", "").replace("#", "")
        ln = ln.strip()
        if not ln or re.fullmatch(r"(?i)conclusion:?", ln):
            continue
        if not re.search(r"[.!?]$", ln):
            ln += "."
        lines.append(ln)
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def main():
    games = sorted(p for p in RAW.iterdir() if p.is_dir() and not p.name.startswith("."))
    scenes, issues = [], Counter()
    for g in games:
        meta_p = g / f"{g.name}_rounds_metadata.json"
        if not meta_p.exists():
            issues["no_metadata"] += 1
            continue
        meta = json.loads(meta_p.read_text())
        experts = {}
        for ef in sorted(g.glob("Human_Expert_*.txt")):
            k = int(re.search(r"_(\d+)\.txt$", ef.name).group(1))
            rounds = split_rounds(ef.read_text(errors="replace"))
            if len(rounds) != 5:
                issues[f"expert_file_rounds={len(rounds)}"] += 1
            experts[k] = rounds
        for r in range(1, 6):
            img = g / f"{g.name}_{r}.png"
            hal = g / f"hallucinated_reasoning_chain_{r}.txt"
            par = g / f"paraphrased_reasoning_chain_{r}.txt"
            exp = {k: v[r] for k, v in experts.items() if v.get(r)}
            missing = [n for n, ok in [("image", img.exists()), ("hallucinated", hal.exists()),
                                       ("paraphrased", par.exists()), ("expert", bool(exp))] if not ok]
            if missing:
                issues["missing:" + ",".join(missing)] += 1
                continue
            m = meta[r - 1]
            scenes.append({
                "scene_id": f"{g.name}_{r}", "game": g.name, "round": r,
                "country": m.get("streakLocationCode"), "lat": m["lat"], "lng": m["lng"],
                "image_raw": str(img.relative_to(ROOT)),
                "expert_raw": exp, "hallucinated_raw": hal.read_text(errors="replace").strip(),
                "paraphrased_raw": par.read_text(errors="replace").strip(),
            })

    # Controls: other scenes' primary expert chains
    rng = random.Random(CFG["seed"])
    by_country = defaultdict(list)
    for s in scenes:
        by_country[s["country"]].append(s["scene_id"])
    for s in scenes:
        same = [x for x in by_country[s["country"]] if x != s["scene_id"]]
        diff = [x["scene_id"] for x in scenes if x["country"] != s["country"]]
        s["same_country_src"] = rng.choice(same) if same else None
        s["diff_country_src"] = rng.choice(diff)

    # Normalized texts + downscaled images
    img_dir = OUT / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    ms, q = CFG["image"]["max_side"], CFG["image"]["jpeg_quality"]
    for s in scenes:
        s["expert"] = {k: normalize(v) for k, v in s["expert_raw"].items()}
        s["expert_primary_k"] = min(s["expert"])
        s["hallucinated"] = normalize(s["hallucinated_raw"])
        s["paraphrased"] = normalize(s["paraphrased_raw"])
        # Length-matched hallucinated chain: leading sentences up to the primary expert's word count.
        target = len(s["expert"][s["expert_primary_k"]].split())
        sents, acc = re.split(r"(?<=[.!?])\s+", s["hallucinated"]), []
        for sent in sents:
            if acc and len(" ".join(acc + [sent]).split()) > target:
                break
            acc.append(sent)
        s["hallucinated_trunc"] = " ".join(acc)
        dst = img_dir / f"{s['scene_id']}.jpg"
        if not dst.exists():
            im = Image.open(ROOT / s["image_raw"]).convert("RGB")
            s["image_orig_size"] = im.size
            im.thumbnail((ms, ms), Image.LANCZOS)
            im.save(dst, "JPEG", quality=q)
        s["image"] = str(dst.relative_to(ROOT))

    with open(OUT / "scenes.jsonl", "w") as f:
        for s in scenes:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    n_exp = Counter(len(s["expert"]) for s in scenes)
    words = lambda t: len(t.split())
    import statistics as st
    print(f"games: {len(games)}, scenes: {len(scenes)}, countries: {len(by_country)}")
    print("issues:", dict(issues))
    print("experts per scene:", dict(n_exp))
    print("scenes without a same-country control:", sum(s["same_country_src"] is None for s in scenes))
    for key in ["expert", "paraphrased", "hallucinated", "hallucinated_trunc"]:
        ws = [words(s[key][s["expert_primary_k"]]) if key == "expert" else words(s[key]) for s in scenes]
        print(f"{key:13s} words: median {st.median(ws)}, IQR {st.quantiles(ws, n=4)[0]:.0f}-{st.quantiles(ws, n=4)[2]:.0f}")


if __name__ == "__main__":
    sys.exit(main())
