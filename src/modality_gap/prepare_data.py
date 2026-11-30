"""N images with 5 human captions each, plus deterministic text edits. GAP_DATA=coco (default) or flickr.

coco   : COCO Karpathy test split (data/raw/data/test-00000-of-00001.parquet), images fetched by URL
flickr : Flickr30k Karpathy 1k test split (nlphuji/flickr_1k_test_image_text_retrieval, in data/raw_flickr/)
Both: N=400 images sampled with random.Random(0), longest side resized to 512.

Edits (no LLM, so no paraphrase confound):
  orig        the human caption
  half        first half of its words (less visual information)
  plus_cap    caption + another caption of the SAME image (more visual information)
  plus_offtopic caption + a fixed non-visual sentence (more text, no visual information)
  lower       lowercased, punctuation removed (surface style only)
  template    "A photo of " + caption (prompt-style template)
  query       "Find me a picture of " + caption (search-query register)
  mismatch    a caption from a different image (wrong content, same style)
Output: <DATA>/items.json, <DATA>/images/<id>.jpg
"""
import csv
import io
import json
import random
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from .common import DATA, DATASET, IMAGES, ROOT

N = 400
OFFTOPIC = "I remember this from a long time ago."


def lower_first(s):
    return s[:1].lower() + s[1:] if s[:2] != s[:2].upper() else s


def clean(s):
    return re.sub(r"\s+", " ", s).strip().rstrip(".") + "."


def load_rows():
    """Rows with keys id, sentences, and either url or path."""
    if DATASET == "coco":
        import pyarrow.parquet as pq
        t = pq.read_table(ROOT / "data/raw/data/test-00000-of-00001.parquet").to_pylist()
        return [{"id": r["cocoid"], "sentences": r["sentences"], "url": r["url"]} for r in t]
    raw = ROOT / "data" / "raw_flickr"
    rows = []
    with open(raw / "test_1k_flickr.csv") as f:
        for r in csv.DictReader(f):
            rows.append({"id": r["filename"].removesuffix(".jpg"), "sentences": json.loads(r["raw"]),
                         "path": raw / "imgs" / "images_flickr_1k_test" / r["filename"]})
    return rows


def fetch(r):
    p = IMAGES / f"{r['id']}.jpg"
    if not p.exists():
        data = urllib.request.urlopen(r["url"], timeout=60).read() if "url" in r else r["path"].read_bytes()
        im = Image.open(io.BytesIO(data)).convert("RGB")
        im.thumbnail((512, 512))
        im.save(p, quality=90)
    return r["id"]


def main():
    t = load_rows()
    rng = random.Random(0)
    rows = rng.sample(t, N)
    IMAGES.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(fetch, rows))

    items = []
    for k, r in enumerate(rows):
        caps = [clean(c) for c in r["sentences"][:5]]
        for j, c in enumerate(caps):
            words = c.rstrip(".").split()
            other = caps[(j + 1) % len(caps)]
            mis_row = rows[(k + 1 + rng.randrange(N - 1)) % N]
            mis = clean(mis_row["sentences"][j % len(mis_row["sentences"])])
            items.append({
                "img": r["id"], "cap_idx": j, "n_words": len(words),
                "orig": c,
                "half": " ".join(words[: max(2, len(words) // 2)]) + ".",
                "plus_cap": c + " " + other,
                "plus_offtopic": c + " " + OFFTOPIC,
                "lower": re.sub(r"[^\w\s]", "", c).lower(),
                "template": "A photo of " + lower_first(c),
                "query": "Find me a picture of " + lower_first(c),
                "mismatch": mis,
            })
    (DATA / "items.json").write_text(json.dumps({"images": [r["id"] for r in rows], "items": items}, indent=1))
    print(DATASET, len(rows), "images,", len(items), "captions; example:", json.dumps(items[0], indent=1))


if __name__ == "__main__":
    main()
