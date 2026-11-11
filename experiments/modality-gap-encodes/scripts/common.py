"""Dataset switch shared by all scripts: set GAP_DATA=coco (default) or GAP_DATA=flickr.

coco   : data/items.json, data/images/, results/            (original pilot; paths unchanged)
flickr : data/flickr/items.json, data/flickr/images/, results/flickr/
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = os.environ.get("GAP_DATA", "coco")
assert DATASET in ("coco", "flickr"), DATASET
DATA = ROOT / "data" if DATASET == "coco" else ROOT / "data" / DATASET
RES = ROOT / "results" if DATASET == "coco" else ROOT / "results" / DATASET
IMAGES = DATA / "images"
