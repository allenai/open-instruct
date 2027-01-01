#!/usr/bin/env python3
"""oi_count_view.py SOURCE_DIR OUT_PNG [N=12] [SEED=0] [MIN_COUNT=0] [zero]: a contact sheet of N rows of the counting set
with every annotation's points drawn (one colour per annotation) and its label and count written on the tile. With
MIN_COUNT, only rows with an annotation of at least that count; with "zero", only rows that have a zero-count
annotation. For looking at the data before it is given a share. Run with python -I."""
import sys, random
from PIL import Image, ImageDraw
from datasets import load_from_disk

src, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 12
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
min_count = int(sys.argv[5]) if len(sys.argv) > 5 else 0
only_zero = len(sys.argv) > 6 and sys.argv[6] == "zero"
ds = load_from_disk(src + "/dataset")["train"]
idx = list(range(len(ds))); random.Random(seed).shuffle(idx)
COL = [(255, 40, 40), (40, 120, 255), (30, 200, 60), (255, 170, 0)]
cols = 4; rows = -(-n // cols); cell = 500
sheet = Image.new("RGB", (cols * cell, rows * cell), (40, 40, 40)); k = 0
for i in idx:
    if k >= n: break
    r = ds[i]
    if max(a["count"] for a in r["points"]) < min_count: continue
    if only_zero and min(a["count"] for a in r["points"]) > 0: continue
    im = Image.open(r["image"]).convert("RGB"); W, H = im.size
    s = min((cell - 10) / W, (cell - 10) / H); im = im.resize((int(W * s), int(H * s))); d = ImageDraw.Draw(im)
    desc = []
    for j, a in enumerate(r["points"]):
        c = COL[j % len(COL)]
        for x, y in a["points"]:
            d.ellipse([x * s - 6, y * s - 6, x * s + 6, y * s + 6], outline=c, width=3)
            d.ellipse([x * s - 1, y * s - 1, x * s + 1, y * s + 1], fill=c)
        desc.append("%s=%d(%s)" % (a["label"], a["count"], "red blue green orange".split()[j % 4]))
    for j, line in enumerate(["#%d" % k] + desc):
        d.rectangle([4, 4 + 13 * j, 10 + 7 * len(line), 17 + 13 * j], fill=(0, 0, 0))
        d.text((6, 4 + 13 * j), line, fill=(255, 255, 0) if j == 0 else COL[(j - 1) % len(COL)])
    sheet.paste(im, ((k % cols) * cell + 5, (k // cols) * cell + 5))
    print("[%d] %s  %s" % (k, r["image"].rsplit("/", 1)[-1], "; ".join(desc)))
    k += 1
sheet.save(out); print("saved", out, sheet.size)
