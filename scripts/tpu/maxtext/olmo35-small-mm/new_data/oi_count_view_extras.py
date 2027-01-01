#!/usr/bin/env python3
"""Contact sheet for judging the completeness check: the class's Open Images boxes (green) and the detector's extras (red, with score).

  oi_count_view_extras.py WORK_DIR IMAGES_DIR OUT_PNG LOW HIGH [N] [SEED] [CLASS|-] [MIN_N] [MIN_SHOW] [--outside] [--selected] [--machine]

Draws N random checked pairs whose strongest extra has a score in [LOW, HIGH); extras under MIN_SHOW (default LOW) are not drawn.
"""
import sys, os
import pandas as pd
from PIL import Image, ImageDraw

a = [x for x in sys.argv[1:] if not x.startswith("--")] + [x for x in sys.argv[1:] if x.startswith("--")]
work, images, out, lo, hi = a[0], a[1], a[2], float(a[3]), float(a[4])
n = int(a[5]) if len(a) > 5 else 12; seed = int(a[6]) if len(a) > 6 else 0
cls = a[7] if len(a) > 7 and a[7] != "-" else None; min_n = int(a[8]) if len(a) > 8 else 1
show = float(a[9]) if len(a) > 9 else lo
P = pd.read_parquet(work + "/completeness_pairs.parquet"); E = pd.read_parquet(work + "/completeness_extras.parquet")
B = pd.read_parquet(work + "/candidate_boxes.parquet")
col = "extra_outside" if "--outside" in a else "extra_any"
if "--selected" in a:                       # only pairs of the final selection (optionally those with a verified machine box)
    S = pd.read_parquet(work + "/selected_pairs.parquet")
    if "--machine" in a: S = S[S.n_activemil > 0]
    P = P.merge(S[["image_id", "label"]], on=["image_id", "label"], how="inner")
s = P[(P[col] >= lo) & (P[col] < hi) & (P.n >= min_n)]
if cls: s = s[s.name == cls]
print("pairs in the band: %d" % len(s))
s = s.sample(min(n, len(s)), random_state=seed)
cell = 520; cols = 4; rows = (len(s) + cols - 1) // cols
sheet = Image.new("RGB", (cols * cell, rows * cell), (40, 40, 40))
for k, r in enumerate(s.itertuples()):
    im = Image.open(os.path.join(images, r.image_id[:2], r.image_id + ".jpg")).convert("RGB"); W, H = im.size
    f = min((cell - 8) / W, (cell - 8) / H); im = im.resize((int(W * f), int(H * f))); w, h = im.size; d = ImageDraw.Draw(im)
    for b in B[(B.image_id == r.image_id) & (B.label == r.label)].itertuples():
        d.rectangle([b.XMin * w, b.YMin * h, b.XMax * w, b.YMax * h], outline=(0, 255, 0), width=2)
    ex = E[(E.image_id == r.image_id) & (E.label == r.label) & (E.score >= show)]
    for e in ex.itertuples():
        d.rectangle([e.x0 * w, e.y0 * h, e.x1 * w, e.y1 * h], outline=(255, 0, 0), width=2)
        d.rectangle([e.x0 * w, e.y0 * h, e.x0 * w + 24, e.y0 * h + 11], fill=(255, 0, 0)); d.text((e.x0 * w + 1, e.y0 * h), "%.2f" % e.score, fill=(255, 255, 255))
    t = "#%d %s n=%d extras=%d" % (k, r.name, r.n, len(ex))
    d.rectangle([0, 0, 7 * len(t) + 6, 13], fill=(0, 0, 0)); d.text((3, 1), t, fill=(255, 255, 0))
    sheet.paste(im, ((k % cols) * cell + 4, (k // cols) * cell + 4))
    print(k, r.image_id, r.name, "n=%d" % r.n, "extras %s" % [round(x, 2) for x in sorted(ex.score, reverse=True)])
sheet.save(out)
