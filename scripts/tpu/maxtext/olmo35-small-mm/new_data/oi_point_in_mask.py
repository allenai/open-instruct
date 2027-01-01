#!/usr/bin/env python3
"""oi_point_in_mask.py ANNOTATIONS_DIR MASK_ZIP OUT_JSON: how often does a point derived from a box lie on the object?

For every instance mask in one of Open Images' training mask archives (the images whose id starts with the archive's
hex digit), matched to its manually drawn box, test two candidate points against the mask:
  centre    the centre of the box
  clicks    the mean of the four extreme clicks the annotator placed on the object's outline (top, bottom, left, right)
Prints and saves the in-mask rate per class. Masks exist only for boxes larger than 40x80 px of 350 classes, so the
rates describe those. Run with python -I (downloaded data).
"""
import sys, io, json, zipfile, collections
import numpy as np, pyarrow.csv as pacsv, pyarrow.compute as pc
from PIL import Image

ann, zpath, out = sys.argv[1:4]
digit = zpath.rsplit("-", 1)[1][0]
names = dict(l.rstrip("\n").split(",", 1) for l in open(ann + "/oidv7-class-descriptions-boxable.csv"))
seg = pacsv.read_csv(ann + "/train-annotations-object-segmentation.csv", convert_options=pacsv.ConvertOptions(
    include_columns=["MaskPath", "ImageID", "LabelName", "BoxXMin", "BoxXMax", "BoxYMin", "BoxYMax"]))
seg = seg.filter(pc.starts_with(seg["ImageID"], digit)).to_pandas()
box = pacsv.read_csv(ann + "/oidv6-train-annotations-bbox.csv", convert_options=pacsv.ConvertOptions(include_columns=[
    "ImageID", "Source", "LabelName", "XMin", "XMax", "YMin", "YMax", "XClick1X", "XClick2X", "XClick3X", "XClick4X", "XClick1Y", "XClick2Y", "XClick3Y", "XClick4Y"]))
box = box.filter(pc.and_(pc.starts_with(box["ImageID"], digit), pc.equal(box["Source"], "xclick"))).to_pandas()
key = lambda i, l, a, b, c, d: (i, l, round(a, 4), round(b, 4), round(c, 4), round(d, 4))
clicks = {key(r.ImageID, r.LabelName, r.XMin, r.XMax, r.YMin, r.YMax): ((r.XClick1X + r.XClick2X + r.XClick3X + r.XClick4X) / 4, (r.XClick1Y + r.XClick2Y + r.XClick3Y + r.XClick4Y) / 4,
          min(r.XClick1X, r.XClick2X, r.XClick3X, r.XClick4X) >= 0) for r in box.itertuples()}
print("masks in this archive's images: %d; manual boxes: %d" % (len(seg), len(box)), flush=True)
z = zipfile.ZipFile(zpath); have = set(z.namelist())
stat = collections.defaultdict(lambda: [0, 0, 0, 0])   # masks, matched to a manual box with clicks, centre in, clicks in
for r in seg.itertuples():
    if r.MaskPath not in have: continue
    m = np.asarray(Image.open(io.BytesIO(z.read(r.MaskPath))).convert("L")) > 0
    H, W = m.shape
    s = stat[r.LabelName]; s[0] += 1
    c = clicks.get(key(r.ImageID, r.LabelName, r.BoxXMin, r.BoxXMax, r.BoxYMin, r.BoxYMax))
    if c is None or not c[2]: continue
    s[1] += 1
    cx, cy = (r.BoxXMin + r.BoxXMax) / 2, (r.BoxYMin + r.BoxYMax) / 2
    px = lambda x, y: m[min(H - 1, max(0, int(y * H))), min(W - 1, max(0, int(x * W)))]
    s[2] += bool(px(cx, cy)); s[3] += bool(px(c[0], c[1]))
tot = np.array(list(stat.values())).sum(0)
print("all classes: masks %d, matched %d, centre in mask %.1f%%, click mean in mask %.1f%%" % (tot[0], tot[1], 100 * tot[2] / tot[1], 100 * tot[3] / tot[1]))
rows = sorted(((names.get(k, k), *v) for k, v in stat.items()), key=lambda x: -x[2])
json.dump(rows, open(out, "w"))
for n, a, b, c, d in rows[:45]:
    print("%-22s matched %6d  centre %.1f%%  clicks %.1f%%" % (n, b, 100 * c / max(b, 1), 100 * d / max(b, 1)))
