#!/usr/bin/env python3
"""oi_point_candidates.py ANNOTATIONS_DIR MASK_ZIP OUT_PARQUET: which point derived from a manually drawn box (its four
extreme clicks: top, bottom, left, right, on the object's outline) most often lies on the object?

Per masked box of one archive, whether each candidate point lies on the mask:
  centre      box centre
  mean        mean of the four extreme clicks
  chord_x     crossing of the top-bottom chord and the left-right chord (inside a convex object); the mean if they miss
  mid_tb      midpoint of the top and bottom clicks;  mid_lr: midpoint of the left and right clicks
  top_in      the top click moved down by 10% of the box height;  bottom_in, left_in, right_in likewise
Open Images stores the clicks as XClick1..4 without saying which is which, so they are assigned by position here
(smallest y = top, largest y = bottom, smallest x = left, largest x = right). Run with python -I.
"""
import sys, io, zipfile
import numpy as np, pandas as pd, pyarrow.csv as pacsv, pyarrow.compute as pc
from PIL import Image

ann, zpath, out = sys.argv[1:4]
digit = zpath.rsplit("-", 1)[1][0]
seg = pacsv.read_csv(ann + "/train-annotations-object-segmentation.csv", convert_options=pacsv.ConvertOptions(
    include_columns=["MaskPath", "ImageID", "LabelName", "BoxXMin", "BoxXMax", "BoxYMin", "BoxYMax"]))
seg = seg.filter(pc.starts_with(seg["ImageID"], digit)).to_pandas()
box = pacsv.read_csv(ann + "/oidv6-train-annotations-bbox.csv", convert_options=pacsv.ConvertOptions(include_columns=[
    "ImageID", "Source", "LabelName", "XMin", "XMax", "YMin", "YMax", "IsOccluded", "IsTruncated",
    "XClick1X", "XClick2X", "XClick3X", "XClick4X", "XClick1Y", "XClick2Y", "XClick3Y", "XClick4Y"]))
box = box.filter(pc.and_(pc.starts_with(box["ImageID"], digit), pc.equal(box["Source"], "xclick"))).to_pandas()
key = lambda i, l, a, b, c, d: (i, l, round(a, 4), round(b, 4), round(c, 4), round(d, 4))
info = {key(r.ImageID, r.LabelName, r.XMin, r.XMax, r.YMin, r.YMax): (np.array([[r.XClick1X, r.XClick1Y], [r.XClick2X, r.XClick2Y], [r.XClick3X, r.XClick3Y], [r.XClick4X, r.XClick4Y]]), r.IsOccluded, r.IsTruncated)
        for r in box.itertuples() if min(r.XClick1X, r.XClick2X, r.XClick3X, r.XClick4X) >= 0}

def cross(p1, p2, p3, p4):
    d = (p2[0] - p1[0]) * (p4[1] - p3[1]) - (p2[1] - p1[1]) * (p4[0] - p3[0])
    if abs(d) < 1e-12: return None
    t = ((p3[0] - p1[0]) * (p4[1] - p3[1]) - (p3[1] - p1[1]) * (p4[0] - p3[0])) / d
    u = ((p3[0] - p1[0]) * (p2[1] - p1[1]) - (p3[1] - p1[1]) * (p2[0] - p1[0])) / d
    return (p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])) if 0 <= t <= 1 and 0 <= u <= 1 else None

z = zipfile.ZipFile(zpath); have = set(z.namelist()); rows = []
for r in seg.itertuples():
    c = info.get(key(r.ImageID, r.LabelName, r.BoxXMin, r.BoxXMax, r.BoxYMin, r.BoxYMax))
    if c is None or r.MaskPath not in have: continue
    m = np.asarray(Image.open(io.BytesIO(z.read(r.MaskPath))).convert("L")) > 0
    H, W = m.shape
    at = lambda p: int(m[min(H - 1, max(0, int(p[1] * H))), min(W - 1, max(0, int(p[0] * W)))])
    k = c[0]; w, h = r.BoxXMax - r.BoxXMin, r.BoxYMax - r.BoxYMin
    top, bot, left, right = k[k[:, 1].argmin()], k[k[:, 1].argmax()], k[k[:, 0].argmin()], k[k[:, 0].argmax()]
    mean = k.mean(0); x = cross(top, bot, left, right)
    rows.append((r.LabelName, c[1], c[2], w * h, at(((r.BoxXMin + r.BoxXMax) / 2, (r.BoxYMin + r.BoxYMax) / 2)), at(mean), at(x if x else mean), int(x is not None),
                 at((top + bot) / 2), at((left + right) / 2), at((top[0], top[1] + 0.1 * h)), at((bot[0], bot[1] - 0.1 * h)), at((left[0] + 0.1 * w, left[1])), at((right[0] - 0.1 * w, right[1]))))
df = pd.DataFrame(rows, columns=["label", "occluded", "truncated", "area", "centre", "mean", "chord_x", "chords_cross", "mid_tb", "mid_lr", "top_in", "bottom_in", "left_in", "right_in"])
df.to_parquet(out)
print("boxes", len(df))
for c in ["centre", "mean", "chord_x", "mid_tb", "mid_lr", "top_in", "bottom_in", "left_in", "right_in"]:
    print("%-10s on mask %.1f%%   not occluded %.1f%%   occluded %.1f%%" % (c, 100 * df[c].mean(), 100 * df[df.occluded == 0][c].mean(), 100 * df[df.occluded == 1][c].mean()))
print("chords cross in %.1f%% of boxes; where they cross, the crossing is on the mask in %.1f%%" % (100 * df.chords_cross.mean(), 100 * df[df.chords_cross == 1].chord_x.mean()))
print("occluded share %.1f%%" % (100 * (df.occluded == 1).mean()))
