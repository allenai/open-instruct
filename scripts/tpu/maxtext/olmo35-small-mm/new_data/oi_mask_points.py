#!/usr/bin/env python3
"""oi_mask_points.py ANNOTATIONS_DIR MASK_ZIP OUT_PARQUET: one on-object point per instance mask of Open Images (train).

For every mask in the archive (images whose id starts with the archive's hex digit), matched to its box row:
  px, py      the mask pixel farthest from the mask's edge (maximum of the distance transform), as fractions of the
              image width and height: a point well inside the object's visible part
  depth       that distance in pixels of the mask image (how thick the object is there)
  centre_in   whether the box centre lies on the mask
  clicks_in   whether the mean of the annotator's four extreme clicks lies on the mask (-1: box has no clicks)
plus the box (rounded to 4 decimals, the join key with the box table), its flags and the mask's share of the box.
Run with python -I (downloaded data).
"""
import sys, io, zipfile
import numpy as np, cv2, pandas as pd, pyarrow.csv as pacsv, pyarrow.compute as pc
from PIL import Image

ann, zpath, out = sys.argv[1:4]
digit = zpath.rsplit("-", 1)[1][0]
seg = pacsv.read_csv(ann + "/train-annotations-object-segmentation.csv", convert_options=pacsv.ConvertOptions(
    include_columns=["MaskPath", "ImageID", "LabelName", "BoxID", "BoxXMin", "BoxXMax", "BoxYMin", "BoxYMax"]))
seg = seg.filter(pc.starts_with(seg["ImageID"], digit)).to_pandas()
box = pacsv.read_csv(ann + "/oidv6-train-annotations-bbox.csv", convert_options=pacsv.ConvertOptions(include_columns=[
    "ImageID", "Source", "LabelName", "XMin", "XMax", "YMin", "YMax", "IsOccluded", "IsTruncated",
    "XClick1X", "XClick2X", "XClick3X", "XClick4X", "XClick1Y", "XClick2Y", "XClick3Y", "XClick4Y"]))
box = box.filter(pc.starts_with(box["ImageID"], digit)).to_pandas()
key = lambda i, l, a, b, c, d: (i, l, round(a, 4), round(b, 4), round(c, 4), round(d, 4))
info = {}
for r in box.itertuples():
    ok = r.Source == "xclick" and min(r.XClick1X, r.XClick2X, r.XClick3X, r.XClick4X) >= 0
    info[key(r.ImageID, r.LabelName, r.XMin, r.XMax, r.YMin, r.YMax)] = (
        (r.XClick1X + r.XClick2X + r.XClick3X + r.XClick4X) / 4 if ok else -1.0, (r.XClick1Y + r.XClick2Y + r.XClick3Y + r.XClick4Y) / 4 if ok else -1.0,
        r.IsOccluded, r.IsTruncated, r.Source)
z = zipfile.ZipFile(zpath); have = set(z.namelist())
rows = []
for r in seg.itertuples():
    if r.MaskPath not in have:
        continue
    m = (np.asarray(Image.open(io.BytesIO(z.read(r.MaskPath))).convert("L")) > 0).astype(np.uint8)
    H, W = m.shape
    if not m.any():
        continue
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = np.pad(m[y0:y1, x0:x1], 1)
    d = cv2.distanceTransform(crop, cv2.DIST_L2, 3)
    iy, ix = np.unravel_index(int(d.argmax()), d.shape)
    px, py = (x0 + ix - 1 + 0.5) / W, (y0 + iy - 1 + 0.5) / H
    at = lambda x, y: int(m[min(H - 1, max(0, int(y * H))), min(W - 1, max(0, int(x * W)))])
    k = key(r.ImageID, r.LabelName, r.BoxXMin, r.BoxXMax, r.BoxYMin, r.BoxYMax)
    c = info.get(k)
    bw, bh = max(r.BoxXMax - r.BoxXMin, 1e-6) * W, max(r.BoxYMax - r.BoxYMin, 1e-6) * H
    rows.append((r.ImageID, r.LabelName, k[2], k[3], k[4], k[5], float(px), float(py), float(d.max()), W, H,
                 at((r.BoxXMin + r.BoxXMax) / 2, (r.BoxYMin + r.BoxYMax) / 2),
                 at(c[0], c[1]) if c and c[0] >= 0 else -1, c[2] if c else -2, c[3] if c else -2, c[4] if c else "unmatched",
                 float(m.sum() / (bw * bh))))
df = pd.DataFrame(rows, columns=["image_id", "label", "xmin", "xmax", "ymin", "ymax", "px", "py", "depth", "mask_w", "mask_h",
                                 "centre_in", "clicks_in", "occluded", "truncated", "source", "mask_share"])
df.to_parquet(out)
print(zpath.rsplit("/", 1)[1], "masks", len(df), "unmatched", int((df.source == "unmatched").sum()), flush=True)
