#!/usr/bin/env python3
"""Find questions whose count is probably too low: the detector sees objects of the class that Open Images did not box.

  oi_count_completeness.py WORK_DIR RULES_DIR DETECTOR_CONFIG_JSON

For every candidate (image, class) pair (WORK_DIR/candidate_pairs.parquet, candidate_boxes.parquet; detections in
WORK_DIR/detections/*.parquet) whose class has detector counterparts (RULES_DIR/detector_classes.json):
the detections of those classes (score >= 0.2) are de-duplicated across classes (IoU >= 0.6 keeps the stronger one)
and matched one to one to the class's Open Images boxes, best overlap first: IoU >= 0.5, then IoU >= 0.3 or one box
at least 0.7 inside the other (the two often disagree on an object's extent). A detection left over is an "extra",
unless it holds the centres of two or more annotated boxes (a box around a group). Writes WORK_DIR/completeness_pairs.parquet (one row per checked pair: the scores of its two strongest
extras, with how much of each lies inside an annotated box, and how many annotated boxes no detection matched) and
WORK_DIR/completeness_extras.parquet (every extra, for looking at). The thresholds are applied by the selection.
"""
import sys, json, glob
import numpy as np, pandas as pd

work, rules, det_cfg = sys.argv[1:4]
det_dir = work + "/detections"
outside_share = json.load(open(rules + "/rules.json"))["completeness"]["outside_share"]
names = json.load(open(det_cfg))["id2label"]; idx = {v: int(k) for k, v in names.items()}
cmap = {k: sorted(idx[v] for v in vs) for k, vs in json.load(open(rules + "/detector_classes.json"))["classes"].items()}
pairs = pd.read_parquet(work + "/candidate_pairs.parquet"); boxes = pd.read_parquet(work + "/candidate_boxes.parquet")
det = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(det_dir + "/*.parquet"))], ignore_index=True)
print("detections %d on %d pictures" % (len(det), det.image_id.nunique()), flush=True)
det_by_img = {k: g[["cls", "score", "x0", "y0", "x1", "y1"]].to_numpy() for k, g in det.groupby("image_id")}
box_by_pair = {k: g[["XMin", "YMin", "XMax", "YMax"]].to_numpy() for k, g in boxes.groupby(["image_id", "label"])}
seen = set(det.image_id)


def overlaps(d, b):
    """d: (k, 4), b: (m, 4) as x0, y0, x1, y1. Returns IoU (k, m) and the intersection over the smaller box (k, m)."""
    iw = np.clip(np.minimum(d[:, None, 2], b[None, :, 2]) - np.maximum(d[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(d[:, None, 3], b[None, :, 3]) - np.maximum(d[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    ad = ((d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1]))[:, None]; ab = ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None, :]
    return inter / (ad + ab - inter + 1e-9), inter / (np.minimum(ad, ab) + 1e-9)


def greedy(score, ok, free_d, free_b, matched):
    """Match detections to boxes one to one, best overlap first, where ok allows it."""
    s = np.where(ok & free_d[:, None] & free_b[None, :], score, -1.0)
    while s.size:
        j, k = np.unravel_index(np.argmax(s), s.shape)
        if s[j, k] < 0: break
        free_d[j] = False; free_b[k] = False; matched[j] = k; s[j, :] = -1.0; s[:, k] = -1.0


rows, extras = [], []
for r in pairs.itertuples():
    cls = cmap.get(r.name)
    if cls is None or r.image_id not in seen: continue
    d = det_by_img[r.image_id]; d = d[np.isin(d[:, 0], cls)]; d = d[np.argsort(-d[:, 1])]
    keep = []
    for j in range(len(d)):                      # de-duplicate across the mapped classes: IoU >= 0.6 keeps the stronger one
        if not keep or overlaps(d[j:j + 1, 2:], d[keep, 2:])[0].max() < 0.6: keep.append(j)
    d = d[keep]; b = box_by_pair[(r.image_id, r.label)]
    free_d = np.ones(len(d), bool); free_b = np.ones(len(b), bool); matched = {}
    if len(d):
        iou, small = overlaps(d[:, 2:], b)
        greedy(iou, iou >= 0.5, free_d, free_b, matched)                                   # the clear matches first
        greedy(np.maximum(iou, 0.999 * small * (small >= 0.7)), (iou >= 0.3) | (small >= 0.7), free_d, free_b, matched)
        # a box drawn around several annotated objects (a bouquet, a row of flags) is not a missed object
        cx = (b[:, 0] + b[:, 2]) / 2; cy = (b[:, 1] + b[:, 3]) / 2
        inside = ((cx[None, :] >= d[:, None, 2]) & (cx[None, :] <= d[:, None, 4]) & (cy[None, :] >= d[:, None, 3]) & (cy[None, :] <= d[:, None, 5])).sum(1)
    ex = []
    for j in np.where(free_d)[0]:
        if inside[j] >= 2: continue
        ex.append((float(d[j, 1]), float(small[j].max()), float(iou[j].max()), int(d[j, 0])) + tuple(float(x) for x in d[j, 2:]))
    for e in ex: extras.append((r.image_id, r.label) + e)
    rows.append((r.image_id, r.label, r.name, int(r.n), max([e[0] for e in ex], default=0.0),
                 max([e[0] for e in ex if e[1] < outside_share], default=0.0), len(ex), int(free_b.sum())))
P = pd.DataFrame(rows, columns=["image_id", "label", "name", "n", "extra_any", "extra_outside", "extras", "boxes_unmatched"])
P.to_parquet(work + "/completeness_pairs.parquet")
pd.DataFrame(extras, columns=["image_id", "label", "score", "inside", "iou", "cls", "x0", "y0", "x1", "y1"]).to_parquet(work + "/completeness_extras.parquet")
print("pairs checked %d of %d; annotated boxes the detector matched: %.1f%%" % (len(P), len(pairs), 100 * (1 - P.boxes_unmatched.sum() / P.n.sum())))
