#!/usr/bin/env python3
"""Choose the (image, class) pairs of the H325 counting set, in two steps.

  oi_count_select.py candidates ANNOTATIONS_DIR WORK_DIR RULES_DIR
      applies the pair and image rules (RULES_DIR/rules.json, classes_checked.json, conflicts.json, labels.json) to
      WORK_DIR/pairs.parquet and writes the candidates: candidate_pairs.parquet, candidate_boxes.parquet (one row per
      box, with the annotator's clicks where there are any and the Open Images mask point where the box has a mask)
      and candidate_images.txt (the pictures to download).
  oi_count_select.py final ANNOTATIONS_DIR WORK_DIR RULES_DIR
      keeps the candidates that pass the completeness check (WORK_DIR/completeness_pairs.parquet, written by
      oi_count_completeness.py from the detector's output), applies the count targets and class caps, adds the
      zero-count questions, and writes selected_pairs.parquet, selected_boxes.parquet, selected_zero.parquet and
      selected_images.txt.

Every draw is a fixed hash of (seed, image, class), so a pair's place in the order does not depend on which other
pairs qualify. Nothing is downloaded or written for training here. Run with python -I.
"""
import sys, json, csv, glob, collections, hashlib
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.csv as pacsv, pyarrow.compute as pc, pyarrow.parquet as pq

mode, ann, work, rules_dir = sys.argv[1:5]
R = json.load(open(rules_dir + "/rules.json"))
labels = json.load(open(rules_dir + "/labels.json"))
checked = set(json.load(open(rules_dir + "/classes_checked.json"))["classes"])
names = {r[0]: r[1] for r in csv.reader(open(ann + "/oidv7-class-descriptions-boxable.csv")) if r[0].startswith("/m/")}
mid = {v: k for k, v in names.items()}
lo, hi = R["pair"]["count_range"]


def key(*parts):
    """A fixed pseudo-random number in [0, 1) per (seed, parts)."""
    return int.from_bytes(hashlib.sha256((str(R["seed"]) + ":" + ":".join(parts)).encode()).digest()[:8], "big") / 2.0 ** 64


def related_classes():
    """For every class: its ancestors and descendants, and the classes conflicts.json pairs with it."""
    H = json.load(open(ann + "/bbox_labels_600_hierarchy.json")); children = collections.defaultdict(set)

    def walk(node):
        for k in ("Subcategory", "Part"):
            for c in node.get(k, []):
                if k == "Subcategory": children[node["LabelName"]].add(c["LabelName"])
                walk(c)
    walk(H); desc = {}

    def descendants(m):
        if m not in desc:
            d = set()
            for c in children.get(m, ()): d |= {c} | descendants(c)
            desc[m] = d
        return desc[m]
    rel = {m: set(descendants(m)) for m in names}
    for m in names:
        for d in descendants(m): rel[d].add(m)
    for x, y in json.load(open(rules_dir + "/conflicts.json"))["pairs"]:
        rel[mid[x]].add(mid[y]); rel[mid[y]].add(mid[x])
    return rel


def capped(pool, budget):
    """The first `budget` pairs in hash order, no class above its cap share of the budget ("all": every pair)."""
    if budget == "all": return pool
    budget = int(budget); parts = []
    for name, g in pool.groupby("name"):
        cap = int(np.ceil(budget * (R["class_cap_share_people"] if name == "Person" else R["class_cap_share"])))
        parts.append(g.sort_values("r").head(cap))
    return pd.concat(parts).sort_values("r").head(budget) if parts else pool


related = related_classes()
p = pq.read_table(work + "/pairs.parquet").to_pandas()
boxed = p.groupby("image_id")["label"].agg(set).to_dict()

if mode == "candidates":
    info = pacsv.read_csv(ann + "/train-images-boxable-with-rotation.csv", convert_options=pacsv.ConvertOptions(include_columns=["ImageID", "Rotation"]),
                          parse_options=pacsv.ParseOptions(newlines_in_values=True)).to_pandas()
    upright = set(info.ImageID[info.Rotation == 0.0])
    src_ok = (p.n_xclick + p.n_activemil == p.n) if set(R["pair"]["box_sources"]) == {"xclick", "activemil"} else (p.n_xclick == p.n)
    ok = (src_ok & (p.n_group == 0) & (p.n_depiction == 0) & (p.n_inside == 0) & (p.n_unknown_attr == 0) & (p.n >= lo) & (p.n <= hi)
          & (p.min_side >= R["pair"]["min_box_side"]) & p.label.map(names).isin(checked) & p.image_id.isin(upright))
    c = p[ok].copy()
    c = c[[not (related[l] & boxed[i]) for i, l in zip(c.image_id.values, c.label.values)]]
    print("pairs %d -> pass the pair and image rules %d (images %d, classes %d)" % (len(p), len(c), c.image_id.nunique(), c.label.nunique()))
    c["name"] = c.label.map(names); c["count_label"] = c.name.map(labels)
    c["r"] = [key(i, l) for i, l in zip(c.image_id.values, c.label.values)]
    avail = c.groupby("n").size().to_dict()
    s = pd.concat([capped(c[c.n == k], R["candidates_by_count"][str(k)]) for k in range(lo, hi + 1)], ignore_index=True)
    s[["image_id", "label", "name", "count_label", "n", "n_xclick", "n_activemil", "r"]].to_parquet(work + "/candidate_pairs.parquet")
    # the boxes of the candidates
    mp = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(work + "/mask_points/*.parquet"))], ignore_index=True)
    want = set(zip(s.image_id, s.label))
    b = pacsv.read_csv(ann + "/oidv6-train-annotations-bbox.csv", convert_options=pacsv.ConvertOptions(include_columns=[
        "ImageID", "Source", "LabelName", "XMin", "XMax", "YMin", "YMax", "IsOccluded", "IsTruncated",
        "XClick1X", "XClick2X", "XClick3X", "XClick4X", "XClick1Y", "XClick2Y", "XClick3Y", "XClick4Y"]))
    b = b.filter(pc.is_in(b["ImageID"], value_set=pa.array(sorted(set(s.image_id)), pa.string()))).to_pandas()
    b = b[[(i, l) in want for i, l in zip(b.ImageID.values, b.LabelName.values)]].rename(columns={"ImageID": "image_id", "LabelName": "label"})
    for col, src in (("xmin", "XMin"), ("xmax", "XMax"), ("ymin", "YMin"), ("ymax", "YMax")):
        b[col] = b[src].round(4)
    clicks = ["XClick1X", "XClick2X", "XClick3X", "XClick4X", "XClick1Y", "XClick2Y", "XClick3Y", "XClick4Y"]
    b.loc[b.Source != "xclick", clicks] = np.nan           # a verified machine box has no clicks
    b["click_x"] = b[clicks[:4]].mean(axis=1).fillna((b.XMin + b.XMax) / 2); b["click_y"] = b[clicks[4:]].mean(axis=1).fillna((b.YMin + b.YMax) / 2)
    b = b.merge(mp[["image_id", "label", "xmin", "xmax", "ymin", "ymax", "px", "py", "depth"]].drop_duplicates(["image_id", "label", "xmin", "xmax", "ymin", "ymax"]),
                on=["image_id", "label", "xmin", "xmax", "ymin", "ymax"], how="left")
    b[["image_id", "label", "Source", "XMin", "XMax", "YMin", "YMax", "IsOccluded", "IsTruncated", "click_x", "click_y"] + clicks + ["px", "py", "depth"]].to_parquet(work + "/candidate_boxes.parquet")
    imgs = sorted(set(s.image_id)); open(work + "/candidate_images.txt", "w").write("\n".join(imgs) + "\n")
    v = s.n.values
    print("candidates %d on %d images; classes %d; with a verified machine box %d" % (len(s), len(imgs), s.name.nunique(), int((s.n_activemil > 0).sum())))
    print("by count (candidates/eligible): " + " ".join("%d:%d/%d" % (k, (v == k).sum(), avail.get(k, 0)) for k in range(lo, hi + 1)))
    print("boxes %d; with an Open Images mask %.1f%%" % (len(b), 100 * b.px.notna().mean()))
    sys.exit(0)

assert mode == "final", mode
C = R["completeness"]
s = pd.read_parquet(work + "/candidate_pairs.parquet")
q = pd.read_parquet(work + "/completeness_pairs.parquet")[["image_id", "label", "extra_any", "extra_outside", "boxes_unmatched"]]
s = s.merge(q, on=["image_id", "label"], how="left")
n_cand = len(s); unchecked = int(s.extra_any.isna().sum())
s = s[s.extra_any.notna()]
incomplete = (s.extra_any >= C["strong_extra"]) | (s.extra_outside >= C["outside_extra"])
print("candidates %d; not checked (no detections for the picture) %d; an extra object found %d (%.1f%%); verified %d"
      % (n_cand, unchecked, int(incomplete.sum()), 100 * incomplete.mean(), int((~incomplete).sum())))
ver = s[~incomplete]
avail = ver.groupby("n").size().to_dict()
sel = []
for k in range(lo, hi + 1):
    pool = ver[ver.n == k]; t = R["targets_by_count"][str(k)]
    sel.append(capped(pool, len(pool) if t == "all" else min(int(t), len(pool))))
s = pd.concat(sel, ignore_index=True)
s["rank"] = s.groupby("image_id")["r"].rank(method="first")
s = s[s["rank"] <= R["max_positive_labels_per_image"]].drop(columns=["rank"])
s[["image_id", "label", "name", "count_label", "n", "n_xclick", "n_activemil", "r"]].to_parquet(work + "/selected_pairs.parquet")
imgs = sorted(set(s.image_id))

# zero-count questions: a checked class that a person verified absent from a selected picture, that no related class
# contradicts, and of which the detector sees nothing
Z = R["zero"]
lab = pacsv.read_csv(ann + "/train-annotations-human-imagelabels-boxable.csv").to_pandas()
lab = lab[lab.ImageID.isin(set(imgs))]
pos = lab[lab.Confidence == 1].groupby("ImageID")["LabelName"].agg(set).to_dict()
neg = lab[(lab.Confidence == 0) & lab.LabelName.map(names).isin(checked)].copy()
neg = neg[[not (({l} | related[l]) & (boxed.get(i, set()) | pos.get(i, set()))) for i, l in zip(neg.ImageID.values, neg.LabelName.values)]]
det_names = json.load(open(sys.argv[5]))["id2label"]; det_idx = {v: int(k) for k, v in det_names.items()}
cmap = {k: set(det_idx[v] for v in vs) for k, vs in json.load(open(rules_dir + "/detector_classes.json"))["classes"].items()}
det = pd.concat([pd.read_parquet(f, columns=["image_id", "cls", "score"]) for f in sorted(glob.glob(work + "/detections/*.parquet"))], ignore_index=True)
det = det[(det.score >= Z["detector_veto"]) & det.image_id.isin(set(neg.ImageID))]
seen = det.groupby("image_id")["cls"].agg(set).to_dict()
n_before = len(neg)
neg = neg[[not (cmap[names[l]] & seen.get(i, set())) for i, l in zip(neg.ImageID.values, neg.LabelName.values)]]
print("verified-absent candidates %d; the detector sees the class in %d of them" % (n_before, n_before - len(neg)))
neg["name"] = neg.LabelName.map(names)
neg["r"] = [key("zero", i, l) for i, l in zip(neg.ImageID.values, neg.LabelName.values)]
neg["r_image"] = [key("zero-image", i) for i in neg.ImageID.values]
quota = {k: int(np.floor(Z["class_share_of_positives"] * v)) for k, v in s.groupby("name").size().items()}
total = int(round(Z["share_of_positive_questions"] * len(s))); used = collections.Counter(); rows = []
for iid, g in neg.sort_values(["r_image", "r"]).groupby("ImageID", sort=False):      # pictures in hash order, one class each
    if len(rows) >= total: break
    for r in g.itertuples():
        if used[r.name] < quota.get(r.name, 0):
            used[r.name] += 1; rows.append((iid, r.LabelName, r.name, labels[r.name])); break
z = pd.DataFrame(rows, columns=["image_id", "label", "name", "count_label"]); z.to_parquet(work + "/selected_zero.parquet")

b = pd.read_parquet(work + "/candidate_boxes.parquet")
b = b.merge(s[["image_id", "label"]], on=["image_id", "label"], how="inner"); b.to_parquet(work + "/selected_boxes.parquet")
open(work + "/selected_images.txt", "w").write("\n".join(imgs) + "\n")
v = s.n.values
print("selected pairs %d on %d images; classes %d; with a verified machine box %d; zero-count questions %d (%d classes)"
      % (len(s), len(imgs), s.name.nunique(), int((s.n_activemil > 0).sum()), len(z), z.name.nunique()))
print("by count (selected/verified): " + " ".join("%d:%d/%d" % (k, (v == k).sum(), avail.get(k, 0)) for k in range(lo, hi + 1)))
print("counted boxes %d; with an Open Images mask %d (%.1f%%); to be segmented %d on %d images" % (len(b), b.px.notna().sum(), 100 * b.px.notna().mean(), b.px.isna().sum(), b[b.px.isna()].image_id.nunique()))
top = s.groupby("count_label").size().sort_values(ascending=False)
print("largest classes: " + ", ".join("%s %d (%.1f%%)" % (k, n, 100 * n / len(s)) for k, n in top.head(30).items()))
print("classes with >= 100 pairs: %d; >= 20: %d" % ((top >= 100).sum(), (top >= 20).sum()))
hc = s[s.n >= 6].groupby("count_label").size().sort_values(ascending=False)
print("largest classes among counts 6-15: " + ", ".join("%s %d" % (k, n) for k, n in hc.head(20).items()))
print("zero-count classes: " + ", ".join("%s %d" % (k, n) for k, n in z.groupby("count_label").size().sort_values(ascending=False).head(15).items()))
