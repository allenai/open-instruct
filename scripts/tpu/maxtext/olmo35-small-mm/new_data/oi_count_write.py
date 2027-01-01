#!/usr/bin/env python3
"""oi_count_write.py ANNOTATIONS_DIR WORK_DIR SOURCE_DIR [--drop FILE ...] [--sam DIR] [--limit N] [--placeholder] [--procs N]: write the H325 counting set in the on-disk
form of v5's PixMo-Count source, so that the trainer's own loader (PixMoCountV2DatasetConfig with dataset_path
overridden) reads it with PixMo-Count's prompts and answer format.

  SOURCE_DIR/images/<id[:2]>/<id>.jpg  the downloaded images (oi_count_fetch_images.sh)
  SOURCE_DIR/dataset/            HF DatasetDict with one split, train: image_url, image_sha256, image (absolute path),
                                 points: [{audit_result: "n/a", count, label, points: [[x, y] in pixels]}]
  SOURCE_DIR/attribution.csv     image id, author, title, page, licence of every image used
  SOURCE_DIR/manifest.json       counts, checksums of the inputs, what was dropped and why

A pair is written only if each of its boxes has a point (Open Images mask, or the SAM points in WORK_DIR/sam_points/*.parquet,
or in the directory given with --sam). An image
is dropped if its file is missing, does not open, is not RGB, carries an EXIF orientation other than upright, or is listed in a --drop file (one id per line: the
test-leak matches). --limit N writes only the first N images (a pilot to look at, not the set). --placeholder gives a box without a
point its click mean: a provisional set with every selected image, only for running the leak scan early. Run with python -I.
"""
import sys, os, io, json, glob, hashlib, csv
import multiprocessing as mp
import numpy as np, pandas as pd
from PIL import Image

a = sys.argv[1:]
ann, work, src = a[:3]
drop = set()
for i, x in enumerate(a):
    if x == "--drop":
        drop |= {l.split("\t")[0].strip() for l in open(a[i + 1]) if l.strip()}      # id, or id<TAB>reason
R = json.load(open(os.path.join(os.path.dirname(work.rstrip("/")), "rules", "rules.json")))
pairs = pd.read_parquet(work + "/selected_pairs.parquet"); boxes = pd.read_parquet(work + "/selected_boxes.parquet"); zero = pd.read_parquet(work + "/selected_zero.parquet")
sam = sorted(glob.glob((a[a.index("--sam") + 1] if "--sam" in a else work + "/sam_points") + "/*.parquet"))
if sam:
    s = pd.concat([pd.read_parquet(f) for f in sam], ignore_index=True).drop_duplicates(["image_id", "label", "XMin", "XMax", "YMin", "YMax"])
    boxes = boxes.merge(s[["image_id", "label", "XMin", "XMax", "YMin", "YMax", "sx", "sy", "fallback"]], on=["image_id", "label", "XMin", "XMax", "YMin", "YMax"], how="left")
else:
    boxes["sx"] = np.nan; boxes["sy"] = np.nan; boxes["fallback"] = np.nan
boxes["x"] = boxes.px.where(boxes.px.notna(), boxes.sx); boxes["y"] = boxes.py.where(boxes.py.notna(), boxes.sy)
boxes["point_from"] = np.where(boxes.px.notna(), "open_images_mask", np.where(boxes.fallback == 1, "click_mean", np.where(boxes.sx.notna(), "sam2_mask", "none")))
by_pair = {k: g for k, g in boxes.groupby(["image_id", "label"])}
zero_by_img = zero.groupby("image_id")
zero_imgs = set(zero.image_id)
stats = {"images_selected": int(pairs.image_id.nunique()), "dropped_leak_or_listed": 0, "dropped_missing_file": 0, "dropped_unreadable": 0, "dropped_not_rgb": 0, "dropped_exif_orientation": 0,
         "pairs_dropped_no_point": 0, "images_without_a_question": 0, "pairs_written": 0, "zero_written": 0, "points_from": {}}
rows, used = [], []
limit = int(a[a.index("--limit") + 1]) if "--limit" in a else None
placeholder = "--placeholder" in a          # a provisional set for the leak scan: a box without a point gets its click mean
procs = int(a[a.index("--procs") + 1]) if "--procs" in a else 16


def check(iid):
    """Open one image: (id, why it is dropped or None, width, height, sha256 of the file)."""
    path = os.path.join(src, "images", iid[:2], iid + ".jpg")
    if not os.path.exists(path): return iid, "dropped_missing_file", 0, 0, ""
    try:
        raw = open(path, "rb").read(); im = Image.open(io.BytesIO(raw)); im.load(); W, H = im.size
    except Exception:
        return iid, "dropped_unreadable", 0, 0, ""
    if im.mode != "RGB": return iid, "dropped_not_rgb", 0, 0, ""
    if im.getexif().get(0x0112, 1) not in (0, 1): return iid, "dropped_exif_orientation", 0, 0, ""
    return iid, None, W, H, hashlib.sha256(raw).hexdigest()


def order_key(iid, label):
    return hashlib.sha256(("%d:order:%s:%s" % (R["seed"], iid, label)).encode()).hexdigest()


groups = list(pairs.groupby("image_id", sort=True))
if limit is not None: groups = groups[:limit]
todo = [iid for iid, _ in groups if iid not in drop]
stats["dropped_leak_or_listed"] = len(groups) - len(todo)
with mp.Pool(procs) as pool:
    checked = {r[0]: r for r in pool.imap_unordered(check, todo, chunksize=64)}
for iid, g in groups:
    if iid in drop: continue
    _, why, W, H, sha = checked[iid]
    if why: stats[why] += 1; continue
    annos = []
    for r in g.itertuples():
        bx = by_pair.get((iid, r.label))
        if bx is not None and placeholder:
            bx = bx.assign(x=bx.x.where(bx.x.notna(), bx.click_x), y=bx.y.where(bx.y.notna(), bx.click_y),
                           point_from=np.where(bx.point_from == "none", "placeholder_click_mean", bx.point_from))
        if bx is None or len(bx) != r.n or (bx.point_from == "none").any() or bx.x.isna().any():
            stats["pairs_dropped_no_point"] += 1; continue
        pts = [[float(min(max(x, 0.0), 1.0) * W), float(min(max(y, 0.0), 1.0) * H)] for x, y in zip(bx.x.values, bx.y.values)]
        annos.append({"audit_result": "n/a", "count": int(r.n), "label": r.count_label, "points": pts})
        for k, v in bx.point_from.value_counts().items(): stats["points_from"][k] = stats["points_from"].get(k, 0) + int(v)
        stats["pairs_written"] += 1
    if not annos: stats["images_without_a_question"] += 1; continue
    if iid in zero_imgs:
        for r in zero_by_img.get_group(iid).itertuples():
            annos.append({"audit_result": "n/a", "count": 0, "label": r.count_label, "points": []}); stats["zero_written"] += 1
    annos.sort(key=lambda x: order_key(iid, x["label"]))      # a fixed order that does not put the zero count last
    rows.append({"image_url": "https://open-images-dataset.s3.amazonaws.com/train/%s.jpg" % iid, "image_sha256": sha,
                 "image": os.path.join(os.path.abspath(src), "images", iid[:2], iid + ".jpg"), "points": annos})
    used.append(iid)
stats["images_written"] = len(rows)
from datasets import Dataset, DatasetDict, Features, Value, List
feat = Features({"image_url": Value("string"), "image_sha256": Value("string"), "image": Value("string"),
                 "points": List({"audit_result": Value("string"), "count": Value("int64"), "label": Value("string"), "points": List(List(Value("float64")))})})
ds = Dataset.from_list(rows, features=feat)
DatasetDict({"train": ds}).save_to_disk(os.path.join(src, "dataset"))
# attribution of the images used
import pyarrow as pa, pyarrow.csv as pacsv, pyarrow.compute as pc
info = pacsv.read_csv(ann + "/train-images-boxable-with-rotation.csv", parse_options=pacsv.ParseOptions(newlines_in_values=True),
                      convert_options=pacsv.ConvertOptions(include_columns=["ImageID", "OriginalLandingURL", "License", "AuthorProfileURL", "Author", "Title"]))
info = info.filter(pc.is_in(info["ImageID"], value_set=pa.array(sorted(set(used)), pa.string()))).to_pandas()
info.to_csv(os.path.join(src, "attribution.csv"), index=False, quoting=csv.QUOTE_MINIMAL)
cnt = pd.Series([x["count"] for r in rows for x in r["points"]])
stats["annotations"] = int(len(cnt)); stats["by_count"] = {str(k): int(v) for k, v in cnt.value_counts().sort_index().items()}
stats["labels"] = int(len({x["label"] for r in rows for x in r["points"]}))
stats["annotations_per_image"] = {str(k): int(v) for k, v in pd.Series([len(r["points"]) for r in rows]).value_counts().sort_index().items()}
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
stats["inputs_sha256"] = {os.path.basename(p): sha(p) for p in [work + "/selected_pairs.parquet", work + "/selected_boxes.parquet", work + "/selected_zero.parquet"]}
stats["attribution_rows"] = int(len(info))
build = os.path.dirname(work.rstrip("/"))
stats["source"] = "Open Images V7, training split: boxes, instance masks and human-verified image labels; images from the CVDF mirror (open-images-dataset/train)"
stats["license"] = "annotations CC BY 4.0 (Google LLC); images listed as CC BY 2.0: attribution.csv has each image's author, title and page"
stats["text_written_by"] = "no model: the loader's templates around Open Images' class names and box counts"
stats["models_used_to_build"] = {"completeness check": "ustc-community/dfine-xlarge-obj365 (Apache-2.0)", "points of boxes without an Open Images mask": "facebook/sam2.1-hiera-large (Apache-2.0)"}
stats["rules_sha256"] = {f: sha(os.path.join(build, "rules", f)) for f in sorted(os.listdir(os.path.join(build, "rules")))}
if os.path.exists(os.path.join(build, "leak_check.json")) and not placeholder:
    stats["leak_check"] = json.load(open(os.path.join(build, "leak_check.json")))
stats["rows"] = len(rows)
json.dump(stats, open(os.path.join(src, "manifest.json"), "w"), indent=1)
print(json.dumps(stats, indent=1))
