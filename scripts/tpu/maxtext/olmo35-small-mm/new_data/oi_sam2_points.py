#!/usr/bin/env python3
"""oi_sam2_points.py MODEL_DIR IMAGES_DIR BOXES_PARQUET OUT_PARQUET [--shard I/N] [--threads T] [--device cpu|cuda] [--prompt box|clicks|clicksN] [--first N] [--validate ANNOTATIONS_DIR MASKS_DIR] [--limit K]

An on-object point for boxes that have no Open Images mask: SAM 2.1 is prompted with the box (--prompt box), or with
the box and the annotator's four extreme clicks as positive points (--prompt clicks; clicksN moves each click N percent
of the way to the box centre first, since an extreme click sits on the object's outline), and the
point is the mask pixel farthest from the mask's edge (as for Open Images' own masks in oi_mask_points.py). If the
mask is empty or its point falls outside the box, the point is the mean of the annotator's four extreme clicks and
the row is flagged (fallback=1).

BOXES_PARQUET is selected_boxes.parquet of oi_count_select.py; rows whose px is NaN are processed. With --validate the
rows that DO have an Open Images mask are processed instead (K images, default 1500), and each SAM point is tested
against that mask: the measured share on the mask is what the build's point rule is accepted on.
Run with python -I (downloaded images and masks).
"""
import sys, io, os, zipfile, time
import numpy as np, pandas as pd, torch, cv2
from PIL import Image
from transformers import Sam2Model, Sam2Processor

a = sys.argv[1:]
mdir, imgdir, boxes_path, out = a[:4]
opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
shard_i, shard_n = (int(x) for x in opt("--shard", "0/1").split("/"))
torch.set_num_threads(int(opt("--threads", "4")))
validate = "--validate" in a
prompt = opt("--prompt", "box")
nudge = float(prompt[6:] or 0) / 100.0 if prompt.startswith("clicks") else None
CX, CY = ["XClick%dX" % i for i in range(1, 5)], ["XClick%dY" % i for i in range(1, 5)]
b = pd.read_parquet(boxes_path)
if validate:
    ann, maskdir = a[a.index("--validate") + 1], a[a.index("--validate") + 2]
    import pyarrow as pa, pyarrow.csv as pacsv, pyarrow.compute as pc
    b = b[b.px.notna()]
    ids = sorted(set(b.image_id)); rs = np.random.RandomState(0); rs.shuffle(ids)
    keep = set(ids[: int(opt("--limit", "1500"))]); b = b[b.image_id.isin(keep)].copy()
    seg = pacsv.read_csv(ann + "/train-annotations-object-segmentation.csv", convert_options=pacsv.ConvertOptions(
        include_columns=["MaskPath", "ImageID", "LabelName", "BoxXMin", "BoxXMax", "BoxYMin", "BoxYMax"]))
    seg = seg.filter(pc.is_in(seg["ImageID"], value_set=pa.array(sorted(keep), pa.string()))).to_pandas()
    mpath = {(r.ImageID, r.LabelName, round(r.BoxXMin, 4), round(r.BoxXMax, 4), round(r.BoxYMin, 4), round(r.BoxYMax, 4)): r.MaskPath for r in seg.itertuples()}
    zips = {}
else:
    if "--first" in a:                                   # a pilot: only the first N selected images, by id
        b = b[b.image_id.isin(set(sorted(set(b.image_id))[: int(opt("--first"))]))]
    b = b[b.px.isna()].copy()
ids = sorted(set(b.image_id))
ids = [i for k, i in enumerate(ids) if k % shard_n == shard_i]
b = b[b.image_id.isin(set(ids))]
device = opt("--device", "cpu")
model = Sam2Model.from_pretrained(mdir).eval().to(device); proc = Sam2Processor.from_pretrained(mdir)
rows, t0, missing = [], time.time(), 0
for n_done, (iid, g) in enumerate(b.groupby("image_id", sort=True)):
    p = os.path.join(imgdir, iid[:2], iid + ".jpg")
    if not os.path.exists(p):
        missing += 1; continue
    try:
        im = Image.open(p).convert("RGB")
    except Exception:
        missing += 1; continue
    W, H = im.size
    bx = [[r.XMin * W, r.YMin * H, r.XMax * W, r.YMax * H] for r in g.itertuples()]
    masks = []
    pts = None
    if nudge is not None:
        pts = []
        for r in g.itertuples():
            cx, cy = (r.XMin + r.XMax) / 2, (r.YMin + r.YMax) / 2
            pts.append([[(x + nudge * (cx - x)) * W, (y + nudge * (cy - y)) * H] for x, y in zip([getattr(r, c) for c in CX], [getattr(r, c) for c in CY])])
    for s in range(0, len(bx), 16):                       # at most 16 boxes per forward pass
        if pts is None:
            inputs = proc(images=im, input_boxes=[bx[s:s + 16]], return_tensors="pt")
        else:
            inputs = proc(images=im, input_boxes=[bx[s:s + 16]], input_points=[pts[s:s + 16]],
                          input_labels=[[[1, 1, 1, 1]] * len(bx[s:s + 16])], return_tensors="pt")
        sizes = inputs["original_sizes"]
        inputs = inputs.to(device)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            o = model(**inputs, multimask_output=False)
        masks.append(proc.post_process_masks(o.pred_masks.float().cpu(), sizes)[0][:, 0].numpy().astype(np.uint8))
    masks = np.concatenate(masks, 0)
    for r, m in zip(g.itertuples(), masks):
        fallback, depth = 0, 0.0
        if m.any():
            d = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 3)
            iy, ix = np.unravel_index(int(d.argmax()), d.shape)
            sx, sy, depth = (ix - 0.5) / W, (iy - 0.5) / H, float(d.max())
            if not (r.XMin <= sx <= r.XMax and r.YMin <= sy <= r.YMax): fallback = 1
        else:
            fallback = 1
        if fallback: sx, sy = r.click_x, r.click_y
        row = [iid, r.label, r.XMin, r.XMax, r.YMin, r.YMax, float(sx), float(sy), depth, fallback, float(m.sum() / max(1.0, (r.XMax - r.XMin) * W * (r.YMax - r.YMin) * H))]
        if validate:
            mp = mpath.get((iid, r.label, round(r.XMin, 4), round(r.XMax, 4), round(r.YMin, 4), round(r.YMax, 4)))
            on = -1
            if mp:
                if iid[0] not in zips:      # one archive per first character of the image id; opened once
                    zips[iid[0]] = zipfile.ZipFile("%s/train-masks-%s.zip" % (maskdir, iid[0]))
                z = zips[iid[0]]
                gt = np.asarray(Image.open(io.BytesIO(z.read(mp))).convert("L")) > 0
                gh, gw = gt.shape
                on = int(gt[min(gh - 1, max(0, int(sy * gh))), min(gw - 1, max(0, int(sx * gw)))])
                con = int(gt[min(gh - 1, max(0, int(r.click_y * gh))), min(gw - 1, max(0, int(r.click_x * gw)))])
            row += [on, con if mp else -1]
        rows.append(row)
    if n_done % 1000 == 999:
        print("shard %d/%d: %d images, %.2f s/image" % (shard_i, shard_n, n_done + 1, (time.time() - t0) / (n_done + 1)), flush=True)
cols = ["image_id", "label", "XMin", "XMax", "YMin", "YMax", "sx", "sy", "sam_depth", "fallback", "sam_share"] + (["sam_on_mask", "click_on_mask"] if validate else [])
df = pd.DataFrame(rows, columns=cols); df.to_parquet(out)
print("shard %d/%d done: boxes %d on %d images (%d images missing), fallback %.2f%%, %.2f s/image" % (shard_i, shard_n, len(df), df.image_id.nunique(), missing, 100 * df.fallback.mean() if len(df) else 0, (time.time() - t0) / max(1, df.image_id.nunique())))
if validate and len(df):
    v = df[df.sam_on_mask >= 0]
    print("validation on %d masked boxes: SAM point on the Open Images mask %.1f%%; click mean %.1f%%; fallback used %.2f%%" % (len(v), 100 * v.sam_on_mask.mean(), 100 * v.click_on_mask.mean(), 100 * v.fallback.mean()))
