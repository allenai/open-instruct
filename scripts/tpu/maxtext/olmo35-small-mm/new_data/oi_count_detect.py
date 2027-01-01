#!/usr/bin/env python3
"""Run an Objects365 detector (D-FINE) over the selected Open Images pictures and keep every detection.

  oi_count_detect.py MODEL_DIR IMAGES_DIR IMAGE_ID_LIST OUT_PARQUET [--shard I/N] [--device cuda|cpu] [--batch B]
                     [--workers W] [--min-score S] [--limit K]

The detections are only used to find questions whose count is probably too low: pictures where the detector sees
more objects of the class than Open Images has boxes (oi_count_completeness.py). Nothing here reaches the training
text. One row per detection: image_id, cls (the detector's class index), score, x0, y0, x1, y1 (fractions of the
picture's width and height).
"""
import sys, os, time
import pandas as pd, torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection

a = sys.argv[1:]
model_dir, images, id_list, out = a[:4]


def opt(name, default=None):
    return a[a.index(name) + 1] if name in a else default


device = opt("--device", "cuda"); batch = int(opt("--batch", "32")); workers = int(opt("--workers", "12"))
min_score = float(opt("--min-score", "0.2"))
ids = sorted(set(l.strip() for l in open(id_list) if l.strip()))
if "--shard" in a:
    i, n = map(int, opt("--shard").split("/")); ids = ids[i::n]
if "--limit" in a:
    ids = ids[: int(opt("--limit"))]
proc = AutoImageProcessor.from_pretrained(model_dir)


class Pictures(torch.utils.data.Dataset):
    def __len__(self): return len(ids)

    def __getitem__(self, k):
        iid = ids[k]
        try:
            im = Image.open(os.path.join(images, iid[:2], iid + ".jpg")); im.draft("RGB", (1280, 1280)); im = im.convert("RGB")
            return k, proc(images=im, return_tensors="pt")["pixel_values"][0]
        except Exception:
            return -1 - k, torch.zeros(3, 640, 640)


def main():
    model = AutoModelForObjectDetection.from_pretrained(model_dir).to(device).eval()
    loader = torch.utils.data.DataLoader(Pictures(), batch_size=batch, num_workers=workers, shuffle=False)
    rows, failed, t0, done = [], 0, time.time(), 0
    for ks, px in loader:
        ok = ks >= 0; failed += int((~ok).sum())
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
            o = model(pixel_values=px.to(device))
        res = proc.post_process_object_detection(o, threshold=min_score, target_sizes=[(1, 1)] * len(ks))
        for k, good, r in zip(ks.tolist(), ok.tolist(), res):
            if not good: continue
            b = r["boxes"].float().cpu().numpy(); s = r["scores"].float().cpu().numpy(); c = r["labels"].cpu().numpy()
            for j in range(len(s)):
                rows.append((ids[k], int(c[j]), float(s[j]), float(b[j, 0]), float(b[j, 1]), float(b[j, 2]), float(b[j, 3])))
        done += len(ks)
        if done % (batch * 50) == 0:
            print("%d of %d pictures, %.1f per second" % (done, len(ids), done / (time.time() - t0)), flush=True)
    pd.DataFrame(rows, columns=["image_id", "cls", "score", "x0", "y0", "x1", "y1"]).to_parquet(out + ".tmp")
    os.replace(out + ".tmp", out)
    print("done: %d pictures (%d could not be read), %d detections at score >= %.2f, %.1f pictures per second"
          % (len(ids), failed, len(rows), min_score, len(ids) / (time.time() - t0)), flush=True)


if __name__ == "__main__":
    main()
