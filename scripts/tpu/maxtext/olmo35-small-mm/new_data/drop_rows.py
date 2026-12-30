#!/usr/bin/env python3
"""Remove rows from a prepared source, keeping its images and manifest in step.

  drop_rows.py contrast <source dir> <out.jsonl> [procs]
      one line per image the rows use: {"image": path under images/, "w", "h", "std": grey-level standard deviation}
  drop_rows.py blank <source dir> <contrast.jsonl> <min std> [min side]
      drops rows that show an image with std under <min std> (blank, one flat colour, or a few stray marks), or with a
      side under <min side> pixels (a sliver cut from a page)
  drop_rows.py leak <source dir> <scan dir> <source name in the scan> [--unverified] [--same-question]
      drops the rows the test-leak check flagged in <scan dir>/<name>.flagged_rows.json (exact, verified near-duplicate
      and probable matches) and writes the check's result into manifest.json. With no flagged rows it only writes the
      result. --unverified also drops rows whose image is within dHash 4 of a benchmark image the reference list holds
      without a thumbnail, so the match cannot be confirmed or ruled out. --same-question also drops rows that ask a
      question a benchmark asks, even though no image matched. Row numbers in a scan index the file as it was scanned,
      so run this before any other mode changes the file. --key=<name> writes the result under another manifest key
      (a second scan, e.g. after images were changed).
Images that no remaining row uses are removed (rows can share an image).
"""
import gzip
import json
import multiprocessing as mp
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_common import refresh_manifest  # noqa: E402

REFERENCE = "/weka/oe-training-default/jasonr/leakcheck/eval_ref_v2.npz (188,819 entries)"
ROOT = None


def images_of(row):
  return [p["image"] for m in row["messages"] for p in m["content"] if isinstance(p, dict) and p.get("type") == "image"]


def contrast_of(rel):
  import numpy as np  # pylint: disable=import-outside-toplevel
  from PIL import Image  # pylint: disable=import-outside-toplevel
  Image.MAX_IMAGE_PIXELS = None
  try:
    im = Image.open(os.path.join(ROOT, "images", rel))
    w, h = im.size
    im.draft("L", (1024, 1024))
    a = np.asarray(im.convert("L"), dtype=np.float32)
    return {"image": rel, "w": w, "h": h, "std": float(a.std())}
  except Exception as e:  # pylint: disable=broad-except
    return {"image": rel, "error": type(e).__name__}


def contrast(root, out_path, procs=24):
  global ROOT  # pylint: disable=global-statement
  ROOT = root
  images = set()
  with open(os.path.join(root, "prepared.jsonl"), encoding="utf-8") as f:
    for line in f:
      images.update(images_of(json.loads(line)))
  with mp.Pool(int(procs)) as pool, open(out_path, "w") as out:
    for rec in pool.imap_unordered(contrast_of, sorted(images), chunksize=256):
      out.write(json.dumps(rec) + "\n")
  print(json.dumps({"images": len(images)}))


def rewrite(root, drop_reason_of):
  """drop_reason_of(index, row) -> reason or None. Returns {reason: rows dropped}."""
  src = os.path.join(root, "prepared.jsonl")
  manifest_path = os.path.join(root, "manifest.json")
  manifest = json.load(open(manifest_path, encoding="utf-8"))
  kept, dropped, used, unused = 0, {}, set(), set()
  with open(src, encoding="utf-8") as f, open(src + ".tmp", "w", encoding="utf-8") as g:
    for i, line in enumerate(f):
      row = json.loads(line)
      reason = drop_reason_of(i, row)
      if reason:
        dropped[reason] = dropped.get(reason, 0) + 1
        unused.update(images_of(row))
      else:
        g.write(line)
        kept += 1
        used.update(images_of(row))
  assert manifest["rows"] == kept + sum(dropped.values()), (manifest["rows"], kept, dropped)
  os.replace(src + ".tmp", src)
  gone = sorted(unused - used)
  for rel in gone:
    os.remove(os.path.join(root, "images", rel))
  manifest["rows"] = kept
  manifest.setdefault("dropped", {})
  for reason, n in dropped.items():
    manifest["dropped"][reason] = manifest["dropped"].get(reason, 0) + n
  json.dump(manifest, open(manifest_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
  refresh_manifest(root)
  print(json.dumps({"kept": kept, "dropped": dropped, "images_removed": len(gone)}))
  return dropped


def blank(root, contrast_path, min_std, min_side=0):
  min_std, min_side = float(min_std), int(min_side)
  std, side = {}, {}
  for line in open(contrast_path):
    rec = json.loads(line)
    std[rec["image"]] = rec.get("std", -1.0)  # an image that could not be read counts as blank
    side[rec["image"]] = min(rec.get("w", 0), rec.get("h", 0))
  flat = f"an image is blank or nearly so (grey-level standard deviation under {min_std:g})"
  sliver = f"an image has a side under {min_side} px"

  def reason(_, row):
    if any(std[p] < min_std for p in images_of(row)):
      return flat
    return sliver if any(side[p] < min_side for p in images_of(row)) else None

  rewrite(root, reason)


def leak(root, scan_dir, name, *options):
  report = json.load(open(os.path.join(scan_dir, f"{name}.report.json")))
  detail = json.load(open(os.path.join(scan_dir, "summary.json")))["sources"][name]
  manifest_path = os.path.join(root, "manifest.json")
  manifest = json.load(open(manifest_path, encoding="utf-8"))
  key = ([o.split("=", 1)[1] for o in options if o.startswith("--key=")] or ["leak_check"])[0]
  options = [o for o in options if not o.startswith("--key=")]
  assert key not in manifest, f"this source already has a {key} record"
  assert manifest["rows"] == report["rows_total"] == report["rows_scanned"], (manifest["rows"], report["rows_total"])
  reasons = {}
  flagged_path = os.path.join(scan_dir, f"{name}.flagged_rows.json")
  if os.path.exists(flagged_path):
    flagged = json.load(open(flagged_path))
    for i in flagged["probable_rows"]:
      reasons[i] = "test-leak check: image probably also in a benchmark"
    for i in flagged["rows_sharing_an_eval_image"]:
      reasons[i] = "test-leak check: image also in a benchmark"
  extra = {"unverified": set(), "same_question": set()}
  if options:
    with gzip.open(os.path.join(scan_dir, f"{name}.flags.jsonl.gz"), "rt") as g:
      for line in g:
        r = json.loads(line)
        if r["kind"] == "dhash" and r.get("old") and r.get("mad", -1) < 0:
          extra["unverified"].add(r["row"])
        elif r["kind"] == "question":
          extra["same_question"].add(r["row"])
  if "--same-question" in options:
    for i in extra["same_question"]:
      reasons.setdefault(i, "test-leak check: asks a question a benchmark asks (no image matched)")
  if "--unverified" in options:
    for i in extra["unverified"]:
      reasons.setdefault(i, "test-leak check: image within dHash 4 of a benchmark image that has no thumbnail to verify against")
  dropped = rewrite(root, lambda i, row: reasons.get(i)) if reasons else {}
  manifest = json.load(open(manifest_path, encoding="utf-8"))
  manifest[key] = {
      "reference": REFERENCE, "scan": f"{scan_dir}/{name}", "rows_scanned": report["rows_scanned"],
      "rows_sharing_a_benchmark_image": detail["rows_sharing_an_eval_image"],
      "of_them_same_question": detail["rows_sharing_image_and_question"], "probable": detail["rows_probable"],
      "rows_with_unverifiable_dhash_match": len(extra["unverified"]) if options else "not counted",
      "rows_with_a_benchmark_question_on_another_image": sum(detail["question_only_rows"].values()),
      "rows_dropped": dropped,
  }
  json.dump(manifest, open(manifest_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
  print(json.dumps(manifest[key]))


if __name__ == "__main__":
  {"contrast": contrast, "blank": blank, "leak": leak}[sys.argv[1]](*sys.argv[2:])
