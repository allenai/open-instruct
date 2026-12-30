#!/usr/bin/env python3
"""Composite a prepared source's transparent images onto white, in place.

  flatten_alpha.py <source dir> <list.json> [procs] [--dry-run]

OLMo-core's NemotronVlDataset opens an image with Image.open(path).convert("RGB"), which throws the alpha channel
away: a diagram drawn in black on a transparent background reaches the model as black on black. Every image with at
least one pixel that is not fully opaque is rewritten as an opaque RGB PNG on a white canvas (same path; PIL reads by
content, so a .jpg or .gif name stays valid). <list.json> gets the rewritten paths; manifest.json gets the count.
"""
import io
import json
import multiprocessing as mp
import os
import sys

from PIL import Image

Image.MAX_IMAGE_PIXELS = None
ROOT, DRY = None, False


def images_of(row):
  return [p["image"] for m in row["messages"] for p in m["content"] if isinstance(p, dict) and p.get("type") == "image"]


def flatten(rel):
  path = os.path.join(ROOT, "images", rel)
  try:
    im = Image.open(path)
    if not (im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info):
      return None
    rgba = im.convert("RGBA")
    if rgba.getchannel("A").getextrema()[0] == 255:
      return None
    if not DRY:
      flat = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba).convert("RGB")
      buf = io.BytesIO()
      flat.save(buf, format="PNG")
      with open(path + ".flat.tmp", "wb") as fh:
        fh.write(buf.getvalue())
      os.replace(path + ".flat.tmp", path)  # replaces this name only; a hard link elsewhere keeps the old file
    return rel
  except Exception as e:  # pylint: disable=broad-except
    return f"ERROR {type(e).__name__} {rel}"


def main():
  global ROOT, DRY  # pylint: disable=global-statement
  args = [a for a in sys.argv[1:] if not a.startswith("--")]
  ROOT, out_path, procs = args[0], args[1], int(args[2]) if len(args) > 2 else 24
  DRY = "--dry-run" in sys.argv
  images = set()
  with open(os.path.join(ROOT, "prepared.jsonl"), encoding="utf-8") as f:
    for line in f:
      images.update(images_of(json.loads(line)))
  with mp.Pool(procs) as pool:
    done = [r for r in pool.imap_unordered(flatten, sorted(images), chunksize=128) if r]
  errors = [r for r in done if r.startswith("ERROR ")]
  flat = sorted(r for r in done if not r.startswith("ERROR "))
  json.dump({"flattened": flat, "errors": errors}, open(out_path, "w"))
  if not DRY and flat:
    manifest_path = os.path.join(ROOT, "manifest.json")
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    manifest["images_composited_onto_white"] = manifest.get("images_composited_onto_white", 0) + len(flat)
    json.dump(manifest, open(manifest_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
  print(json.dumps({"source": ROOT, "images": len(images), "transparent": len(flat), "errors": len(errors), "dry_run": DRY}))


if __name__ == "__main__":
  main()
