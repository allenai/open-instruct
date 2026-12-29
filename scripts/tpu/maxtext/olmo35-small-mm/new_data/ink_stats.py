#!/usr/bin/env python3
"""Ink statistics of a prepared source's images: finds blank and near-blank images whose label still has text.

  ink_stats.py <source dir> <out.jsonl> [procs]
One line per row: {"i": row index, "id": .., "image": .., "w": .., "h": .., "min": darkest pixel, "ink": share of pixels
darker than 128}. Rows with several images report the least inked one.
"""
import json
import multiprocessing as mp
import os
import sys

import numpy as np
from PIL import Image

ROOT = None


def stat(item):
  i, rid, images = item
  best = None
  for rel in images:
    try:
      a = np.asarray(Image.open(os.path.join(ROOT, "images", rel)).convert("L"))
      rec = {"i": i, "id": rid, "image": rel, "w": int(a.shape[1]), "h": int(a.shape[0]), "min": int(a.min()),
             "ink": float((a < 128).mean())}
    except Exception as e:  # pylint: disable=broad-except
      rec = {"i": i, "id": rid, "image": rel, "error": type(e).__name__}
    if best is None or rec.get("ink", -1) < best.get("ink", -1):
      best = rec
  return best


def main():
  global ROOT
  ROOT, out = sys.argv[1], sys.argv[2]
  procs = int(sys.argv[3]) if len(sys.argv) > 3 else 12
  items = []
  with open(os.path.join(ROOT, "prepared.jsonl")) as f:
    for i, line in enumerate(f):
      r = json.loads(line)
      images = [p["image"] for m in r["messages"] if isinstance(m["content"], list) for p in m["content"]
                if isinstance(p, dict) and p.get("type") == "image"]
      items.append((i, r["id"], images))
  with mp.get_context("fork").Pool(procs) as pool, open(out, "w") as g:
    for rec in pool.imap(stat, items, chunksize=256):
      g.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
  main()
