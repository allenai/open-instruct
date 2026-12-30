#!/usr/bin/env python3
"""Give a prepared source its own images/ directory holding hard links to exactly the images its rows use.

  link_images.py <source dir> <images dir of the source that owns the files>

Used when a source reuses images another conversion already extracted (the SPIQA caption rows reuse the figures the
SPIQA question rows extracted). Existing links are kept; files no row uses any more are removed, so the directory can
be re-synchronised after rows are dropped.
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor


def images_of(row):
  for message in row["messages"]:
    for part in message["content"]:
      if isinstance(part, dict) and part.get("type") == "image":
        yield part["image"]


def main():
  source, owner = sys.argv[1], sys.argv[2]
  wanted = set()
  with open(os.path.join(source, "prepared.jsonl"), encoding="utf-8") as f:
    for line in f:
      wanted.update(images_of(json.loads(line)))
  root = os.path.join(source, "images")
  have = set()
  for d, _, files in os.walk(root):
    for name in files:
      have.add(os.path.relpath(os.path.join(d, name), root))
  for rel in sorted({os.path.dirname(r) for r in wanted}):
    os.makedirs(os.path.join(root, rel), exist_ok=True)

  def link(rel):
    os.link(os.path.join(owner, rel), os.path.join(root, rel))

  with ThreadPoolExecutor(32) as pool:
    list(pool.map(link, sorted(wanted - have)))
    list(pool.map(lambda rel: os.remove(os.path.join(root, rel)), sorted(have - wanted)))
  for d, dirs, files in os.walk(root, topdown=False):
    if not dirs and not files and d != root:
      os.rmdir(d)
  print(json.dumps({"rows_images": len(wanted), "linked": len(wanted - have), "removed": len(have - wanted)}))


if __name__ == "__main__":
  main()
