#!/usr/bin/env python3
"""Drop rows of a prepared source whose image has almost no ink for the text its label holds.

  drop_low_ink.py <source dir> <ink.jsonl from ink_stats.py> <min dark pixels per label unit> <table|formula>
A label unit is a non-space character of the cell text (table) or a LaTeX token (formula). Blank images always go.
Rewrites prepared.jsonl, removes the dropped rows' images and records the counts in manifest.json.
"""
import json
import os
import re
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_common import refresh_manifest  # noqa: E402


def units(answer, kind):
  if kind == "table":
    return len(re.sub(r"\s", "", re.sub(r"<[^>]+>", "", answer)))
  body = answer[2:-2] if answer.startswith("\\[") and answer.endswith("\\]") else answer
  return len(re.findall(r"\\[A-Za-z]+|\\.|[^\s{}]", body))


def main():
  root, ink_path, floor, kind = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
  ink = {}
  for line in open(ink_path):
    rec = json.loads(line)
    ink[rec["id"]] = rec
  src = os.path.join(root, "prepared.jsonl")
  kept, gone, blank, thin = 0, [], 0, 0
  with open(src) as f, open(src + ".tmp", "w") as g:
    for line in f:
      row = json.loads(line)
      rec = ink[row["id"]]
      dark = rec["ink"] * rec["w"] * rec["h"]
      is_blank = rec["min"] >= 128
      is_thin = dark / max(units(row["messages"][1]["content"][0], kind), 1) < floor
      if is_blank or is_thin:
        blank += is_blank
        thin += (not is_blank) and is_thin
        gone += [p["image"] for p in row["messages"][0]["content"] if isinstance(p, dict) and p.get("type") == "image"]
      else:
        g.write(line)
        kept += 1
  manifest_path = os.path.join(root, "manifest.json")
  manifest = json.load(open(manifest_path))
  assert manifest["rows"] == kept + blank + thin, (manifest["rows"], kept, blank, thin)
  os.replace(src + ".tmp", src)
  for rel in gone:
    os.remove(os.path.join(root, "images", rel))
  manifest["rows"] = kept
  manifest.setdefault("dropped", {})
  if blank:
    manifest["dropped"]["blank image (no pixel darker than 128)"] = blank
  if thin:
    manifest["dropped"][f"under {floor} dark pixels per label {'character' if kind == 'table' else 'token'}"] = thin
  json.dump(manifest, open(manifest_path, "w"), indent=1)
  refresh_manifest(root)
  print(json.dumps({"kept": kept, "blank": blank, "thin": thin, "images_removed": len(gone)}))


if __name__ == "__main__":
  main()
