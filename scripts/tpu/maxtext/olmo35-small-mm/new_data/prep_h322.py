#!/usr/bin/env python3
"""Prepare the document-parsing sources of H322 (formulas, tables) from their downloaded files.

  prep_h322.py formulas  <raw dir> <out dir> [max rows]
  prep_h322.py pubtabnet <raw dir> <out dir> [max rows]
Run with python -I: the raw files are downloaded data.
"""
import ast
import glob
import html as html_lib
import io
import json
import multiprocessing
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyarrow.parquet as pq  # noqa: E402
from PIL import Image  # noqa: E402

from latex_detok import BadLabel, detok  # noqa: E402
from prep_common import Writer, pick  # noqa: E402

FORMULA_PROMPTS = (
    "Convert this formula to LaTeX.",
    "Write the equation in this image as LaTeX.",
    "Transcribe this formula in LaTeX. Output only the LaTeX.",
    "What is the LaTeX for this equation?",
    "Give the LaTeX source of this formula.",
    "OCR this formula as LaTeX.",
)
TABLE_PROMPTS = (
    "Convert this table to HTML.",
    "Transcribe this table as HTML.",
    "Write this table in HTML, keeping merged cells. Output only the HTML.",
    "Give the HTML for this table.",
    "OCR this table as an HTML table.",
    "Reproduce this table in HTML with its rows, columns and cell text.",
)
_SFN_PREFIX = re.compile(r"^(?:<formula>)?<loc_\d+><loc_\d+><loc_\d+><loc_\d+>")


def image_ok(data, min_side=8, max_pixels=40_000_000):
  try:
    im = Image.open(io.BytesIO(data))
    im.verify()
    w, h = im.size
    return min(w, h) >= min_side and w * h <= max_pixels, im.format
  except Exception:  # pylint: disable=broad-except
    return False, None


def formula_shard(args):
  path, out_dir = args
  shard = os.path.basename(path).split("-of-")[0]  # train-00000
  pf = pq.ParquetFile(path)
  rows, dropped = [], {}

  def drop(reason):
    dropped[reason] = dropped.get(reason, 0) + 1

  n = 0
  for group in range(pf.metadata.num_row_groups):
    for rec in pf.read_row_group(group).to_pylist():
      rid = f"SynthFormulaNet:{shard}:{n}"
      n += 1
      if len(rec["images"]) != 1 or len(rec["texts"]) != 1:
        drop("not one image and one text")
        continue
      text = rec["texts"][0]
      if text["source"] != "SynthFormulaNet":
        drop(f"source {text['source']}")  # MathWriting rows (CC BY-NC-SA) are left out
        continue
      label = text["assistant"]
      m = _SFN_PREFIX.match(label)
      if not m or not label.endswith("</formula>"):
        drop("unexpected label form")
        continue
      try:
        latex = detok(label[m.end():-len("</formula>")])
      except BadLabel as e:
        drop(f"bad label: {e}")
        continue
      if len(latex) > 1500:
        drop("label over 1500 characters")
        continue
      data = rec["images"][0]["bytes"]
      ok, fmt = image_ok(data)
      if not ok:
        drop("bad image")
        continue
      rel = f"{shard}/{n - 1:06d}.{(fmt or 'png').lower()}"
      full = os.path.join(out_dir, "images", rel)
      os.makedirs(os.path.dirname(full), exist_ok=True)
      with open(full, "wb") as fh:
        fh.write(data)
      rows.append((rid, rel, pick(FORMULA_PROMPTS, rid), "\\[" + latex + "\\]"))
  return rows, dropped


def table_html(spec):
  """PubTabNet's structure and cell tokens as one compact <table>, header cells as <th>."""
  structure = list(spec["structure"]["tokens"])
  slots = [i for i, tok in enumerate(structure) if tok in ("<td>", ">")]
  cells = spec["cells"]
  if len(slots) != len(cells):
    raise ValueError("cell count does not match the structure")
  for i, cell in zip(slots[::-1], cells[::-1]):
    tokens = cell.get("tokens") or []
    text = "".join(html_lib.escape(t, quote=False) if len(t) == 1 else t for t in tokens).strip()
    structure.insert(i + 1, text)
  body = "".join(structure)
  head_end = body.find("</thead>")
  if head_end >= 0:
    head = body[:head_end].replace("<td", "<th").replace("</td>", "</th>")
    body = head + body[head_end:]
  if "<td" not in body and "<th" not in body:
    raise ValueError("no cell")
  return "<table>" + body + "</table>"


def pubtabnet_shard(args):
  path, out_dir = args
  shard = os.path.basename(path).split("-of-")[0]
  pf = pq.ParquetFile(path)
  rows, dropped = [], {}

  def drop(reason):
    dropped[reason] = dropped.get(reason, 0) + 1

  for group in range(pf.metadata.num_row_groups):
    for rec in pf.read_row_group(group, columns=["image", "split", "imgid", "html"]).to_pylist():
      rid = f"PubTabNet:{rec['imgid']}"
      if rec["split"] != "train":
        drop(f"split {rec['split']}")
        continue
      try:
        table = table_html(ast.literal_eval(rec["html"]))
      except Exception as e:  # pylint: disable=broad-except
        drop(f"bad annotation: {type(e).__name__}")
        continue
      if len(table) > 12000:
        drop("table HTML over 12000 characters")
        continue
      data = rec["image"]["bytes"]
      ok, fmt = image_ok(data)
      if not ok:
        drop("bad image")
        continue
      name = os.path.splitext(os.path.basename(rec["image"].get("path") or f"{rec['imgid']}"))[0]
      rel = f"{shard}/{name}.{(fmt or 'png').lower()}"
      full = os.path.join(out_dir, "images", rel)
      os.makedirs(os.path.dirname(full), exist_ok=True)
      with open(full, "wb") as fh:
        fh.write(data)
      rows.append((rid, rel, pick(TABLE_PROMPTS, rid), table))
  return rows, dropped


def main():
  kind, raw, out = sys.argv[1:4]
  max_rows = int(sys.argv[4]) if len(sys.argv) > 4 else None
  revision = json.load(open(os.path.join(raw, "REVISION.json")))
  if kind == "formulas":
    shards, worker = sorted(glob.glob(os.path.join(raw, "train", "*.parquet"))), formula_shard
    source, licence, split = "SynthFormulaNet", "CDLA-Permissive-2.0 (dataset card); MathWriting rows left out", "train"
  elif kind == "pubtabnet":
    shards, worker = sorted(glob.glob(os.path.join(raw, "data", "train-*.parquet"))), pubtabnet_shard
    source, licence, split = "PubTabNet", "CDLA-Permissive-1.0 (dataset card)", "train"
  else:
    raise SystemExit(f"unknown kind {kind}")
  writer = Writer(out)
  with multiprocessing.Pool(min(16, len(shards))) as pool:
    results = pool.map(worker, [(s, out) for s in shards])
  seen = set()
  for rows, dropped in results:
    for reason, n in dropped.items():
      writer.dropped[reason] = writer.dropped.get(reason, 0) + n
    for rid, rel, question, answer in rows:
      if rid in seen:
        writer.drop("duplicate id")
        continue
      if max_rows is not None and writer.rows >= max_rows:
        writer.drop("over the row cap")
        continue
      seen.add(rid)
      writer.add(rid, [rel], [(question, answer)])
  writer.close({"source": source, "repo": revision["repo"], "revision": revision["sha"], "split": split,
                "licence": licence, "shards": [os.path.basename(s) for s in shards],
                "request_templates": list(FORMULA_PROMPTS if kind == "formulas" else TABLE_PROMPTS)})


if __name__ == "__main__":
  main()
