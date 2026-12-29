#!/usr/bin/env python3
"""Prepare a sample of PubTables-1M (structure set, train split) as table-image -> HTML rows.

  prep_pubtables.py <raw dir> <out dir> <fraction of the train list to keep>
The HTML is built from the release's own annotation: row and column boxes give the grid, spanning-cell boxes merge
cells, the column-header box marks header rows, projected-row-header rows span the table, and each word of the
words file goes to the cell that holds its centre. Images are cropped to the table box so text around the table
(captions, paragraphs) is not in the picture. Run with python -I: the raw files are downloaded data.
"""
import html as html_lib
import io
import json
import os
import sys
import tarfile
import unicodedata
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image  # noqa: E402

from prep_common import Writer, keep_fraction, pick  # noqa: E402
from prep_h322 import TABLE_PROMPTS  # noqa: E402

MARGIN = 6


class Skip(ValueError):
  pass


def parse_boxes(xml_text):
  root = ET.fromstring(xml_text)
  boxes = {}
  for obj in root.iter("object"):
    b = obj.find("bndbox")
    box = tuple(float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
    boxes.setdefault(obj.find("name").text, []).append(box)
  return boxes


def overlap_fraction(a0, a1, b0, b1):
  """Share of [a0, a1] covered by [b0, b1]."""
  return max(0.0, min(a1, b1) - max(a0, b0)) / max(a1 - a0, 1e-6)


def build_table(boxes, words):
  """(html, table box) from the annotation boxes and the word list."""
  tables = boxes.get("table", [])
  if len(tables) != 1:
    raise Skip("not exactly one table box")
  table = tables[0]
  rows = sorted(boxes.get("table row", []), key=lambda b: b[1])
  cols = sorted(boxes.get("table column", []), key=lambda b: b[0])
  if not rows or not cols:
    raise Skip("no rows or no columns")
  n_rows, n_cols = len(rows), len(cols)
  if n_rows * n_cols > 1500:
    raise Skip("grid over 1500 cells")

  def in_any(row, name):
    cy = (row[1] + row[3]) / 2
    return any(b[1] <= cy <= b[3] for b in boxes.get(name, []))

  header = [in_any(r, "table column header") for r in rows]
  projected = [in_any(r, "table projected row header") for r in rows]
  if any(header[i] and not header[i - 1] for i in range(1, n_rows)):
    raise Skip("header rows are not at the top")
  # owner[r][c]: the (row, col) of the cell that covers grid position (r, c).
  owner = [[(r, c) for c in range(n_cols)] for r in range(n_rows)]
  span = {}
  for r in range(n_rows):
    if projected[r]:
      span[(r, 0)] = (1, n_cols)
      for c in range(n_cols):
        owner[r][c] = (r, 0)
  for box in boxes.get("table spanning cell", []):
    rs = [r for r in range(n_rows) if overlap_fraction(rows[r][1], rows[r][3], box[1], box[3]) >= 0.5]
    cs = [c for c in range(n_cols) if overlap_fraction(cols[c][0], cols[c][2], box[0], box[2]) >= 0.5]
    if not rs or not cs or len(rs) * len(cs) < 2:
      continue
    if rs != list(range(rs[0], rs[-1] + 1)) or cs != list(range(cs[0], cs[-1] + 1)):
      raise Skip("spanning cell is not a block")
    if any(projected[r] for r in rs):
      continue  # the row already spans the table
    if any(owner[r][c] != (r, c) for r in rs for c in cs):
      raise Skip("spanning cells overlap")
    span[(rs[0], cs[0])] = (len(rs), len(cs))
    for r in rs:
      for c in cs:
        owner[r][c] = (rs[0], cs[0])
  # Words to cells by centre.
  texts = {}
  placed = 0
  for w in sorted(words, key=lambda w: (w.get("block_num", 0), w.get("line_num", 0), w.get("span_num", 0))):
    x0, y0, x1, y1 = w["bbox"]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if not (table[0] - 1 <= cx <= table[2] + 1 and table[1] - 1 <= cy <= table[3] + 1):
      continue
    r = next((i for i in range(n_rows) if rows[i][1] <= cy <= rows[i][3]), None)
    c = next((i for i in range(n_cols) if cols[i][0] <= cx <= cols[i][2]), None)
    if r is None or c is None:
      continue
    text = w.get("text", "").strip()
    if text:
      texts.setdefault(owner[r][c], []).append(text)
      placed += 1
  if placed < 2:
    raise Skip("fewer than two words in the table")
  if any(unreadable(t) for cell in texts.values() for t in cell):
    raise Skip("text layer has replacement or private-use characters")
  parts = ["<table>"]
  section = None
  for r in range(n_rows):
    want = "thead" if header[r] else "tbody"
    if want != section:
      if section:
        parts.append(f"</{section}>")
      parts.append(f"<{want}>")
      section = want
    parts.append("<tr>")
    for c in range(n_cols):
      if owner[r][c] != (r, c):
        continue
      tag = "th" if header[r] or projected[r] else "td"
      rowspan, colspan = span.get((r, c), (1, 1))
      attrs = (f' rowspan="{rowspan}"' if rowspan > 1 else "") + (f' colspan="{colspan}"' if colspan > 1 else "")
      text = html_lib.escape(" ".join(texts.get((r, c), [])), quote=False)
      parts.append(f"<{tag}{attrs}>{text}</{tag}>")
    parts.append("</tr>")
  parts.append(f"</{section}></table>")
  return "".join(parts), table


def unreadable(text):
  """True when the text layer lost a character: U+FFFD, private-use, unassigned, surrogate or control characters."""
  for ch in set(text):
    category = unicodedata.category(ch)
    if ch == "\ufffd" or category in ("Co", "Cn", "Cs") or (category == "Cc" and ch not in "\n\t"):
      return True
  return False


def members(path):
  with tarfile.open(path, "r|gz") as tar:
    for m in tar:
      if m.isfile():
        yield os.path.basename(m.name), tar.extractfile(m).read()


def main():
  raw, out, fraction = sys.argv[1], sys.argv[2], float(sys.argv[3])
  revision = json.load(open(os.path.join(raw, "REVISION.json")))
  with tarfile.open(os.path.join(raw, "PubTables-1M-Structure_Filelists.tar.gz"), "r:gz") as tar:
    listing = tar.extractfile("train_filelist.txt").read().decode().split()
  train = {os.path.splitext(os.path.basename(x))[0] for x in listing}
  chosen = {n for n in train if keep_fraction("PubTables-1M:" + n, fraction)}
  print(f"train tables {len(train)}, sampled {len(chosen)}", flush=True)
  writer = Writer(out)
  annotations = {}
  for name, data in members(os.path.join(raw, "PubTables-1M-Structure_Annotations_Train.tar.gz")):
    stem = os.path.splitext(name)[0]
    if stem in chosen:
      annotations[stem] = data
  print(f"annotations read: {len(annotations)}", flush=True)
  tables = {}
  for name, data in members(os.path.join(raw, "PubTables-1M-Structure_Table_Words.tar.gz")):
    stem = name[:-len("_words.json")] if name.endswith("_words.json") else None
    if stem in annotations:
      try:
        tables[stem] = build_table(parse_boxes(annotations[stem].decode()), json.loads(data))
      except Skip as e:
        writer.drop(str(e))
      except Exception as e:  # pylint: disable=broad-except
        writer.drop(f"bad annotation: {type(e).__name__}")
  for stem in annotations:
    if stem not in tables and stem in chosen:
      pass
  print(f"tables built: {len(tables)}", flush=True)
  done = set()
  for name, data in members(os.path.join(raw, "PubTables-1M-Structure_Images_Train.tar.gz")):
    stem = os.path.splitext(name)[0]
    if stem not in tables or stem in done:
      continue
    table_html, box = tables[stem]
    if len(table_html) > 12000:
      writer.drop("table HTML over 12000 characters")
      continue
    try:
      im = Image.open(io.BytesIO(data)).convert("RGB")
      w, h = im.size
      crop = (max(0, int(box[0]) - MARGIN), max(0, int(box[1]) - MARGIN), min(w, int(box[2]) + MARGIN + 1),
              min(h, int(box[3]) + MARGIN + 1))
      if crop[2] - crop[0] < 16 or crop[3] - crop[1] < 16:
        writer.drop("table box under 16 pixels")
        continue
      buf = io.BytesIO()
      im.crop(crop).save(buf, format="JPEG", quality=95)
    except Exception:  # pylint: disable=broad-except
      writer.drop("bad image")
      continue
    rel = f"{stem[:6]}/{stem}.jpg"
    writer.save_image(rel, buf.getvalue())
    rid = f"PubTables-1M:{stem}"
    writer.add(rid, [rel], [(pick(TABLE_PROMPTS, rid), table_html)])
    done.add(stem)
  missing = len(tables) - len(done) - writer.dropped.get("table HTML over 12000 characters", 0)
  if missing > 0:
    writer.dropped["no image in the archive, or image dropped"] = missing
  writer.close({"source": "PubTables-1M", "repo": revision["repo"], "revision": revision["sha"],
                "split": "train (PubTables-1M-Structure train_filelist.txt)", "licence": "CDLA-Permissive-2.0 (dataset card)",
                "sample_fraction": fraction, "sampled": len(chosen), "request_templates": list(TABLE_PROMPTS),
                "image": f"cropped to the table box plus {MARGIN} px"})


if __name__ == "__main__":
  main()
