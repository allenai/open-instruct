#!/usr/bin/env python3
"""Prepare H325's second source, allenai/pixmo-point-explanations, from the copy on weka.

  prep_h325.py pointexp <point-explanations dir (datasets save_to_disk, split train)> <out dir>

Run with python -I: the dataset and its images are downloaded data.

Conventions
  - Only the `train` split of the copy on weka is read (that copy's `validation` split is 1,024 rows its downloader
    set aside from the same Hugging Face train split; it stays unused).
  - One row per image with up to MAX_TURNS of its questions as turns; an image with more is split into near-equal
    rows, in the questions' order.
  - An answer is the dataset's `parsed_response` with every <|POINT|> replaced by the trainer's point tag, the one
    every pointing source in v5 renders (OLMo-core grounding.format_points_tag):
    <points coords="1 1 XXX YYY 2 XXX YYY">text</points>, XXX and YYY being the position as a fraction of the image's
    width and height times 1000, rounded, three digits, points sorted by (x, y) and numbered from 1. The text is the
    dataset's inline text for that point. The dataset's separate alt text is not written.
  - Questions whose answer has no point are kept: they are part of the dataset.
  - An image is dropped if its file is missing or does not open; its bytes are copied unchanged.
"""
import glob
import io
import os
import sys

import pyarrow.ipc as ipc
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_common import Writer  # noqa: E402

MAX_TURNS = 6
EXT = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp", "GIF": "gif", "BMP": "bmp", "TIFF": "tif", "MPO": "jpg"}


def one_line(text):
  return " ".join((text or "").split())


def grid(value):
  return min(1000, max(0, int(round(float(value) * 10.0))))


def points_tag(points, label):
  pts = sorted((grid(x), grid(y)) for x, y in points)
  body = " ".join(f"{i} {x:03d} {y:03d}" for i, (x, y) in enumerate(pts, start=1))
  return f'<points coords="1 {body}">{label}</points>'


def answer_text(parsed, inline, alt, points, w):
  parts = parsed.split("<|POINT|>")
  if len(parts) - 1 != len(points) or len(inline) != len(points):
    w.drop("question: points and text do not line up")
    return None
  out = [parts[0]]
  for k, pts in enumerate(points):
    label = one_line(inline[k]) or one_line(alt[k] if k < len(alt) else "")
    if not pts or not label:
      w.drop("question: a point without coordinates or text")
      return None
    out.append(points_tag(pts, label))
    out.append(parts[k + 1])
  return " ".join("".join(out).split())


def pointexp(src, out_dir):
  files = sorted(glob.glob(os.path.join(src, "train", "data-*.arrow")))
  rows = []
  for f in files:
    rows += ipc.open_stream(f).read_all().to_pylist()
  w = Writer(out_dir)
  stats = {"images": 0, "questions": 0, "questions_with_a_point": 0, "points": 0, "formats": {}, "modes": {}}
  for r in rows:
    path = r["image"]
    try:
      data = open(path, "rb").read()
      im = Image.open(io.BytesIO(data))
      im.load()
    except Exception:
      w.drop("image: missing or unreadable")
      continue
    if min(im.size) < 16:
      w.drop("image: a side under 16 pixels")
      continue
    turns = []
    for q, parsed, alt, inline, points in zip(r["question"], r["parsed_response"], r["alt_text"], r["inline_text"], r["points"]):
      q = one_line(q)
      if not q or not parsed:
        w.drop("question: empty question or answer")
        continue
      a = answer_text(parsed, inline, alt, points, w)
      if not a:
        continue
      turns.append((q, a))
      stats["questions"] += 1
      stats["questions_with_a_point"] += bool(points)
      stats["points"] += sum(len(p) for p in points)
    if not turns:
      w.drop("image: no usable question")
      continue
    sha = os.path.basename(path)
    rel = f"{sha[:2]}/{sha}.{EXT.get(im.format, 'img')}"
    w.save_image(rel, data)
    stats["images"] += 1
    stats["formats"][im.format] = stats["formats"].get(im.format, 0) + 1
    stats["modes"][im.mode] = stats["modes"].get(im.mode, 0) + 1
    n_rows = -(-len(turns) // MAX_TURNS)
    size = -(-len(turns) // n_rows)
    for c in range(n_rows):
      w.add(f"PixMoPointExplanations:{sha[:16]}:{c}", [rel], turns[c * size:(c + 1) * size])
  w.close({"source": "allenai/pixmo-point-explanations (train), copy at " + src, "license": "ODC-BY 1.0",
           "text_written_by": "Claude (the dataset's answers); questions by annotators", "max_turns": MAX_TURNS, **stats})


if __name__ == "__main__":
  if len(sys.argv) != 4 or sys.argv[1] != "pointexp":
    raise SystemExit(__doc__)
  pointexp(sys.argv[2], sys.argv[3])
