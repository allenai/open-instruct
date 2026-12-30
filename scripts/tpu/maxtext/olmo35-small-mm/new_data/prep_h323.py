#!/usr/bin/env python3
"""Prepare the chart, figure and coursework sources of H323 from their downloaded files.

  prep_h323.py reachqa   <raw dir> <out dir>
  prep_h323.py sujet     <raw dir> <out dir>
  prep_h323.py cosyn     <raw dir>/<subset> <out dir>      (subset: circuit, graphic or nutrition)
  prep_h323.py chartnet  <raw dir>/core_permissive <out dir>
Run with python -I: the raw files are downloaded data.

Conventions
  - One row per image; a source with several questions on an image gives them as turns of one conversation.
  - CoSyn circuit and graphic follow v5's cosyn_*_exp sources (OLMo-core sft_formatter): the request is the question
    plus "Provide reasoning steps and then give the short answer." and the answer is "<explanation> Answer: <answer>".
    CoSyn nutrition follows v5's cosyn_document: the bare question and the short answer.
"""
import glob
import hashlib
import io
import json
import multiprocessing
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyarrow.parquet as pq  # noqa: E402
from PIL import Image  # noqa: E402

from prep_common import Writer, pick  # noqa: E402

COT_SUFFIX = " Provide reasoning steps and then give the short answer."  # OLMo-core CHAIN_OF_THOUGHT_PROMPTS[0]
DESCRIBE_CHART = (
    "Describe this chart.",
    "Summarize what this chart shows.",
    "Write a detailed description of this chart: its type, axes, series and the main patterns.",
    "What does this chart show? Describe it in detail.",
    "Explain this chart to someone who cannot see it.",
    "Give a full summary of this figure.",
)
CHART_CSV = (
    "Now give the data plotted in the chart as CSV.",
    "Extract the chart's underlying data as a CSV table.",
    "Write out the values shown in the chart as CSV, with a header row.",
    "Convert the chart to a CSV data table.",
)
MAX_CSV_CHARS = 1500
MAX_ANSWER_CHARS = 6000
EXT = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp", "GIF": "gif", "BMP": "bmp"}


class Skip(Exception):
  pass


def image_ext(data, min_side=16, max_pixels=40_000_000):
  try:
    im = Image.open(io.BytesIO(data))
    im.verify()
  except Exception as exc:  # pylint: disable=broad-except
    raise Skip("image does not decode") from exc
  w, h = im.size
  if min(w, h) < min_side:
    raise Skip("image side under 16 px")
  if w * h > max_pixels:
    raise Skip("image over 40 megapixels")
  if im.format not in EXT:
    raise Skip(f"image format {im.format}")
  return EXT[im.format]


def clean(text):
  if not isinstance(text, str):
    raise Skip("text field is not a string")
  text = text.replace("\r\n", "\n").strip()
  if not text:
    raise Skip("empty question or answer")
  if "\ufffd" in text:
    raise Skip("replacement character in text")
  if len(text) > MAX_ANSWER_CHARS:
    raise Skip(f"text over {MAX_ANSWER_CHARS} characters")
  return text


def cosyn_record(rec, subset):
  qa = rec["qa_pairs"]
  qs, es, ans = qa["question"], qa["explanation"], qa["answer"]
  if not qs or not (len(qs) == len(es) == len(ans)):
    raise Skip("question, explanation and answer lists differ in length or are empty")
  turns = []
  for q, e, a in zip(qs, es, ans):
    q, a = clean(q), clean(str(a))
    if subset == "nutrition":
      turns.append((q, a))
    else:
      turns.append((q + COT_SUFFIX, f"{clean(e)} Answer: {a}"))
  return f"CoSyn-{subset}:{rec['id']}", [rec["image"]["bytes"]], turns


def chartnet_record(rec, _):
  summary = clean(rec["summary"])
  turns = [(pick(DESCRIBE_CHART, "d:" + rec["id"]), summary)]
  csv = (rec["csv"] or "").replace("\r\n", "\n").strip()
  if csv and len(csv) <= MAX_CSV_CHARS and "\ufffd" not in csv and csv.count("\n") >= 1:
    turns.append((pick(CHART_CSV, "c:" + rec["id"]), csv))
  return f"ChartNet:{rec['id']}", [rec["image"]["bytes"]], turns


def sujet_record(rec, shard):
  try:
    pairs = json.loads(rec["qa_pairs"])
  except Exception as exc:  # pylint: disable=broad-except
    raise Skip("qa_pairs is not JSON") from exc
  turns = []
  for p in pairs if isinstance(pairs, list) else []:
    if isinstance(p, dict) and isinstance(p.get("question"), str) and isinstance(p.get("answer"), (str, int, float)):
      try:
        turns.append((clean(p["question"]), clean(str(p["answer"]))))
      except Skip:
        continue
  if not turns:
    raise Skip("no usable question in qa_pairs")
  return f"SujetFinance:{shard}:{rec['doc_id']}", [rec["image"]["bytes"]], turns


RECORD = {"cosyn": cosyn_record, "chartnet": chartnet_record, "sujet": sujet_record}


def shard_worker(args):
  kind, path, out_dir, subset, columns = args
  shard = os.path.basename(path).rsplit(".", 1)[0].split("-of-")[0]
  rows, dropped, turns_total = [], {}, 0
  pf = pq.ParquetFile(path)
  n = 0
  for batch in pf.iter_batches(batch_size=64, columns=columns):
    for rec in batch.to_pylist():
      n += 1
      try:
        row_id, images, turns = RECORD[kind](rec, subset if kind == "cosyn" else shard)
        rels = []
        for j, data in enumerate(images):
          ext = image_ext(data)
          rel = f"{shard}/{n - 1:06d}{'' if len(images) == 1 else '_%d' % j}.{ext}"
          path_out = os.path.join(out_dir, "images", rel)
          os.makedirs(os.path.dirname(path_out), exist_ok=True)
          with open(path_out, "wb") as fh:
            fh.write(data)
          rels.append(rel)
        rows.append((row_id, rels, turns))
        turns_total += len(turns)
      except Skip as skip:
        dropped[str(skip)] = dropped.get(str(skip), 0) + 1
  return rows, dropped, n, turns_total


def run_shards(kind, raw_dir, out_dir, source, columns, subset=None):
  paths = sorted(glob.glob(os.path.join(raw_dir, "**", "*.parquet"), recursive=True))
  assert paths, f"no parquet files under {raw_dir}"
  writer = Writer(out_dir)
  seen, read, turns_total = set(), 0, 0
  with multiprocessing.Pool(min(12, len(paths))) as pool:
    for rows, dropped, n, turns in pool.imap(shard_worker, [(kind, p, out_dir, subset, columns) for p in paths]):
      read += n
      turns_total += turns
      for reason, count in dropped.items():
        writer.dropped[reason] = writer.dropped.get(reason, 0) + count
      for row_id, rels, row_turns in rows:
        if row_id in seen:
          writer.drop("duplicate id")
          continue
        seen.add(row_id)
        writer.add(row_id, rels, row_turns)
  writer.close({"source": source, "raw_dir": raw_dir, "files": len(paths), "records_read": read, "turns": turns_total})


def reachqa(raw_dir, out_dir):
  """Rows are one question each; questions on the same image become turns of one row."""
  paths = sorted(glob.glob(os.path.join(raw_dir, "**", "*.parquet"), recursive=True))
  writer = Writer(out_dir)
  groups, order, read, kinds = {}, [], 0, {}
  for path in paths:
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
      for rec in batch.to_pylist():
        read += 1
        data = rec["image"]["bytes"]
        key = hashlib.md5(data).hexdigest()
        try:
          turn = (clean(rec["question"]), clean(rec["answer"]))
        except Skip as skip:
          writer.drop(str(skip))
          continue
        kinds[rec["qa_type"]] = kinds.get(rec["qa_type"], 0) + 1
        if key not in groups:
          groups[key] = (data, [])
          order.append(key)
        if turn not in groups[key][1]:
          groups[key][1].append(turn)
        else:
          writer.drop("repeated question and answer on the same image")
  turns_total = 0
  for i, key in enumerate(order):
    data, turns = groups[key]
    try:
      rel = f"{i // 2000:03d}/{key[:16]}.{image_ext(data)}"
    except Skip as skip:
      writer.drop(str(skip))
      continue
    writer.save_image(rel, data)
    writer.add(f"ReachQA:{key[:16]}", [rel], turns)
    turns_total += len(turns)
  writer.close({"source": "hewei2001/ReachQA train", "raw_dir": raw_dir, "files": len(paths), "records_read": read,
                "turns": turns_total, "qa_types": kinds})


def main():
  kind, raw_dir, out_dir = sys.argv[1:4]
  if kind == "reachqa":
    reachqa(raw_dir, out_dir)
  elif kind == "sujet":
    run_shards("sujet", raw_dir, out_dir, "sujet-ai/Sujet-Finance-QA-Vision-100k train", ["doc_id", "image", "qa_pairs"])
  elif kind == "cosyn":
    subset = os.path.basename(os.path.normpath(raw_dir))
    assert subset in ("circuit", "graphic", "nutrition"), subset
    run_shards("cosyn", raw_dir, out_dir, f"allenai/CoSyn-400K {subset} train", ["id", "image", "qa_pairs"], subset)
  elif kind == "chartnet":
    run_shards("chartnet", raw_dir, out_dir, "ibm-granite/ChartNet core_permissive", ["id", "image", "csv", "summary"])
  else:
    raise SystemExit(f"unknown source {kind}")


if __name__ == "__main__":
  main()
