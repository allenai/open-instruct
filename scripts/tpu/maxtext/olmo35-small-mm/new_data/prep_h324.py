#!/usr/bin/env python3
"""Prepare the screen, multi-page document and caption sources of H324 from their downloaded files.

  prep_h324.py groundcua       <raw dir>/extracted/groundcua_data <out dir> <dir of the screenshots: <platform>/<id>.png>
  prep_h324.py molmoweb_ground <raw dir of MolmoWebMix2-Grounding> <out dir>
  prep_h324.py molmoweb_qa     <raw dir of MolmoWebMix2-VQA> <out dir>
  prep_h324.py docmatix        <raw dir of Docmatix> <out dir>       (every data/*.parquet shard present)
  prep_h324.py tat_dqa         <raw dir of Leopard-Instruct>/tat_dqa <out dir>
  prep_h324.py docci           <raw dir of DOCCI> <out dir>          (docci_descriptions.jsonlines, docci_images.tar.gz)
Run with python -I: the raw files are downloaded data.

Conventions
  - One row per screenshot; several requests on a screenshot are turns of one conversation.
  - A click target is answered in the trainer's point form, the one v5's gui_syn_points source renders
    (OLMo-core grounding.format_points_tag): <points coords="1 1 XXX YYY">label</points>, XXX and YYY being the
    position as a fraction of the image's width and height times 1000, rounded, three digits. The label follows that
    loader's rule: the element's annotated name when the record has one, otherwise the request itself; lower case.
  - GroundCUA: the eight files of the authors' instruction-tuning set (the ones with an `instruction`); the element
    names and boxes are the human annotation, the instructions were written by a model from them. Up to
    MAX_TURNS instructions per screenshot, taken in turn from the instruction kinds. A name-only instruction (kinds
    in NAME_ONLY) is left out when another annotated element of that screenshot carries the same name.
  - MolmoWebMix2: the request is the text under "# GOAL"; clicks are stored on the 0-1000 grid already. The
    `pointing` files are PixMo-Points and CoSyn-point rows, which v5 already trains on, and are not read.
  - Docmatix: only documents of two to four pages (v5 has single-page document sources already); the pages are the
    row's images in reading order and up to MAX_DOC_TURNS of its question-answer pairs are the turns.
  - TAT-DQA (as packaged in Leopard-Instruct, one question per row): the questions on the same pages become turns
    of one row. The request and answer are rewritten to the form v5's cosyn_*_exp sources use (OLMo-core
    sft_formatter): the question plus "Provide reasoning steps and then give the short answer.", and
    "<reasoning> Answer: <answer>". The reasoning text is Leopard's (written by GPT-4o around the dataset's answer).
  - DOCCI: train split only; the request is one of the trainer's own caption prompts (OLMo-core
    sft_formatter.CAPTION_PROMPTS, which v5's pixmo_cap draws from) and the answer is the annotators' description.
"""
import glob
import hashlib
import io
import json
import multiprocessing
import os
import re
import sys
import tarfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyarrow.parquet as pq  # noqa: E402
from PIL import Image  # noqa: E402

from prep_common import Writer, pick  # noqa: E402

MAX_TURNS = 8
MAX_DOC_TURNS = 6
MAX_REQUEST_CHARS, MAX_LABEL_CHARS, MAX_ANSWER_CHARS = 400, 100, 2000
NAME_ONLY = ("direct_general_templates_instructions", "direct_text_instructions")
SAME_ELEMENT_PIXELS = 8
COT_SUFFIX = " Provide reasoning steps and then give the short answer."  # OLMo-core CHAIN_OF_THOUGHT_PROMPTS[0]
LEOPARD_SUFFIXES = (
    "Answer with a detailed explanation. Write your answer at the end.",
    "First think step by step, then answer the question with a single word or phrase.",
    "Let's think step by step. Answer the question with a single word or phrase in the end.",
    "Give a detailed reason and answer with a single word or phrase in the end.",
)
LEOPARD_ANSWER = re.compile(r"(.+?)\s*The answer is\s*(.+?)\.?\s*", re.S)
CAPTION_PROMPTS = (  # OLMo-core sft_formatter.CAPTION_PROMPTS, verbatim
    "Describe this image.", "Describe this image", "describe the image", "Write a long description of this image.",
    "caption the picture", "Caption", "caption", "Construct a long caption for this image", "Generate a caption",
    "Create a detailed caption", "Write a long caption", "Describe this image in detail", "Describe this",
    "describe this", "Caption this", "What can be seen in this image?", "What do you see in the image?",
    "Look at this photo carefully and then tell me about it in detail", "Write a long description of this image",
    "Tell me about this picture.", "Write a paragraph about this image.",
    "Look at this image carefully and then describe it in detail", "Generate a long caption about this image.",
)
GOAL = re.compile(r"(?:<image>\n)?(?:\w+: )?\n# GOAL\n(.*)\n\n# ACTION\n", re.S)
EXT = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}


def seeded(key):
  return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


def grid(value):
  return f"{min(1000, max(0, int(round(value)))):03d}"


def points_tag(x, y, label):
  """x and y on the 0-1000 grid."""
  return f'<points coords="1 1 {grid(x)} {grid(y)}">{label}</points>'


def one_line(text):
  return " ".join((text or "").split())


def image_size(path):
  try:
    with Image.open(path) as im:
      return path, im.size
  except Exception:  # pylint: disable=broad-except
    return path, None


def groundcua(raw_dir, out_dir, shots_dir):
  local = {}
  for platform in sorted(os.listdir(shots_dir)):
    for name in os.listdir(os.path.join(shots_dir, platform)):
      local[name[:-4]] = os.path.join(shots_dir, platform, name)
  writer = Writer(out_dir)
  named, candidates, read = {}, {}, {}
  for path in sorted(glob.glob(os.path.join(raw_dir, "*.json"))):
    kind = os.path.basename(path)[:-5]
    records = json.load(open(path, encoding="utf-8"))
    read[kind] = len(records)
    for rec in records:
      shot = rec["id"]
      if "bbox" in rec:
        x0, y0, x1, y1 = rec["bbox"]
        point = ((x0 + x1) / 2, (y0 + y1) / 2)
        name = one_line(rec.get("text")).lower()
        if name:
          named.setdefault(shot, []).append((name, point))
      else:
        point, name = tuple(rec["cordinate"]), ""
      if "instruction" not in rec:
        continue  # remaining_instructions.json: elements outside the instruction-tuning set; names only
      if shot not in local:
        writer.drop("screenshot not in the local copy")
        continue
      candidates.setdefault(shot, []).append((kind, one_line(rec["instruction"]), point, name))
  shots = sorted(candidates)
  with multiprocessing.Pool(16) as pool:
    sizes = dict(pool.imap_unordered(image_size, [local[s] for s in shots], chunksize=64))
  turns_total, kinds_used, platforms = 0, {}, {}
  for shot in shots:
    size = sizes[local[shot]]
    if size is None:
      writer.drop("screenshot does not decode")
      continue
    width, height = size
    by_kind = {}
    for kind, request, (px, py), name in candidates[shot]:
      label = name or request.lower()
      if not request or len(request) > MAX_REQUEST_CHARS:
        writer.drop("instruction empty or too long")
      elif len(label) > MAX_LABEL_CHARS:
        writer.drop("label too long")
      elif not (0 <= px <= width and 0 <= py <= height):
        writer.drop("target outside the screenshot")
      elif kind in NAME_ONLY and any(
          other == name and max(abs(ox - px), abs(oy - py)) > SAME_ELEMENT_PIXELS for other, (ox, oy) in named.get(shot, ())):
        writer.drop("name-only instruction, name shared by another element")
      else:
        by_kind.setdefault(kind, []).append((request, grid(1000 * px / width), grid(1000 * py / height), label))
    order = sorted(by_kind, key=lambda k: seeded(f"{shot}:{k}"))
    for kind in order:
      by_kind[kind].sort(key=lambda t: seeded(f"{shot}:{kind}:{t[0]}:{t[1]}:{t[2]}"))
    turns, seen_points, seen_requests, depth = [], set(), set(), 0
    while len(turns) < MAX_TURNS and any(depth < len(by_kind[k]) for k in order):
      for kind in order:
        if depth < len(by_kind[kind]) and len(turns) < MAX_TURNS:
          request, gx, gy, label = by_kind[kind][depth]
          if (gx, gy) in seen_points or request.lower() in seen_requests:
            continue
          seen_points.add((gx, gy))
          seen_requests.add(request.lower())
          turns.append((request, f'<points coords="1 1 {gx} {gy}">{label}</points>'))
          kinds_used[kind] = kinds_used.get(kind, 0) + 1
      depth += 1
    if not turns:
      writer.drop("screenshot left with no usable instruction")
      continue
    rel = f"{shot[:2]}/{shot}.png"
    target = os.path.join(out_dir, "images", rel)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    if not os.path.exists(target):
      os.link(local[shot], target)
    platform = os.path.basename(os.path.dirname(local[shot]))
    platforms[platform] = platforms.get(platform, 0) + 1
    writer.add(f"GroundCUA:{shot[:16]}", [rel], turns)
    turns_total += len(turns)
  writer.close({"source": "ServiceNow/GroundCUA instruction_tuning.tar.gz (train; the authors' instruction-tuning set)",
                "raw_dir": raw_dir, "screenshots_from": shots_dir, "records_read": read, "turns": turns_total,
                "turns_by_instruction_kind": kinds_used, "screenshots_by_platform": platforms,
                "max_turns_per_row": MAX_TURNS})


def molmoweb(kind, raw_dir, out_dir):
  prefixes = ("web_grounding-", "web_grounding_synthetic-") if kind == "molmoweb_ground" else ("screenshot_qa-",)
  paths = [p for p in sorted(glob.glob(os.path.join(raw_dir, "data", "*.parquet")))
           if os.path.basename(p).startswith(prefixes)]
  writer = Writer(out_dir)
  read, turns_total, by_origin, seen_images = 0, 0, {}, set()
  for path in paths:
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["sample_id", "messages", "images", "source"]):
      for rec in batch.to_pylist():
        read += 1
        if len(rec["images"]) != 1:
          writer.drop("not exactly one image")
          continue
        data = rec["images"][0]["bytes"]
        try:
          with Image.open(io.BytesIO(data)) as im:
            ext, (width, height) = EXT[im.format], im.size
        except Exception:  # pylint: disable=broad-except
          writer.drop("image does not decode or has another format")
          continue
        if min(width, height) < 64:
          writer.drop("image smaller than 64 pixels")
          continue
        messages = json.loads(rec["messages"])
        turns, seen = [], set()
        for user, reply in zip(messages[0::2], messages[1::2]):
          match = GOAL.fullmatch(user["content"]) if user["role"] == "user" and reply["role"] == "assistant" else None
          if match is None:
            writer.drop("turn not in the expected layout")
            continue
          request = one_line(match.group(1))
          action = json.loads(reply["content"])
          if not request or len(request) > MAX_REQUEST_CHARS or request.lower() in seen:
            writer.drop("request empty, too long or repeated on the image")
            continue
          if kind == "molmoweb_ground":
            if action.get("name") != "click" or not (0 <= action["x"] <= 1000 and 0 <= action["y"] <= 1000):
              writer.drop("not a click on the 0-1000 grid")
              continue
            if len(request) > MAX_LABEL_CHARS:
              writer.drop("label too long")
              continue
            answer = points_tag(action["x"], action["y"], request.lower())
          else:
            answer = (action.get("msg") or "").strip() if action.get("name") == "send_msg_to_user" else ""
            if not answer or len(answer) > MAX_ANSWER_CHARS:
              writer.drop("answer empty or too long")
              continue
          seen.add(request.lower())
          turns.append((request, answer))
        if not turns:
          writer.drop("row left with no usable turn")
          continue
        key = hashlib.md5(data).hexdigest()
        rel = f"{key[:2]}/{key}.{ext}"
        if key not in seen_images:
          seen_images.add(key)
          writer.save_image(rel, data)
        writer.add(f"MolmoWebMix2:{rec['sample_id']}", [rel], turns)
        turns_total += len(turns)
        by_origin[rec["source"]] = by_origin.get(rec["source"], 0) + 1
  name = "allenai/MolmoWebMix2-Grounding (web_grounding, web_grounding_synthetic)" if kind == "molmoweb_ground" \
      else "allenai/MolmoWebMix2-VQA (screenshot_qa)"
  writer.close({"source": name, "raw_dir": raw_dir, "files": len(paths), "records_read": read, "turns": turns_total,
                "rows_by_origin": by_origin, "distinct_images": len(seen_images)})


def docmatix(raw_dir, out_dir):
  paths = sorted(glob.glob(os.path.join(raw_dir, "data", "*.parquet")))
  writer = Writer(out_dir)
  read, turns_total, pages, seen_images = 0, 0, {}, set()
  for path in paths:
    shard = os.path.basename(path).split("-")[1]
    index = -1
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16):
      for rec in batch.to_pylist():
        read += 1
        index += 1
        row_id = f"Docmatix:{shard}:{index}"
        if not 2 <= len(rec["images"]) <= 4:
          writer.drop("one page" if len(rec["images"]) == 1 else "no page or more than four")
          continue
        rels, bad = [], False
        for image in rec["images"]:
          data = image["bytes"]
          try:
            with Image.open(io.BytesIO(data)) as im:
              ext, (width, height) = EXT[im.format], im.size
          except Exception:  # pylint: disable=broad-except
            bad = True
            break
          if min(width, height) < 200:
            bad = True
            break
          key = hashlib.md5(data).hexdigest()
          rels.append((f"{key[:2]}/{key}.{ext}", key, data))
        if bad:
          writer.drop("a page does not decode or is smaller than 200 pixels")
          continue
        pairs, seen = [], set()
        for text in rec["texts"]:
          question, answer = one_line(text["user"]), (text["assistant"] or "").strip()
          if not question or not answer or len(question) > MAX_REQUEST_CHARS or len(answer) > MAX_ANSWER_CHARS \
              or question.lower() in seen:
            writer.drop("question or answer empty, too long or repeated")
            continue
          seen.add(question.lower())
          pairs.append((question, answer))
        if not pairs:
          writer.drop("document left with no usable question")
          continue
        keep = sorted(sorted(range(len(pairs)), key=lambda i: seeded(f"{row_id}:{i}"))[:MAX_DOC_TURNS])
        for rel, key, data in rels:
          if key not in seen_images:
            seen_images.add(key)
            writer.save_image(rel, data)
        writer.add(row_id, [rel for rel, _, _ in rels], [pairs[i] for i in keep])
        turns_total += len(keep)
        pages[len(rels)] = pages.get(len(rels), 0) + 1
  writer.close({"source": "HuggingFaceM4/Docmatix (config images, train)", "raw_dir": raw_dir,
                "shards": [os.path.basename(p) for p in paths], "records_read": read, "turns": turns_total,
                "rows_by_pages": pages, "distinct_images": len(seen_images), "max_turns_per_row": MAX_DOC_TURNS})


def tat_dqa(raw_dir, out_dir):
  paths = sorted(glob.glob(os.path.join(raw_dir, "*.parquet")))
  writer = Writer(out_dir)
  read, groups, order, saved = 0, {}, [], set()
  for path in paths:
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16):
      for rec in batch.to_pylist():
        read += 1
        texts = rec["texts"]
        if len(texts) != 2 or texts[0]["from"] != "human" or texts[1]["from"] != "gpt":
          writer.drop("not one question and one answer")
          continue
        question = re.sub(r"^(?:<image>\s*)+", "", texts[0]["content"]).strip()
        suffix = next((x for x in LEOPARD_SUFFIXES if question.endswith(x)), None)
        answer = LEOPARD_ANSWER.fullmatch(texts[1]["content"].strip())
        if suffix is None or answer is None or texts[0]["content"].count("<image>") != len(rec["images"]):
          writer.drop("request or answer not in the expected layout")
          continue
        question = one_line(question[:-len(suffix)])
        reasoning, final = answer.group(1).strip(), one_line(answer.group(2))
        if not question or not final or len(question) > MAX_REQUEST_CHARS or len(reasoning) > MAX_ANSWER_CHARS:
          writer.drop("question or answer empty or too long")
          continue
        keys = tuple(hashlib.md5(image["bytes"]).hexdigest() for image in rec["images"])
        if not 2 <= len(keys) <= 5:
          writer.drop("fewer than two pages or more than five")
          continue
        if keys not in groups:
          for key, image in zip(keys, rec["images"]):
            if key not in saved:
              with Image.open(io.BytesIO(image["bytes"])) as im:
                ext = EXT[im.format]
              saved.add(key)
              writer.save_image(f"{key[:2]}/{key}.{ext}", image["bytes"])
          groups[keys] = []
          order.append(keys)
        turn = (question + COT_SUFFIX, f"{reasoning} Answer: {final}")
        if turn[0] in [t[0] for t in groups[keys]]:
          writer.drop("question repeated on the same pages")
        else:
          groups[keys].append(turn)
  exts = {}
  for name in os.listdir(os.path.join(out_dir, "images")):
    for fname in os.listdir(os.path.join(out_dir, "images", name)):
      exts[fname.split(".")[0]] = fname
  turns_total, pages = 0, {}
  for keys in order:
    turns = groups[keys]
    for start in range(0, len(turns), MAX_DOC_TURNS):
      part = turns[start:start + MAX_DOC_TURNS]
      row_id = "TAT-DQA:" + hashlib.md5(("".join(keys) + str(start)).encode()).hexdigest()[:16]
      writer.add(row_id, [f"{k[:2]}/{exts[k]}" for k in keys], part)
      turns_total += len(part)
      pages[len(keys)] = pages.get(len(keys), 0) + 1
  writer.close({"source": "wyu1/Leopard-Instruct tat_dqa (train)", "raw_dir": raw_dir, "files": len(paths),
                "records_read": read, "turns": turns_total, "rows_by_pages": pages, "distinct_images": len(saved),
                "max_turns_per_row": MAX_DOC_TURNS})


def docci(raw_dir, out_dir):
  writer = Writer(out_dir)
  wanted, read = {}, 0
  with open(os.path.join(raw_dir, "docci_descriptions.jsonlines"), encoding="utf-8") as fh:
    for line in fh:
      rec = json.loads(line)
      read += 1
      if rec["split"] != "train" or not rec["example_id"].startswith("train"):
        writer.drop("not the train split")
        continue
      text = (rec["description"] or "").strip()
      if len(text) < 50:
        writer.drop("description shorter than 50 characters")
        continue
      wanted[os.path.basename(rec["image_file"])] = (rec["example_id"], text)
  found = set()
  with tarfile.open(os.path.join(raw_dir, "docci_images.tar.gz"), "r:gz") as tar:
    for member in tar:
      name = os.path.basename(member.name)
      if not member.isfile() or name not in wanted or name in found:
        continue
      data = tar.extractfile(member).read()
      try:
        with Image.open(io.BytesIO(data)) as im:
          im.verify()
      except Exception:  # pylint: disable=broad-except
        writer.drop("image does not decode")
        continue
      found.add(name)
      writer.save_image(name, data)
  for name in sorted(wanted):
    example_id, text = wanted[name]
    if name not in found:
      writer.drop("image not in the archive")
      continue
    writer.add(f"DOCCI:{example_id}", [name], [(pick(CAPTION_PROMPTS, example_id), text)])
  writer.close({"source": "google/docci train (docci_descriptions.jsonlines, docci_images.tar.gz)", "raw_dir": raw_dir,
                "records_read": read})


def main():
  kind = sys.argv[1]
  if kind == "groundcua":
    groundcua(*sys.argv[2:5])
  elif kind in ("molmoweb_ground", "molmoweb_qa"):
    molmoweb(kind, *sys.argv[2:4])
  elif kind == "docmatix":
    docmatix(*sys.argv[2:4])
  elif kind == "tat_dqa":
    tat_dqa(*sys.argv[2:4])
  elif kind == "docci":
    docci(*sys.argv[2:4])
  else:
    raise SystemExit(f"unknown source {kind}")


if __name__ == "__main__":
  main()
