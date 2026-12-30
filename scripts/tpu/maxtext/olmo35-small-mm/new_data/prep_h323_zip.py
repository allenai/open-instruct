#!/usr/bin/env python3
"""Prepare the two H323 sources whose images sit in zip archives.

  prep_h323_zip.py spiqa <raw dir> <out dir> <spiqa_charxiv_papers.json>
  prep_h323_zip.py vwi   <raw dir> <out dir> <v5_visualwebinstruct_questions.json>
Run with python -I: the raw files are downloaded data.

  prep_h323_zip.py spiqa_captions <raw dir> <out dir> <spiqa_charxiv_papers.json> <images dir of a spiqa run>

SPIQA (google/spiqa, train): one question per figure or table of a paper. Papers whose figures are also in CharXiv
are left out. Half of the rows (by row id) show the caption above the question; half ask for the answer alone and
half for the answer with the dataset's explanation of what in the figure supports it.
NOT USED FOR TRAINING: the questions and answers were written by a model and too many are wrong (6 of 14 checkable
sampled answers contradicted their figure). The spiqa mode stays because it extracts the images.

SPIQA captions (spiqa_captions): the same figures with the authors' own captions, which are the only labels used.
Half of the rows ask which of four captions from the same paper belongs to the figure, in the multiple-choice form
of OLMo-core's SftFormatter ("<question>\nOnly return the correct answer option.\nA. ..." answered "B. <caption>");
the other rows, and figures of papers with too few other captions, ask for the caption itself. A leading "Table 2:"
is cut from every caption, and a caption that refers to another figure, table, section or equation of its paper is
used only as a matching row (it could not be written from the figure alone).

VisualWebInstruct (TIGER-Lab, visualwebinstruct_qa.jsonl): the file repeats a question once per sampled answer;
the first answer of each (images, question) pair is kept. Rows without an image, with more than 5 images, or whose
question v5 already trains on are left out.
"""
import collections
import hashlib
import io
import json
import multiprocessing
import os
import random
import re
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image  # noqa: E402

from prep_common import Writer, keep_fraction, pick  # noqa: E402

EXPLAIN = (
    "Explain your answer.",
    "Answer, then explain how the {kind} supports it.",
    "Give the answer and the evidence for it in the {kind}.",
    "Answer and justify it from the {kind}.",
)
NEGATIVE = re.compile(
    r"^(the (figure|table|image|paper|passage|caption|text) (does not|doesn't|do not)|it is not possible|cannot be "
    r"determined|i cannot|unanswerable|not enough information|the answer cannot)", re.I)
VWI_SUFFIX = re.compile(r"\s*please conclude your answer as answer: xxx at the end if possible\.?\s*$", re.I)
MAX_CHARS = 6000
MAX_IMAGES = 5
OK_FORMATS = {"PNG", "JPEG", "WEBP", "GIF", "BMP"}


def norm_question(q):
  q = VWI_SUFFIX.sub("", q.replace("<image>", " ").strip())
  return re.sub(r"\s+", " ", q).strip().lower()


def text_ok(text):
  return isinstance(text, str) and text.strip() and "\ufffd" not in text and len(text) <= MAX_CHARS


def extract_worker(args):
  """Copy zip members to files; returns {member: reason} for the ones that are not usable images."""
  zip_path, jobs = args
  bad = {}
  with zipfile.ZipFile(zip_path) as zf:
    for member, dest in jobs:
      try:
        data = zf.read(member)
      except KeyError:
        bad[member] = "image missing from the archive"
        continue
      try:
        im = Image.open(io.BytesIO(data))
        im.verify()
        w, h = im.size
        if im.format not in OK_FORMATS:
          bad[member] = f"image format {im.format}"
        elif min(w, h) < 16:
          bad[member] = "image side under 16 px"
        elif w * h > 40_000_000:
          bad[member] = "image over 40 megapixels"
      except Exception:  # pylint: disable=broad-except
        bad[member] = "image does not decode"
      if member in bad:
        continue
      os.makedirs(os.path.dirname(dest), exist_ok=True)
      with open(dest, "wb") as fh:
        fh.write(data)
  return bad


def extract(zip_path, jobs, workers=24):
  jobs = sorted(set(jobs))
  chunks = [jobs[i::workers] for i in range(workers)]
  bad = {}
  with multiprocessing.Pool(workers) as pool:
    for part in pool.imap_unordered(extract_worker, [(zip_path, c) for c in chunks if c]):
      bad.update(part)
  return bad


def spiqa(raw_dir, out_dir, exclude_path):
  papers = json.load(open(os.path.join(raw_dir, "train_val", "SPIQA_train.json"), encoding="utf-8"))
  exclude = set()
  for info in json.load(open(exclude_path))["papers"].values():
    exclude.update(info["spiqa_ids"])
  writer = Writer(out_dir)
  rows, jobs, excluded_papers = [], [], 0
  for pid, paper in papers.items():
    if pid in exclude:
      excluded_papers += 1
      writer.dropped["paper also in CharXiv"] = writer.dropped.get("paper also in CharXiv", 0) + len(paper["qa"])
      continue
    for qa in paper["qa"]:
      fig = paper["all_figures"].get(qa.get("reference"))
      q, a, e = (qa.get("question") or "").strip(), (qa.get("answer") or "").strip(), (qa.get("explanation") or "").strip()
      if fig is None:
        writer.drop("reference figure not listed")
      elif not (text_ok(q) and text_ok(a)):
        writer.drop("empty, over-long or unreadable question or answer")
      elif NEGATIVE.search(a):
        writer.drop("answer says the figure does not show it")
      else:
        row_id = f"SPIQA:{pid}:{qa['reference']}"
        kind = "table" if fig.get("content_type") == "table" else "figure"
        caption = re.sub(r"\s+", " ", fig.get("caption") or "").strip()
        prompt = q
        if caption and text_ok(caption) and keep_fraction("cap:" + row_id, 0.5):
          prompt = f"Caption: {caption}\n\n{q}"
        if text_ok(e) and keep_fraction("exp:" + row_id, 0.5):
          prompt = f"{prompt} {pick(EXPLAIN, row_id).format(kind=kind)}"
          a = f"{a} {e}"
        member = f"SPIQA_train_val_Images/{pid}/{qa['reference']}"
        rel = f"{pid}/{qa['reference']}"
        rows.append((row_id, member, rel, prompt, a))
        jobs.append((member, os.path.join(out_dir, "images", rel)))
  bad = extract(os.path.join(raw_dir, "train_val", "SPIQA_train_val_Images.zip"), jobs)
  seen = set()
  for row_id, member, rel, prompt, answer in rows:
    if member in bad:
      writer.drop(bad[member])
    elif row_id in seen:
      writer.drop("second question on the same figure")
    else:
      seen.add(row_id)
      writer.add(row_id, [rel], [(prompt, answer)])
  writer.close({"source": "google/spiqa train", "raw_dir": raw_dir, "papers": len(papers),
                "papers_left_out_for_charxiv": excluded_papers, "exclude_list": exclude_path})


def vwi(raw_dir, out_dir, v5_questions_path):
  v5 = set(json.load(open(v5_questions_path, encoding="utf-8")))
  writer = Writer(out_dir)
  rows, jobs, seen, read = [], [], set(), 0
  per_images = collections.Counter()
  with open(os.path.join(raw_dir, "visualwebinstruct_qa.jsonl"), encoding="utf-8") as fh:
    for line in fh:
      rec = json.loads(line)
      read += 1
      images = rec.get("image") or []
      if not images:
        writer.drop("no image")
        continue
      key = (tuple(images), norm_question(rec["question"]))
      if key in seen:
        writer.drop("further sampled answer to the same question")
        continue
      seen.add(key)
      if len(images) > MAX_IMAGES:
        writer.drop(f"more than {MAX_IMAGES} images")
      elif key[1] in v5:
        writer.drop("question already in v5's subset")
      elif not (text_ok(rec["question"]) and text_ok(rec["answer"])):
        writer.drop("empty, over-long or unreadable question or answer")
      elif len(set(images)) != len(images):
        writer.drop("same image listed twice")
      else:
        rows.append((f"VisualWebInstruct:{rec['idx']}", images, rec["question"].strip(), rec["answer"].strip()))
        jobs.extend((m, os.path.join(out_dir, "images", m)) for m in images)
  bad = extract(os.path.join(raw_dir, "images.zip"), jobs)
  for row_id, images, question, answer in rows:
    reasons = [bad[m] for m in images if m in bad]
    if reasons:
      writer.drop(reasons[0])
      continue
    per_images[len(images)] += 1
    writer.add(row_id, images, [(question, answer)])
  writer.close({"source": "TIGER-Lab/VisualWebInstruct visualwebinstruct_qa.jsonl", "raw_dir": raw_dir, "records_read": read,
                "rows_by_image_count": dict(sorted(per_images.items())), "v5_questions": v5_questions_path})


MATCH_QUESTIONS = (
    "Which caption belongs to this {kind}?",
    "Which of these captions describes this {kind}?",
    "Select the caption that matches this {kind} from a research paper.",
    "This {kind} is from a research paper. Which caption is its own?",
)
CAPTION_REQUESTS = (
    "Write the caption for this {kind} from a research paper.",
    "What would this {kind}'s caption be in the paper it comes from?",
    "Give this {kind} the caption it would have in a scientific paper.",
    "Write a caption for this {kind} in the style of a research paper.",
)
CAPTION_MIN, CAPTION_MAX, OPTION_MAX = 30, 600, 400
LABEL = re.compile(r"^(?:figure|fig\.?|table|tab\.?)\s*(?:\d+|[IVXLC]+)\s*[.:]?\s*", re.I)
# A caption that points at other parts of its paper cannot be written from the figure alone.
CROSS_REFERENCE = re.compile(r"\b(?:figs?|figures?|tables?|tab|section|sec|appendix|eqs?|equation|algorithm|alg)\s*\.?\s*\(?[\dA-Z]", re.I)


def seeded(key):
  return random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big"))


def spiqa_captions(raw_dir, out_dir, exclude_path, images_dir):
  papers = json.load(open(os.path.join(raw_dir, "train_val", "SPIQA_train.json"), encoding="utf-8"))
  exclude = set()
  for info in json.load(open(exclude_path))["papers"].values():
    exclude.update(info["spiqa_ids"])
  writer = Writer(out_dir)
  kinds = collections.Counter()
  for pid, paper in papers.items():
    if pid in exclude:
      writer.dropped["paper also in CharXiv"] = writer.dropped.get("paper also in CharXiv", 0) + len(paper["all_figures"])
      continue
    figures = []
    for name, fig in paper["all_figures"].items():
      caption = LABEL.sub("", re.sub(r"\s+", " ", fig.get("caption") or "").strip())
      figures.append((name, "table" if fig.get("content_type") == "table" else "figure", caption))
    for name, kind, caption in figures:
      row_id = f"SPIQA-cap:{pid}:{name}"
      rel = f"{pid}/{name}"
      if not os.path.exists(os.path.join(images_dir, rel)):
        writer.drop("image not extracted (unusable image, or its question row was dropped)")
        continue
      if not (CAPTION_MIN <= len(caption) <= CAPTION_MAX) or "\ufffd" in caption:
        writer.drop(f"caption under {CAPTION_MIN} or over {CAPTION_MAX} characters, or unreadable")
        continue
      rng = seeded(row_id)
      others = sorted({c for n, _, c in figures if n != name and c != caption and CAPTION_MIN <= len(c) <= OPTION_MAX})
      same_kind = sorted({c for n, k, c in figures if n != name and k == kind and c != caption and CAPTION_MIN <= len(c) <= OPTION_MAX})
      can_match = len(others) >= 3 and len(caption) <= OPTION_MAX
      points_elsewhere = bool(CROSS_REFERENCE.search(caption))
      if points_elsewhere and not can_match:
        writer.drop("caption refers to another figure, table or section, and its paper has too few captions to match against")
        continue
      if can_match and (points_elsewhere or keep_fraction("match:" + row_id, 0.5)):
        pool = same_kind if len(same_kind) >= 3 else others
        options = rng.sample(pool, 3) + [caption]
        rng.shuffle(options)
        letters = "ABCD"
        question = pick(MATCH_QUESTIONS, row_id).format(kind=kind)
        prompt = question + "\nOnly return the correct answer option.\n" + "\n".join(f"{l}. {o}" for l, o in zip(letters, options))
        answer = f"{letters[options.index(caption)]}. {caption}"
        kinds["match"] += 1
      else:
        prompt = pick(CAPTION_REQUESTS, row_id).format(kind=kind)
        answer = caption
        kinds["caption"] += 1
      writer.add(row_id, [rel], [(prompt, answer)])
  writer.close({"source": "google/spiqa train, figures with the authors' captions", "raw_dir": raw_dir, "papers": len(papers),
                "images_dir": images_dir, "rows_by_task": dict(kinds), "exclude_list": exclude_path})


if __name__ == "__main__":
  {"spiqa": spiqa, "vwi": vwi, "spiqa_captions": spiqa_captions}[sys.argv[1]](*sys.argv[2:])
