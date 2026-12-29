#!/usr/bin/env python3
"""olmOCR-synthmix-1025's training pages, laid out the way OLMo-core's OlmOcrMixDataset reads olmOCR-mix-1025.

  prep_synthmix.py <raw dir> <out dir>

Writes <out>/00_documents_train.parquet (id, url, page_number, pdf_relpath, primary_language, natural_text),
<out>/pdfs/synthmix/<category>/<page>.pdf and <out>/manifest.json, so the source trains through the same class,
prompts and answer format as the mixture's existing olmocr_documents source, with no new loader code.
A page is dropped, and counted by reason, when its markdown has no front matter, its text is empty, its rotation
is not marked valid and zero, or its PDF is missing or does not hold exactly one page.
"""
import collections
import json
import os
import re
import shutil
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pypdfium2

NAME = re.compile(r"^(pdf_\d+)_page(\d+)$")


def front_matter(text):
  """(fields, body) of a markdown file that starts with a '---' block, or (None, text)."""
  if not text.startswith("---\n"):
    return None, text
  end = text.find("\n---\n", 4)
  if end < 0:
    return None, text
  fields = {}
  for line in text[4:end].splitlines():
    key, sep, value = line.partition(":")
    if sep:
      fields[key.strip()] = value.strip()
  return fields, text[end + 5:]


def main():
  raw, out = sys.argv[1], sys.argv[2]
  training = os.path.join(raw, "training")
  urls = {}
  for name in sorted(os.listdir(os.path.join(raw, "metadata"))):
    category = name[: -len(".jsonl")]
    with open(os.path.join(raw, "metadata", name)) as f:
      for line in f:
        if line.strip():
          rec = json.loads(line)
          urls[(category, rec["pdf_id"], int(rec["page_number"]))] = rec["source_url"]
  rows, dropped, per_category = [], collections.Counter(), collections.Counter()
  for category in sorted(os.listdir(training)):
    cat_dir = os.path.join(training, category)
    if not os.path.isdir(cat_dir):
      continue
    for name in sorted(os.listdir(cat_dir)):
      if not name.endswith(".md"):
        continue
      stem = name[:-3]
      m = NAME.match(stem)
      if not m:
        dropped["unexpected file name"] += 1
        continue
      with open(os.path.join(cat_dir, name), encoding="utf-8") as f:
        fields, body = front_matter(f.read())
      if fields is None:
        dropped["no front matter"] += 1
        continue
      if fields.get("is_rotation_valid") != "True" or fields.get("rotation_correction") != "0":
        dropped["rotation not valid and zero"] += 1
        continue
      body = body.strip()
      if not body:
        dropped["empty text"] += 1
        continue
      pdf = os.path.join(cat_dir, stem + ".pdf")
      if not os.path.isfile(pdf):
        dropped["pdf missing"] += 1
        continue
      try:
        doc = pypdfium2.PdfDocument(pdf)
        pages = len(doc)
        doc.close()
      except Exception:  # an unreadable PDF is a dropped page, not a crash
        dropped["pdf unreadable"] += 1
        continue
      if pages != 1:
        dropped["pdf not one page"] += 1
        continue
      dest = os.path.join(out, "pdfs", "synthmix", category, stem + ".pdf")
      os.makedirs(os.path.dirname(dest), exist_ok=True)
      shutil.copyfile(pdf, dest)
      page = int(m.group(2))
      rows.append({
          "id": f"synthmix/{category}/{stem}",
          "url": urls.get((category, m.group(1), page), ""),
          "page_number": page,
          "pdf_relpath": f"pdf_tarballs/synthmix.tar.gz:{category}/{stem}.pdf",
          "primary_language": fields.get("primary_language", ""),
          "natural_text": body,
      })
      per_category[category] += 1
  table = pa.Table.from_pylist(rows, schema=pa.schema([
      ("id", pa.string()), ("url", pa.string()), ("page_number", pa.int64()), ("pdf_relpath", pa.string()),
      ("primary_language", pa.string()), ("natural_text", pa.string())]))
  pq.write_table(table, os.path.join(out, "00_documents_train.parquet"))
  manifest = {"source": "allenai/olmOCR-synthmix-1025 training/", "rows": len(rows), "per_category": dict(per_category),
              "dropped": dict(dropped), "with_source_url": sum(1 for r in rows if r["url"]),
              "languages": dict(collections.Counter(r["primary_language"] for r in rows))}
  with open(os.path.join(out, "manifest.json"), "w") as f:
    json.dump(manifest, f, indent=1)
  print(json.dumps(manifest))


if __name__ == "__main__":
  main()
