#!/usr/bin/env python3
"""Match rendered PDF pages against the eval reference list, in the leak scanner's output format.

  scan_pdf_pages.py <dir of PDFs (searched recursively)> <out dir> <source name> [name glob, default *.pdf]

Every page of every PDF is rendered with pdfium (longest side 1024) and passed to the scanner's match_image, so the
exact-md5, dHash and document-thumbnail rules are the v5 scan's. Writes <out>/<name>.flags.jsonl.gz, <name>.rows.json
(row index -> file and page) and <name>.report.json; summarize_new_sources.py then applies the verified thresholds.
"""
import fnmatch
import gzip
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, "/weka/oe-training-default/jasonr/leakcheck/scripts")
import pypdfium2  # noqa: E402
import scan_v5_source as scanner  # noqa: E402

KINDS = ["md5", "dhash", "docthumb"]
PAGES = []


def scan(i):
  path, page_no = PAGES[i]
  try:
    pdf = pypdfium2.PdfDocument(path)
    page = pdf[page_no]
    w, h = page.get_size()
    image = page.render(scale=1024.0 / max(w, h)).to_pil().convert("RGB")
    pdf.close()
    _, _, flags = scanner.match_image(image)
    return i, flags, None
  except Exception as e:  # pylint: disable=broad-except
    return i, [], type(e).__name__


def main():
  root, out, name = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
  pattern = sys.argv[4] if len(sys.argv) > 4 else "*.pdf"
  out.mkdir(parents=True, exist_ok=True)
  t0 = time.time()
  for d, _, files in sorted(os.walk(root)):
    for f in sorted(files):
      if fnmatch.fnmatch(f, pattern):
        path = os.path.join(d, f)
        try:
          pdf = pypdfium2.PdfDocument(path)
          n = len(pdf)
          pdf.close()
        except Exception:  # pylint: disable=broad-except
          n = 0
        PAGES.extend((path, k) for k in range(n))
  scanner.load_ref()
  labels = scanner.R["L"]
  failed, n_flags = 0, [0, 0, 0]
  with mp.get_context("fork").Pool(12) as pool, gzip.open(out / f"{name}.flags.jsonl.gz", "wt") as fh:
    for i, flags, err in pool.imap_unordered(scan, range(len(PAGES)), chunksize=16):
      failed += err is not None
      for r, kind, dist, mad in flags:
        n_flags[kind] += 1
        fh.write(json.dumps({"row": i, "k": 0, "ref": int(r), "label": str(labels[r]), "old": bool(r < scanner.N_OLD),
                             "kind": KINDS[kind], "dist": int(dist), "mad": round(float(mad), 2)}) + "\n")
  (out / f"{name}.rows.json").write_text(json.dumps([[os.path.relpath(p, root), k] for p, k in PAGES]))
  report = {"source": name, "status": "ok", "dataset_class": "rendered PDF pages", "rows_total": len(PAGES),
            "rows_scanned": len(PAGES), "rows_failed": failed, "images_hashed": len(PAGES) - failed, "unique_images": None,
            "flags_md5": n_flags[0], "flags_dhash": n_flags[1], "flags_docthumb": n_flags[2], "question_hits": 0,
            "partial_reason": None, "scan_seconds": round(time.time() - t0, 1)}
  (out / f"{name}.report.json").write_text(json.dumps(report, indent=1))
  print(json.dumps(report))


if __name__ == "__main__":
  main()
