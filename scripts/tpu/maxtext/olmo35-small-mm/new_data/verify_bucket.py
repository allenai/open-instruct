#!/usr/bin/env python3
"""Check that the bucket mirror of prepared sources holds exactly what the rows use.

  verify_bucket.py <local sources dir> <gs://.../sources> <source> [<source> ...]

For each source: every image a row uses, prepared.jsonl and manifest.json are in the bucket with the local size; the
bucket holds nothing else; prepared.jsonl and manifest.json have the local checksum (md5, or crc32c for an object
that gsutil uploaded in parts: such composite objects have no md5, which an md5-only comparison reads as a mismatch).
A source without prepared.jsonl (olmOCR-mix layout: a parquet file and a pdfs/ tree; or a saved dataset beside its
images/ tree, as H325's counting set) is compared as a whole tree: every local file is in the bucket with its size
and nothing else is; the files outside pdfs/ and images/ have the local checksum.
"""
import base64
import hashlib
import json
import os
import subprocess
import sys


def images_of(row):
  return [p["image"] for m in row["messages"] for p in m["content"] if isinstance(p, dict) and p.get("type") == "image"]


def md5_b64(path):
  h = hashlib.md5()
  with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
      h.update(chunk)
  return base64.b64encode(h.digest()).decode()


def same_checksum(path, url):
  """True if the bucket object has the local file's md5, or its crc32c when the object stores no md5."""
  out = subprocess.run(["gsutil", "ls", "-L", url], capture_output=True, text=True).stdout
  stored = {k: l.split(":", 1)[1].strip() for l in out.splitlines() for k in ("md5", "crc32c") if f"Hash ({k})" in l}
  if "md5" in stored:
    return stored["md5"] == md5_b64(path)
  if "crc32c" in stored:
    out = subprocess.run(["gsutil", "hash", "-c", path], capture_output=True, text=True).stdout
    return [l.split(":", 1)[1].strip() for l in out.splitlines() if "Hash (crc32c)" in l] == [stored["crc32c"]]
  return False


def main():
  local, remote, sources = sys.argv[1], sys.argv[2].rstrip("/"), sys.argv[3:]
  ok = True
  for s in sources:
    root = os.path.join(local, s)
    if os.path.exists(os.path.join(root, "prepared.jsonl")):
      expected = {"prepared.jsonl", "manifest.json"}
      with open(os.path.join(root, "prepared.jsonl"), encoding="utf-8") as f:
        for line in f:
          expected.update("images/" + p for p in images_of(json.loads(line)))
      hashed = ("prepared.jsonl", "manifest.json")
    else:  # whole tree
      expected = {os.path.relpath(os.path.join(d, n), root) for d, _, names in os.walk(root) for n in names}
      hashed = tuple(sorted(p for p in expected if not p.startswith(("pdfs/", "images/"))))
    listing = subprocess.run(["gsutil", "ls", "-l", f"{remote}/{s}/**"], capture_output=True, text=True, check=True).stdout
    have = {}
    for line in listing.splitlines():
      parts = line.split()
      if len(parts) == 3 and parts[2].startswith("gs://"):
        have[parts[2][len(f"{remote}/{s}/"):]] = int(parts[0])
    missing = sorted(expected - set(have))
    extra = sorted(set(have) - expected)
    wrong_size = [p for p in expected & set(have) if os.path.getsize(os.path.join(local, s, p)) != have[p]]
    md5_bad = [name for name in hashed if not same_checksum(os.path.join(root, name), f"{remote}/{s}/{name}")]
    good = not (missing or extra or wrong_size or md5_bad)
    ok &= good
    print(f"{'OK  ' if good else 'FAIL'} {s}: {len(expected)} files expected, {len(have)} in bucket, missing {len(missing)}, "
          f"extra {len(extra)}, wrong size {len(wrong_size)}, checksum mismatch {md5_bad}", flush=True)
    for label, items in (("missing", missing), ("extra", extra), ("wrong size", wrong_size)):
      if items:
        print(f"     {label}: {items[:5]}")
  print("RESULT:", "PASS" if ok else "FAIL")
  sys.exit(0 if ok else 1)


if __name__ == "__main__":
  main()
