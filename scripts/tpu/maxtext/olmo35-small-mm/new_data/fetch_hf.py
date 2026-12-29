#!/usr/bin/env python3
"""Download named files of a public Hugging Face dataset at a pinned revision, anonymously.

  fetch_hf.py <repo> <dest dir> <pattern> [<pattern> ...]      patterns are fnmatch globs on repo paths
Writes <dest>/REVISION.json (repo, sha, files with sizes) so a prepared source can cite what it was built from.
Files that already exist with the right size are kept.
"""
import concurrent.futures
import fnmatch
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

UA = "dataset-survey"


def main():
  repo, dest, patterns = sys.argv[1], sys.argv[2], sys.argv[3:]
  req = urllib.request.Request(f"https://huggingface.co/api/datasets/{repo}?blobs=true", headers={"User-Agent": UA})
  with urllib.request.urlopen(req, timeout=120) as r:
    info = json.load(r)
  sha = info["sha"]
  files = [(s["rfilename"], s.get("size") or 0) for s in info["siblings"]
           if any(fnmatch.fnmatch(s["rfilename"], p) for p in patterns)]
  if not files:
    raise SystemExit(f"{repo}: no file matches {patterns}")
  os.makedirs(dest, exist_ok=True)

  def fetch(item):
    name, size = item
    out = os.path.join(dest, name)
    if os.path.exists(out) and os.path.getsize(out) == size:
      return name, "kept"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    url = f"https://huggingface.co/datasets/{repo}/resolve/{sha}/{name}"
    for attempt in range(12):
      if pace:
        with lock:  # at most one request start per `pace` seconds across all workers
          wait = next_start[0] - time.time()
          next_start[0] = max(time.time(), next_start[0]) + pace
        if wait > 0:
          time.sleep(wait)
      proc = subprocess.run(["curl", "-sS", "-L", "--fail", "-A", UA, "-o", out + ".part", "-w", "%{http_code}", url],
                            capture_output=True, text=True)
      if proc.returncode == 0 and os.path.getsize(out + ".part") == size:
        os.replace(out + ".part", out)
        return name, "ok"
      if "429" in proc.stdout or "429" in proc.stderr:  # rate limited: back off, all workers
        with lock:
          next_start[0] = max(next_start[0], time.time() + 60 * (1 + attempt))
    return name, "FAILED"

  many = len(files) > 100
  pace = 0.22 if many else 0.0  # about 4.5 requests a second for repos of many small files
  lock, next_start = threading.Lock(), [0.0]
  workers = 8 if many else 6
  with concurrent.futures.ThreadPoolExecutor(workers) as pool:
    results = list(pool.map(fetch, files))
  failed = [n for n, st in results if st == "FAILED"]
  with open(os.path.join(dest, "REVISION.json"), "w") as fh:
    json.dump({"repo": repo, "sha": sha, "license_tag": info.get("cardData", {}).get("license"),
               "patterns": patterns, "files": [{"path": n, "size": s} for n, s in files], "failed": failed}, fh, indent=1)
  print(f"{repo}@{sha[:10]}: {len(files)} files, {sum(s for _, s in files) / 1e9:.2f} GB, failed {len(failed)}")
  sys.exit(1 if failed else 0)


if __name__ == "__main__":
  main()
