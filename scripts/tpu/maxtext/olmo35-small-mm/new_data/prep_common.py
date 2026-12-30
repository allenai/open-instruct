"""Shared helpers for turning a downloaded dataset into a prepared image source.

A prepared source is a directory with
  images/...            image files
  prepared.jsonl        one chat row per line, the format OLMo-core's NemotronVlDataset reads:
                        {"id", "messages": [{"role": "user", "content": [{"type": "image", "image": <path under
                        images/>}, ..., {"type": "text", "text": <request>}]}, {"role": "assistant", "content": [<answer>]}]}
  manifest.json         where it came from and what was dropped
"""
import hashlib
import json
import os


def pick(templates, key):
  """One template per row, fixed by the row id (stable across reruns)."""
  h = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
  return templates[h % len(templates)]


def keep_fraction(key, fraction):
  """A seeded yes/no per row id."""
  h = int.from_bytes(hashlib.sha256(("keep:" + key).encode()).digest()[:8], "big")
  return h / 2**64 < fraction


def row(row_id, image_paths, turns):
  """A chat row with the images first, then the (request, answer) turns."""
  messages = []
  for i, (question, answer) in enumerate(turns):
    content = [{"type": "image", "image": p} for p in image_paths] if i == 0 else []
    content.append({"type": "text", "text": question})
    messages.append({"role": "user", "content": content})
    messages.append({"role": "assistant", "content": [answer]})
  return {"id": row_id, "messages": messages}


def file_sha256(path):
  digest = hashlib.sha256()
  with open(path, "rb") as fh:
    for chunk in iter(lambda: fh.read(1 << 20), b""):
      digest.update(chunk)
  return digest.hexdigest()


def refresh_manifest(out_dir):
  """After rows were removed from a prepared source: make the manifest's row count and checksum match the file."""
  path = os.path.join(out_dir, "prepared.jsonl")
  manifest_path = os.path.join(out_dir, "manifest.json")
  manifest = json.load(open(manifest_path, encoding="utf-8"))
  with open(path, "rb") as fh:
    rows = sum(1 for _ in fh)
  assert manifest["rows"] == rows, (manifest["rows"], rows)
  manifest["prepared_sha256"] = file_sha256(path)
  with open(manifest_path, "w", encoding="utf-8") as fh:
    json.dump(manifest, fh, indent=1, ensure_ascii=False)
  return manifest["prepared_sha256"]


class Writer:
  """Writes images under <out>/images and rows to <out>/prepared.jsonl; counts what was dropped and why."""

  def __init__(self, out_dir):
    self.out_dir = out_dir
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    self._fh = open(os.path.join(out_dir, "prepared.jsonl.tmp"), "w", encoding="utf-8")
    self.rows = 0
    self.dropped = {}

  def drop(self, reason):
    self.dropped[reason] = self.dropped.get(reason, 0) + 1

  def save_image(self, rel_path, data):
    path = os.path.join(self.out_dir, "images", rel_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
      fh.write(data)

  def add(self, row_id, image_paths, turns):
    self._fh.write(json.dumps(row(row_id, image_paths, turns), ensure_ascii=False) + "\n")
    self.rows += 1

  def close(self, manifest):
    self._fh.close()
    final = os.path.join(self.out_dir, "prepared.jsonl")
    os.replace(final + ".tmp", final)
    digest = hashlib.sha256()
    with open(final, "rb") as fh:
      for chunk in iter(lambda: fh.read(1 << 20), b""):
        digest.update(chunk)
    manifest = dict(manifest, rows=self.rows, dropped=self.dropped, prepared_sha256=digest.hexdigest())
    with open(os.path.join(self.out_dir, "manifest.json"), "w", encoding="utf-8") as fh:
      json.dump(manifest, fh, indent=1, ensure_ascii=False)
    print(json.dumps({k: manifest[k] for k in ("source", "rows", "dropped")}, ensure_ascii=False))
