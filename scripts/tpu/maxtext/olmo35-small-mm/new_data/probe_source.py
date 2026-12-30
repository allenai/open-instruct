#!/usr/bin/env python3
"""Load prepared sources through OLMo-core's own dataset class and measure what the mixture needs.

  probe_source.py <name>=<source dir>[:p_high_res[:max_images[:message_weight]]] ... [--n 2000] [--show 1] [--out file.json]
  probe_source.py --mixture <mixture.json> --only <name>[,<name>...] [--n 2000] [--show 1] [--out file.json]
For each source: rows, mean sequence tokens (MEAN_TOKENS), mean sum of loss masks (MEAN_LOSS_WEIGHTS), image-token
share, percentiles, and the share of sampled rows that fail to build. Uses the v5 mixture's tokenizer settings and
its Nemotron source config as the template, so a source measured here is built exactly as it will train.
Run with PYTHONPATH=<OLMo-core at the training image's commit>/src.
"""
import json
import random
import sys

import numpy as np

V5 = "/root/wt/maxtext-seedpair/src/maxtext/configs/olmo/olmo_mm/olmo35_small_mmsft_images_s2v5_3p0b.json"


def source_config(template, name, directory, p_high_res, max_images, message_weight=None):
  cfg = dict(template)
  cfg.update(name=name, jsonl_path=f"{directory}/prepared.jsonl", image_root=f"{directory}/images", think="strip",
             p_high_res=p_high_res, max_images=max_images)
  if message_weight is not None:  # v5's pointing sources weight their answers at 0.2
    cfg["message_weight"] = message_weight
  return cfg


def main():
  args = sys.argv[1:]
  n = int(args[args.index("--n") + 1]) if "--n" in args else 2000
  show = int(args[args.index("--show") + 1]) if "--show" in args else 1
  out_path = args[args.index("--out") + 1] if "--out" in args else None
  specs = [a for a in args if "=" in a]
  v5 = json.load(open(V5))
  ds = v5["dataset"]
  template = ds["sources"]["v5_nemotron_mulberry"]
  sources = {}
  for spec in specs:
    name, rest = spec.split("=", 1)
    parts = rest.split(":")
    sources[name] = source_config(template, name, parts[0], float(parts[1]) if len(parts) > 1 else 0.5,
                                  int(parts[2]) if len(parts) > 2 else 8,
                                  float(parts[3]) if len(parts) > 3 else None)
  if "--mixture" in args:  # probe sources exactly as a finished mixture file configures them
    mix = json.load(open(args[args.index("--mixture") + 1]))["dataset"]
    for name in args[args.index("--only") + 1].split(","):
      sources[name] = mix["sources"][name]
    ds = mix
  mini = {k: v for k, v in ds.items() if k not in ("sources", "target_loss_mass", "mean_loss_weight")}
  mini["sources"] = sources
  mini["target_loss_mass"] = {k: 1.0 / len(sources) for k in sources}
  mini["mean_loss_weight"] = {k: 1.0 for k in sources}
  from olmo_core.data.multimodal.alignment import MultimodalMixtureConfig  # pylint: disable=import-outside-toplevel

  mixture = MultimodalMixtureConfig.from_dict(mini).build()
  tokenizer = None
  report = {}
  for name, dataset in zip(mixture.names, mixture.datasets):
    tokenizer = tokenizer or getattr(dataset, "tokenizer", None)
    rng = random.Random(0)
    idx = rng.sample(range(len(dataset)), min(n, len(dataset)))
    lengths, losses, image_tokens, failed, first = [], [], [], 0, None
    for i in idx:
      try:
        ex = dataset[i]
      except Exception as e:  # pylint: disable=broad-except
        failed += 1
        if failed <= 2:
          print(f"{name} row {i} failed: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
        continue
      ids = np.asarray(ex["input_ids"])
      lengths.append(int(ids.shape[-1]))
      losses.append(float(np.asarray(ex["loss_masks"]).sum()))
      image_tokens.append(int((ids >= 100278).sum()))
      if first is None:
        first = ex
    q = lambda v, p: float(np.percentile(v, p)) if v else None
    report[name] = {
        "rows": len(dataset), "sampled": len(idx), "failed": failed,
        "mean_tokens": float(np.mean(lengths)) if lengths else None, "mean_loss_weight": float(np.mean(losses)) if losses else None,
        "mean_image_tokens": float(np.mean(image_tokens)) if image_tokens else None,
        "tokens_p50_p90_p99_max": [q(lengths, 50), q(lengths, 90), q(lengths, 99), max(lengths) if lengths else None],
        "loss_p50_p90_max": [q(losses, 50), q(losses, 90), max(losses) if losses else None],
        "keys": sorted(first) if first else None,
    }
    print(name, json.dumps(report[name]))
    for _ in range(show if first is not None else 0):
      ids = np.asarray(first["input_ids"]).reshape(-1)
      text_ids = [int(t) for t in ids if t < 100278]
      decoded = tokenizer.decode(text_ids) if hasattr(tokenizer, "decode") else str(text_ids[:80])
      print(f"--- {name} first sampled example, text tokens only ({len(ids)} tokens, {int((ids >= 100278).sum())} image tokens):")
      print(decoded[:1500])
      mask = np.asarray(first["loss_masks"]).reshape(-1)
      sup = [int(t) for t, m in zip(ids, mask) if m > 0 and t < 100278]
      print("--- supervised part:", (tokenizer.decode(sup) if hasattr(tokenizer, "decode") else "")[:600])
  if out_path:
    with open(out_path, "w") as fh:
      json.dump(report, fh, indent=1)


if __name__ == "__main__":
  main()
