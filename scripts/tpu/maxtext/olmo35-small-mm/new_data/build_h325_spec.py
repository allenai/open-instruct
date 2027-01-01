#!/usr/bin/env python3
"""Write the H325 bundle spec from the sources' manifests (row counts) and probes (mean tokens, mean loss weight).

  build_h325_spec.py <out spec.json> <share of oi_count> <share of point explanations> [--provisional]

Shares are fractions of the image-token dose; existing sources keep the rest pro rata. The shares are set by passes,
not the other way round: the counting set is shown at most twice (once per loader style, on average) and the point
explanations at most once; the spec records the ceilings as max_epochs and the mixture builder refuses more. A probe
is accepted only if it measured the data the manifest describes (same row count) and no sampled row failed.
--provisional writes the spec without the counting source's probe (placeholder means), only to give the probe a
mixture entry to load.

Settings: the counting set is read by v5's own PixMo-Count source config (class, prompts, styles, crops, answer
weight 0.2) with dataset_path pointing at the generated set; nothing else differs. The point explanations are chat
rows read like v5's document and chart sources (24 crops half of the time); their answers are prose with inline
points, so they keep the default answer weight.
"""
import hashlib
import json
import sys

B = "/weka/oe-training-default/jasonr/v8-new-data"
BASE = "/root/wt/maxtext-seedpair/src/maxtext/configs/olmo/olmo_mm/olmo35_small_mmsft_images_s2v5_3p0b.json"


def sha256(path):
  digest = hashlib.sha256()
  with open(path, "rb") as fh:
    for chunk in iter(lambda: fh.read(1 << 20), b""):
      digest.update(chunk)
  return digest.hexdigest()


def main():
  out, share_count, share_exp = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
  provisional = "--provisional" in sys.argv
  new, sampled = {}, []

  manifest = json.load(open(f"{B}/sources/oi_count/manifest.json"))
  arrow = f"{B}/sources/oi_count/dataset/train/data-00000-of-00001.arrow"
  entry = {"token_share": share_count, "mean_tokens": 1800.0, "mean_loss_weight": 10.0, "rows": manifest["images_written"],
           "dataset_sha256": sha256(arrow), "max_epochs": 2.0, "template": "pixmo_count_v2", "overrides": {"dataset_path": f"{B}/sources/oi_count/dataset"}}
  if not provisional:
    probe = json.load(open(f"{B}/logs/probe_h325_oi_count.json"))["h325_oi_count"]
    assert probe["rows"] == manifest["images_written"], (probe["rows"], manifest["images_written"])
    assert probe["failed"] == 0, probe["failed"]
    entry.update(mean_tokens=round(probe["mean_tokens"], 2), mean_loss_weight=round(probe["mean_loss_weight"], 2))
    sampled.append(f"h325_oi_count {probe['sampled']}")
  new["h325_oi_count"] = entry

  manifest = json.load(open(f"{B}/sources/pixmo_point_explanations/manifest.json"))
  probe = json.load(open(f"{B}/logs/probe_h325_pointexp.json"))["h325_point_explanations"]
  assert probe["rows"] == manifest["rows"], (probe["rows"], manifest["rows"])
  assert probe["failed"] == 0, probe["failed"]
  new["h325_point_explanations"] = {
      "token_share": share_exp, "mean_tokens": round(probe["mean_tokens"], 2), "mean_loss_weight": round(probe["mean_loss_weight"], 2),
      "rows": manifest["rows"], "prepared_sha256": manifest["prepared_sha256"], "max_epochs": 1.0, "template": "v5_nemotron_sat_spatial_qa",
      "overrides": {"jsonl_path": f"{B}/sources/pixmo_point_explanations/prepared.jsonl",
                    "image_root": f"{B}/sources/pixmo_point_explanations/images", "p_high_res": 0.5, "max_images": 1}}
  sampled.append(f"h325_point_explanations {probe['sampled']}")

  keep = round(1.0 - share_count - share_exp, 6)
  spec = {"name": "h325-count%d" % round(100 * (1.0 - keep)), "base": BASE, "keep": keep, "new_sources": new,
          "measured_by": "scripts/probe_source.py with OLMo-core 9772e6e51, 0 failed rows; sampled rows per source: " + ", ".join(sampled),
          "rows_note": "Rows and means are those of the final data: the counting set after the completeness check, the leak drop and the "
                       "non-RGB drop; the point explanations after the leak drop."}
  json.dump(spec, open(out, "w"), indent=1)
  print(json.dumps({n: (s["token_share"], s["rows"], s["mean_tokens"], s["mean_loss_weight"]) for n, s in new.items()}))


if __name__ == "__main__":
  main()
