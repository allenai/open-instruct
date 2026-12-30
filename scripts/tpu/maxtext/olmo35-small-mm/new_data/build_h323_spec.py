#!/usr/bin/env python3
"""Write the H323 bundle spec from the sources' manifests (row counts) and probes (mean tokens, mean loss weight).

  build_h323_spec.py <out spec.json>

Shares are fractions of the image-token dose; the eight add up to 0.10 and existing sources keep 0.90. A probe is
accepted only if it measured the file the manifest describes (same row count) and no sampled row failed.
"""
import json
import sys

B = "/weka/oe-training-default/jasonr/v8-new-data"
BASE = "/root/wt/maxtext-seedpair/src/maxtext/configs/olmo/olmo_mm/olmo35_small_mmsft_images_s2v5_3p0b.json"
# name: (source dir, probe file, share of image tokens, extra overrides, max passes over the source or None)
SOURCES = {
    "h323_visualwebinstruct": ("visualwebinstruct", "probe_h323_vwi.json", 0.035, {"max_images": 5}, None),
    "h323_chartnet": ("chartnet", "probe_h323_chartnet.json", 0.018, {}, None),
    "h323_spiqa_captions": ("spiqa_captions", "probe_h323_spiqa_captions.json", 0.018, {}, None),
    "h323_cosyn_graphic": ("cosyn_graphic", "probe_h323_cosyn_graphic.json", 0.012, {}, None),
    "h323_cosyn_circuit": ("cosyn_circuit", "probe_h323_cosyn_circuit.json", 0.005, {}, None),
    "h323_sujet_finance": ("sujet_finance", "probe_h323_sujet_finance.json", 0.005, {}, None),
    "h323_cosyn_nutrition": ("cosyn_nutrition", "probe_h323_cosyn_nutrition.json", 0.004, {}, None),
    "h323_reachqa": ("reachqa", "probe_h323_reachqa.json", 0.003, {}, 1.2),
}


def main():
  new, sampled = {}, []
  for name, (directory, probe_file, share, extra, max_epochs) in SOURCES.items():
    manifest = json.load(open(f"{B}/sources/{directory}/manifest.json"))
    probe = json.load(open(f"{B}/logs/{probe_file}"))[name]
    assert probe["rows"] == manifest["rows"], (name, probe["rows"], manifest["rows"])
    assert probe["failed"] == 0, (name, probe["failed"])
    overrides = {"jsonl_path": f"{B}/sources/{directory}/prepared.jsonl", "image_root": f"{B}/sources/{directory}/images",
                 "p_high_res": 0.5}
    overrides.update(extra)
    new[name] = {"token_share": share, "mean_tokens": round(probe["mean_tokens"], 2),
                 "mean_loss_weight": round(probe["mean_loss_weight"], 2), "rows": manifest["rows"],
                 "prepared_sha256": manifest["prepared_sha256"], "template": "v5_nemotron_sat_spatial_qa", "overrides": overrides}
    if max_epochs:
      new[name]["max_epochs"] = max_epochs
    sampled.append(f"{name} {probe['sampled']}")
  spec = {"name": "h323-sci10", "base": BASE, "keep": 0.9, "new_sources": new,
          "measured_by": "scripts/probe_source.py with OLMo-core 9772e6e51, 0 failed rows; sampled rows per source: " + ", ".join(sampled),
          "rows_note": "Rows and means are those of the final files, after the leak, blank-image and transparency steps."}
  json.dump(spec, open(sys.argv[1], "w"), indent=1)
  print(json.dumps({n: (s["token_share"], s["rows"], s["mean_tokens"], s["mean_loss_weight"]) for n, s in new.items()}))


if __name__ == "__main__":
  main()
