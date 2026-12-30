#!/usr/bin/env python3
"""Write the H324 bundle spec from the sources' manifests (row counts) and probes (mean tokens, mean loss weight).

  build_h324_spec.py <out spec.json>

Shares are fractions of the image-token dose; the five add up to 0.10 and existing sources keep 0.90. A probe is
accepted only if it measured the file the manifest describes (same row count) and no sampled row failed.

Settings per source follow the v5 source of the same kind: the two click sources are cut into up to 24 crops every
time and weight their answers at 0.2, as gui_syn_points does; screenshot questions use 24 crops half of the time, as
v5's document and chart sources do; DOCCI a quarter of the time, as pixmo_cap does; a Docmatix document is two to
four page images, each cut into up to 8 crops (the loader's rule for rows with several images).
"""
import json
import sys

B = "/weka/oe-training-default/jasonr/v8-new-data"
BASE = "/root/wt/maxtext-seedpair/src/maxtext/configs/olmo/olmo_mm/olmo35_small_mmsft_images_s2v5_3p0b.json"
# name: (source dir, probe file, share of image tokens, overrides)
SOURCES = {
    "h324_docmatix": ("docmatix", "probe_h324_docmatix.json", 0.044, {"p_high_res": 0.0, "max_images": 4}),
    "h324_groundcua": ("groundcua", "probe_h324_groundcua.json", 0.025, {"p_high_res": 1.0, "max_images": 1, "message_weight": 0.2}),
    "h324_molmoweb_qa": ("molmoweb_qa", "probe_h324_molmoweb_qa.json", 0.018, {"p_high_res": 0.5, "max_images": 1}),
    "h324_molmoweb_ground": ("molmoweb_ground", "probe_h324_molmoweb_ground.json", 0.008, {"p_high_res": 1.0, "max_images": 1, "message_weight": 0.2}),
    "h324_docci": ("docci", "probe_h324_docci.json", 0.005, {"p_high_res": 0.25, "max_images": 1}),
}


def main():
  new, sampled = {}, []
  for name, (directory, probe_file, share, extra) in SOURCES.items():
    manifest = json.load(open(f"{B}/sources/{directory}/manifest.json"))
    probe = json.load(open(f"{B}/logs/{probe_file}"))[name]
    assert probe["rows"] == manifest["rows"], (name, probe["rows"], manifest["rows"])
    assert probe["failed"] == 0, (name, probe["failed"])
    overrides = {"jsonl_path": f"{B}/sources/{directory}/prepared.jsonl", "image_root": f"{B}/sources/{directory}/images"}
    overrides.update(extra)
    new[name] = {"token_share": share, "mean_tokens": round(probe["mean_tokens"], 2),
                 "mean_loss_weight": round(probe["mean_loss_weight"], 2), "rows": manifest["rows"],
                 "prepared_sha256": manifest["prepared_sha256"], "template": "v5_nemotron_sat_spatial_qa", "overrides": overrides}
    sampled.append(f"{name} {probe['sampled']}")
  spec = {"name": "h324-extras10", "base": BASE, "keep": 0.9, "new_sources": new,
          "measured_by": "scripts/probe_source.py with OLMo-core 9772e6e51, 0 failed rows; sampled rows per source: " + ", ".join(sampled),
          "rows_note": "Rows and means are those of the final files, after the leak, blank-image and transparency steps."}
  json.dump(spec, open(sys.argv[1], "w"), indent=1)
  print(json.dumps({n: (s["token_share"], s["rows"], s["mean_tokens"], s["mean_loss_weight"]) for n, s in new.items()}))


if __name__ == "__main__":
  main()
