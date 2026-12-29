#!/usr/bin/env python3
"""Derive a "bundle" image mixture from an existing mixture file: keep the image-token dose, shrink every existing
source to `keep` of it, and give the rest to new sources.

  make_bundle_mixture.py <spec.json> <out.json>

Spec: {"base": <mixture json>, "keep": 0.9, "new_sources": {<name>: {"token_share": <share of the whole dose>,
"mean_tokens": .., "mean_loss_weight": .., "rows": .., "max_epochs": .. (optional), "template": <existing source
whose config is copied>, "overrides": {..}}}}

The loader draws source n in proportion to target_loss_mass[n] / mean_loss_weight[n], i.e. to its expected examples.
An existing source's examples are base_loss_mass[n] / mean_loss_weight[n]; scaling them by `keep` scales its tokens by
the same factor, so no token measurement of the existing sources is needed. A new source gets
token_share * dose / mean_tokens examples. The dose, and with it the image rows and the step count, do not change.
"""
import copy
import json
import sys


def main():
  spec_path, out_path = sys.argv[1], sys.argv[2]
  spec = json.load(open(spec_path))
  base = json.load(open(spec["base"]))
  keep = float(spec["keep"])
  new = spec["new_sources"]
  ds, schedule = base["dataset"], base["schedule"]
  dose = float(schedule["image_dose_tokens"])
  share_sum = sum(float(s["token_share"]) for s in new.values())
  if abs(share_sum - (1.0 - keep)) > 1e-9:
    raise SystemExit(f"new sources hold {share_sum:.6f} of the dose, but keep={keep} leaves {1.0 - keep:.6f}")
  clash = sorted(set(new) & set(ds["sources"]))
  if clash:
    raise SystemExit(f"new source names already in the base mixture: {clash}")

  tlm, mlw = ds["target_loss_mass"], dict(ds["mean_loss_weight"])
  base_mass = float(schedule["image_loss_mass"])
  examples = {n: keep * tlm[n] * base_mass / mlw[n] for n in tlm}
  if abs(sum(examples.values()) / keep - float(schedule["image_examples"])) > 1e-6 * float(schedule["image_examples"]):
    raise SystemExit("base examples do not add up to schedule.image_examples; the base file is not self-consistent")
  sources = copy.deepcopy(ds["sources"])
  report = []
  for name, s in new.items():
    n_examples = float(s["token_share"]) * dose / float(s["mean_tokens"])
    epochs = n_examples / float(s["rows"])
    if "max_epochs" in s and epochs > float(s["max_epochs"]) + 1e-9:
      raise SystemExit(f"{name}: {epochs:.2f} passes over {s['rows']} rows exceeds max_epochs={s['max_epochs']}")
    cfg = copy.deepcopy(ds["sources"][s["template"]])
    cfg.update(s.get("overrides", {}))
    if "name" in cfg:
      cfg["name"] = name
    sources[name] = cfg
    examples[name] = n_examples
    mlw[name] = float(s["mean_loss_weight"])
    report.append((name, float(s["token_share"]), n_examples, epochs))
  mass = {n: examples[n] * mlw[n] for n in examples}
  total_mass = sum(mass.values())

  out = copy.deepcopy(base)
  out["dataset"]["sources"] = sources
  out["dataset"]["target_loss_mass"] = {n: mass[n] / total_mass for n in examples}
  out["dataset"]["mean_loss_weight"] = mlw
  text_supervised = float(schedule["text_supervised_tokens"])
  out["schedule"].update(image_examples=sum(examples.values()), image_loss_mass=total_mass,
                         image_loss_share=total_mass / (total_mass + text_supervised))
  out["schedule"]["bundle"] = {
      "spec": spec.get("name", spec_path), "base": spec["base"], "keep": keep,
      "new_sources": {n: {"token_share": t, "examples": e, "passes_over_rows": p, "loss_share": mass[n] / total_mass}
                      for n, t, e, p in report}}
  out["_note"] = (base.get("_note", "") + f" Bundle {spec.get('name', '')}: existing sources scaled to {keep} of the image "
                  f"tokens, {', '.join(new)} added at {share_sum:.4f} by make_bundle_mixture.py.").strip()
  with open(out_path, "w") as f:
    json.dump(out, f, indent=1)

  print(f"dose {dose:.3e} tokens, unchanged; image rows {schedule['OLMO_MM_IMAGE_ROWS']}, steps {schedule['OLMO_MM_SCHEDULE_STEPS']}")
  print(f"image examples {schedule['image_examples']:.0f} -> {sum(examples.values()):.0f}; "
        f"image loss share {schedule['image_loss_share']:.4f} -> {out['schedule']['image_loss_share']:.4f}")
  for n, t, e, p in report:
    print(f"  {n}: {100 * t:.2f}% of tokens, {e:.0f} examples, {p:.2f} passes, {100 * mass[n] / total_mass:.2f}% of image loss")
  kept_loss = sum(mass[n] for n in tlm) / total_mass
  print(f"  existing sources: {100 * keep:.1f}% of tokens, {100 * kept_loss:.2f}% of image loss")


if __name__ == "__main__":
  main()
