#!/usr/bin/env python3
"""Check a 20-step gate of a bundle mixture against the control gate's host logs.

  check_bundle_gate.py <reference log dir> <gate log dir> <bundle mixture.json> <bundle spec.json>

A bundle changes only the image mixture, so against the control gate:
  - the same hosts load data, and every row line has the same rows (text entries and image slots);
  - host batches that hold only text rows have the reference's hashes; batches with an image row do not;
  - every loading host builds every source of the reference with the same row counts, plus each new source with the
    row count the spec gives, and nothing else;
  - no host logs a skipped row, a traceback, or a warning or error from a source file that logs none in the
    reference (the loader skips a row it cannot read instead of stopping, so a source that cannot be read on the
    pods shows up only here);
  - 20 steps complete with finite losses, and the supervised weight summed over the gate moves the way the bundle's
    mean loss weight per image row predicts: up when the new sources' answers are longer than v5's average (H322,
    H323), down when they are lighter (H324, whose click answers count 0.2 per token as v5's pointing sources do).
Exit code 0 only if every check passes.
"""
import collections
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_gates as cg  # noqa: E402

WEIGHTS = re.compile(r"completed step: (\d+), .*?total_weights: ([\d.]+),")
LEVEL = re.compile(r"^([WE])\d{4} [\d:.]+\s+\d+ ([A-Za-z_0-9]+\.py):\d+\] (.*)$")
NEMOTRON = re.compile(r"\] nemotron (\S+): (\d+) rows")
OLMOCR = re.compile(r"\] olmOCR-mix (\S+): (\d+) of (\d+) pages kept")
PIXMO_COUNT = re.compile(r"\] PixMoCountV2 \((\S+)/train\): (\d+) of (\d+) images have a trainable point set")
SKIPPED = re.compile(r"total_data_errors=\d+")


def scan(dirname):
  """Per host: build lines; over all hosts: warning/error source files, skipped-row lines, tracebacks; weights."""
  built, levels, weights = {}, {}, {}
  skipped, tracebacks = [], 0
  for path in sorted(glob.glob(os.path.join(dirname, "host-*-train.log.tail"))):
    host = int(re.search(r"host-(\d+)-train", path)[1])
    with open(path, errors="replace") as fh:
      for line in fh:
        m = NEMOTRON.search(line)
        if m:
          built.setdefault(host, collections.Counter())[("jsonl", m[1], int(m[2]))] += 1
        m = OLMOCR.search(line)
        if m:
          built.setdefault(host, collections.Counter())[("olmocr", m[1], int(m[2]), int(m[3]))] += 1
        m = PIXMO_COUNT.search(line)
        if m:
          built.setdefault(host, collections.Counter())[("pixmo_count", m[1], int(m[2]), int(m[3]))] += 1
        m = LEVEL.match(line)
        if m:
          levels.setdefault((m[1], m[2]), []).append((host, m[3].strip()[:160]))
        if SKIPPED.search(line) and "Config param" not in line:
          skipped.append((host, line.strip()[:200]))
        if "Traceback (most recent call last)" in line:
          tracebacks += 1
        m = WEIGHTS.search(line)
        if m:
          weights.setdefault(host, {})[int(m[1])] = float(m[2])
  return {"built": built, "levels": levels, "weights": weights, "skipped": skipped, "tracebacks": tracebacks}


def main():
  ref_dir, gate_dir, mixture_path, spec_path = sys.argv[1:5]
  mixture = json.load(open(mixture_path))
  spec = json.load(open(spec_path))
  assert mixture["schedule"]["bundle"]["spec"] == spec["name"], "the spec is not this mixture's"
  rep = cg.Report()
  ref, gate = cg.read(ref_dir), cg.read(gate_dir)
  ref_x, gate_x = scan(ref_dir), scan(gate_dir)
  rep.check(ref["files"] == gate["files"] == 32, f"32 host logs each (reference {ref['files']}, gate {gate['files']})")
  rep.check(len(gate["loading"]) == len(ref["loading"]) > 0,
            f"the gate has as many loading hosts as the reference ({len(gate['loading'])}; reference {len(ref['loading'])})")

  steps = cg.GATE_STEPS
  ref_lines = {k: v for k, v in ref["lines"].items() if k[0] <= steps}
  gate_lines = {k: v for k, v in gate["lines"].items() if k[0] <= steps}
  rep.check(set(ref_lines) == set(gate_lines) and len(gate_lines) > 0,
            f"gate has the reference's (step, host) row lines ({len(gate_lines)}; reference {len(ref_lines)})")
  shared = [k for k in ref_lines if k in gate_lines]
  same_rows = sum(1 for k in shared if gate_lines[k][0] == ref_lines[k][0])
  rep.check(same_rows == len(ref_lines) > 0,
            f"rows of every line equal the reference's: same text rows, same image slots ({same_rows}/{len(ref_lines)})")
  text_only = [k for k in shared if ":image" not in ref_lines[k][0]]
  with_image = [k for k in shared if ":image" in ref_lines[k][0]]
  same_text = sum(1 for k in text_only if gate_lines[k][1] == ref_lines[k][1])
  rep.check(same_text == len(text_only) > 0, f"text-only host batches have the reference's hashes ({same_text}/{len(text_only)})")
  differ = sum(1 for k in with_image if gate_lines[k][1].get("all") != ref_lines[k][1].get("all"))
  rep.check(differ == len(with_image) > 0, f"host batches with an image row differ from the reference's ({differ}/{len(with_image)})")

  # Pod numbers are not host numbers, so sources are compared per loading host without pairing hosts across gates.
  empty = collections.Counter()
  ref_builds = [ref_x["built"].get(f, empty) for f in sorted(ref["loading"])]
  common = ref_builds[0] if ref_builds else empty
  rep.check(len(common) > 0 and all(b == common for b in ref_builds),
            f"every loading host of the reference builds the same sources ({sum(common.values())} build lines)")
  loading = sorted(gate["loading"])
  kept = sum(1 for f in loading if not (common - gate_x["built"].get(f, empty)))
  rep.check(kept == len(loading) > 0,
            f"every loading host builds the reference's sources with the reference's row counts ({kept}/{len(loading)} hosts)")
  expected = collections.Counter()
  for name, src in spec["new_sources"].items():
    if src["template"].startswith("olmocr"):
      expected[("olmocr", "00_documents/train", int(src["rows"]))] += 1
    elif src["template"] == "pixmo_count_v2":  # a generated set read by v5's PixMo-Count source config
      expected[("pixmo_count", src["overrides"]["dataset_path"], int(src["rows"]))] += 1
    else:
      expected[("jsonl", name, int(src["rows"]))] += 1
  added_ok, example = 0, None
  for f in loading:
    extra = gate_x["built"].get(f, empty) - common
    got = collections.Counter()
    for k, n in extra.items():
      got[(k[0], k[1], k[2])] += n
    added_ok += got == expected
    example = sorted(extra) if example is None else example
  rep.check(added_ok == len(loading) > 0,
            f"every loading host builds the {sum(expected.values())} new sources with the spec's row counts and nothing else "
            f"({added_ok}/{len(loading)} hosts); the first adds {example}")
  not_loading = [f for f in gate_x["built"] if f not in gate["loading"]]
  rep.check(not not_loading, f"no other host builds a source ({len(not_loading)})")

  rep.check(not gate_x["skipped"], f"no host logs a skipped row ({len(gate_x['skipped'])})"
            + ("" if not gate_x["skipped"] else f": host {gate_x['skipped'][0][0]}: {gate_x['skipped'][0][1]}"))
  new_files = sorted(k for k in gate_x["levels"] if k not in ref_x["levels"])
  rep.check(not new_files, "no warning or error from a source file that logs none in the reference"
            + ("" if not new_files else ": " + "; ".join(
                f"{lvl} {f} x{len(gate_x['levels'][(lvl, f)])}: {gate_x['levels'][(lvl, f)][0][1]}" for lvl, f in new_files[:6])))
  more = {f"{k[0]} {k[1]}": (len(v), len(ref_x["levels"][k])) for k, v in gate_x["levels"].items()
          if k in ref_x["levels"] and len(v) > len(ref_x["levels"][k])}
  rep.check(not more, "no source file logs more warnings or errors than in the reference"
            + ("" if not more else f": (gate, reference) {more}"))
  rep.check(gate_x["tracebacks"] == 0, f"no traceback in any host log ({gate_x['tracebacks']})")

  cg.losses(rep, ref, gate, same_data=False)
  ref_w = max(ref_x["weights"].values(), key=len, default={})
  gate_w = max(gate_x["weights"].values(), key=len, default={})
  both = sorted(set(ref_w) & set(gate_w))
  delta = sum(gate_w[s] - ref_w[s] for s in both)
  total = sum(ref_w[s] for s in both)
  n_image_rows = sum(ref_lines[k][0].count(":image") for k in ref_lines)
  base = json.load(open(spec["base"]))["schedule"]
  per_row_base = float(base["image_loss_mass"]) / float(base["OLMO_MM_IMAGE_ROWS"])
  per_row_gate = float(mixture["schedule"]["image_loss_mass"]) / float(mixture["schedule"]["OLMO_MM_IMAGE_ROWS"])
  print(f"\nsupervised weight over steps {both[0] if both else '-'}..{both[-1] if both else '-'}: reference {total:,.0f}, "
        f"gate minus reference {delta:+,.0f}; the mixtures' means are {per_row_base:,.0f} and {per_row_gate:,.0f} per image row, "
        f"so {n_image_rows} image rows are expected to add about {(per_row_gate - per_row_base) * n_image_rows:+,.0f} "
        f"(a draw of {n_image_rows} rows, so only the sign is checked)")
  expected = per_row_gate - per_row_base  # a bundle of long answers raises the supervised weight, one of click targets lowers it
  rep.check(len(both) >= steps - 1 and delta * expected > 0,
            f"supervised weight {'rises' if expected > 0 else 'falls'} over the gate, as the mixture's mean per image row "
            f"predicts ({len(both)} steps compared)")
  print("RESULT: " + ("FAIL" if rep.failed else "PASS"))
  sys.exit(1 if rep.failed else 0)


if __name__ == "__main__":
  main()
