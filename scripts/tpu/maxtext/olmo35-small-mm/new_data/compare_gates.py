#!/usr/bin/env python3
"""Check a 20-step gate of the data-order options (ledger H321) against the v5 control gate's host logs.

  compare_gates.py off <reference log dir> <gate log dir>
  compare_gates.py on  <reference log dir> <gate log dir> [--local <dir for text files>]

off: both options unset. Every SMALLMM-ROWS line of steps 1..20 (rows and all hashes) must equal the reference's, and
     no option line may be logged.
on:  OLMO_MM_TEXT_ROW_PERM_SEED=34522 and OLMO_MM_IMAGE_SEED=34522. Every loading host logs the same order digest and image
     seed; each text entry reads row perm[t] at the control's slot t; image slots are the control's and hold other
     rows. With --local, host batches that hold only text rows are recomputed on CPU from the text files and must
     equal the logged hashes (run with the MaxText test environment; downloads the files it needs with gsutil).
Exit code 0 only if every check passes.
"""
import glob
import hashlib
import json
import math
import os
import re
import subprocess
import sys

import numpy as np

ROW = re.compile(r"SMALLMM-ROWS step=(\d+) host=(\d+) (.*?) hash=(\{.*\})\s*$")
STEP = re.compile(r"completed step: (\d+), seconds: ([\d.]+),.*? loss: (\S+), lm_loss: (\S+),")
TEXT_OFF = re.compile(r"^text:(\d+)=step(\d+)\.npz#(\d+)$")
TEXT_ON = re.compile(r"^text:(\d+)->(\d+)=step(\d+)\.npz#(\d+)$")
SEED, TEXT_ROWS, ROWS_PER_FILE, GATE_STEPS = 34522, 129216, 16, 20
TEXT_DIR = "gs://ai2-olmo-dev/post-training/data/h269-streams/c18/steps"
DIGEST = "7afed75aec5006bb"


def read(dirname):
  hosts, lines, tags, steps = set(), {}, {"SMALLMM-TEXT-PERM": {}, "SMALLMM-IMAGE-SEED": {}}, {}
  loading = set()  # host files with row lines: only hosts that load data build a loader (the rest get a placeholder)
  paths = sorted(glob.glob(os.path.join(dirname, "host-*-train.log.tail")))
  for path in paths:
    host_file = int(re.search(r"host-(\d+)-train", path)[1])
    hosts.add(host_file)
    with open(path, errors="replace") as fh:
      for line in fh:
        m = ROW.search(line)
        if m:
          lines[(int(m[1]), int(m[2]))] = (m[3], json.loads(m[4]))
          loading.add(host_file)
          continue
        for tag, found in tags.items():
          if tag in line:
            found.setdefault(host_file, []).append(line[line.index(tag):].strip())
        m = STEP.search(line)
        if m and host_file == 0:
          steps[int(m[1])] = (float(m[2]), float(m[3]), float(m[4]))
  return {"hosts": hosts, "lines": lines, "tags": tags, "steps": steps, "files": len(paths), "loading": loading}


def entries(desc):
  out = {}
  for item in desc.split():
    row, _, what = item.partition(":")
    out[int(row)] = what
  return out


class Report:

  def __init__(self):
    self.failed = False

  def check(self, ok, text):
    self.failed |= not ok
    print(("PASS  " if ok else "FAIL  ") + text)


def losses(rep, ref, gate, same_data):
  print("\nstep   reference loss / lm_loss     gate loss / lm_loss")
  for s in sorted(set(ref["steps"]) | set(gate["steps"])):
    a, b = ref["steps"].get(s), gate["steps"].get(s)
    fmt = lambda v: "      -      " if v is None else f"{v[1]:.3f} / {v[2]:.3f}"
    print(f"{s:4d}   {fmt(a):>24}     {fmt(b):>20}")
  done = sorted(gate["steps"])
  rep.check(done == list(range(GATE_STEPS)), f"gate completed steps 0..{GATE_STEPS - 1} (saw {len(done)} step lines)")
  rep.check(all(math.isfinite(v[1]) and math.isfinite(v[2]) for v in gate["steps"].values()), "every gate loss is finite")
  if same_data and done == sorted(ref["steps"]):
    worst = max(abs(gate["steps"][s][2] - ref["steps"][s][2]) for s in done)
    rep.check(worst <= 0.02, f"same data: lm_loss within 0.02 of the reference at every step (largest gap {worst:.3f})")


def run_off(rep, ref, gate):
  ref_lines = {k: v for k, v in ref["lines"].items() if k[0] <= GATE_STEPS}
  gate_lines = {k: v for k, v in gate["lines"].items() if k[0] <= GATE_STEPS}
  rep.check(len(ref_lines) == 8 * GATE_STEPS, f"reference has {len(ref_lines)} row lines for steps 1..{GATE_STEPS} (8 hosts hold the 16 trained rows)")
  rep.check(set(ref_lines) == set(gate_lines), f"gate has the same (step, host) row lines ({len(gate_lines)})")
  same_desc = sum(1 for k in ref_lines if k in gate_lines and gate_lines[k][0] == ref_lines[k][0])
  same_hash = sum(1 for k in ref_lines if k in gate_lines and gate_lines[k] == ref_lines[k])
  rep.check(same_desc == len(ref_lines), f"rows of every line equal the reference's ({same_desc}/{len(ref_lines)})")
  rep.check(same_hash == len(ref_lines), f"all hashes of every line equal the reference's ({same_hash}/{len(ref_lines)})")
  rows = set()
  for desc, _ in gate_lines.values():
    rows |= set(entries(desc))
  rep.check(rows == set(range(16)), f"the compared lines cover the 16 trained rows ({sorted(rows)})")
  for tag, found in gate["tags"].items():
    rep.check(not found, f"no {tag} line is logged with the options unset")
  losses(rep, ref, gate, same_data=True)


def run_on(rep, ref, gate, local_dir):
  perm = np.random.RandomState(SEED).permutation(TEXT_ROWS).astype(np.int64)
  digest = hashlib.sha256(perm.tobytes()).hexdigest()[:16]
  rep.check(digest == DIGEST, f"this machine's order digest for seed {SEED} is {digest} (pinned in the unit test: {DIGEST})")
  want = f"SMALLMM-TEXT-PERM seed={SEED} rows={TEXT_ROWS} sha256={digest} first={perm[:8].tolist()} "
  found = gate["tags"]["SMALLMM-TEXT-PERM"]
  # MaxText builds a real loader only on the hosts that load data (create_process_specific_iterator); the others get a
  # placeholder and log nothing from the data pipeline. So the lines are required on the loading hosts and nowhere else.
  loading = gate["loading"]
  rep.check(len(loading) == len(ref["loading"]) and len(loading) > 0,
            f"the gate has as many loading hosts as the reference ({len(loading)} of {len(gate['hosts'])}; reference {len(ref['loading'])})")
  rep.check(set(found) == loading and all(len(v) == 1 and v[0].startswith(want) for v in found.values()),
            f"each of the {len(loading)} loading hosts logs the order line once with this digest, no other host logs it ({len(found)} hosts)")
  want = f"SMALLMM-IMAGE-SEED seed={SEED} config_seed=34521 offset=3 "
  found = gate["tags"]["SMALLMM-IMAGE-SEED"]
  rep.check(set(found) == loading and all(len(v) == 1 and v[0].startswith(want) for v in found.values()),
            f"each loading host logs the image seed line once: seed {SEED}, config seed 34521 ({len(found)} hosts)")
  ref_lines = {k: v for k, v in ref["lines"].items() if k[0] <= GATE_STEPS}
  gate_lines = {k: v for k, v in gate["lines"].items() if k[0] <= GATE_STEPS}
  rep.check(set(ref_lines) == set(gate_lines), f"gate has the reference's (step, host) row lines ({len(gate_lines)})")
  n_text = n_img = bad_text = bad_slot = moved = 0
  img_lines = img_differs = text_only_lines = empty_images_ok = 0
  text_only = []
  for key in sorted(set(ref_lines) & set(gate_lines)):
    (ref_desc, ref_hash), (desc, h) = ref_lines[key], gate_lines[key]
    a, b = entries(ref_desc), entries(desc)
    if set(a) != set(b):
      bad_slot += 1
      continue
    has_image = False
    for row in a:
      if a[row] == "image" or b[row] == "image":
        n_img += 1
        has_image = True
        bad_slot += a[row] != b[row]
        continue
      n_text += 1
      m0, m1 = TEXT_OFF.match(a[row]), TEXT_ON.match(b[row])
      if not (m0 and m1):
        bad_text += 1
        continue
      t, src, step_file, r = int(m1[1]), int(m1[2]), int(m1[3]), int(m1[4])
      ok = t == int(m0[1]) and src == int(perm[t]) and step_file == src // ROWS_PER_FILE + 1 and r == src % ROWS_PER_FILE
      bad_text += not ok
      moved += src != t
    if has_image:
      img_lines += 1
      img_differs += h["images"] != ref_hash["images"]
    else:
      text_only_lines += 1
      empty_images_ok += h["images"] == ref_hash["images"]
      text_only.append((key, desc, h))
  rep.check(bad_slot == 0, f"image slots are the control's ({n_img} image rows, {n_text} text rows in steps 1..{GATE_STEPS})")
  rep.check(bad_text == 0 and n_text > 0, f"every text entry reads row perm[t] of the right file at the control's slot t ({n_text - bad_text}/{n_text})")
  rep.check(moved >= 0.99 * n_text, f"text rows differ from the control's at their slots ({moved}/{n_text})")
  rep.check(img_lines > 0 and img_differs == img_lines, f"host batches with an image row hold other image pixels than the control ({img_differs}/{img_lines})")
  rep.check(empty_images_ok == text_only_lines, f"host batches with only text rows have no image pixels ({empty_images_ok}/{text_only_lines})")
  if local_dir:
    recompute(rep, perm, text_only, local_dir)
  losses(rep, ref, gate, same_data=False)


def recompute(rep, perm, text_only, local_dir):
  """Rebuild each text-only host batch on CPU from the text files and compare all its hashes with the log."""
  from unittest import mock  # pylint: disable=import-outside-toplevel

  from maxtext.configs import pyconfig  # pylint: disable=import-outside-toplevel
  from maxtext.input_pipeline import olmo_mm_data_processing as mm  # pylint: disable=import-outside-toplevel

  os.makedirs(local_dir, exist_ok=True)
  need = {1}
  for _, desc, _ in text_only:
    for what in entries(desc).values():
      need.add(int(TEXT_ON.match(what)[3]))
  missing = [f"{TEXT_DIR}/step{n:05d}.npz" for n in sorted(need) if not os.path.exists(f"{local_dir}/step{n:05d}.npz")]
  for i in range(0, len(missing), 64):
    subprocess.run(["gsutil", "-q", "-m", "cp", *missing[i:i + 64], local_dir + "/"], check=True)
  config = pyconfig.initialize(["", os.environ.get("GATE_CONFIG", "src/maxtext/configs/olmo/olmo35_small_v8_mm_sft_64k.yml"),
                                "run_name=local-hash", "base_output_directory=/tmp/local-hash",
                                "olmo_mm_text_replay_eos_mask=true", "skip_jax_distributed_system=true"])
  n_crops, n_pooled, n_patches, patch_dim, pool_size = mm._resolve_vision_caps(config)  # pylint: disable=protected-access
  pad = int(getattr(config, "olmo_mm_padding_input_token_id", -1))
  convert_kwargs = dict(
      max_target_length=int(config.max_target_length), max_crops_per_seq=n_crops, max_pooled_patches_per_seq=n_pooled,
      n_patches_per_crop=n_patches, patch_dim=patch_dim, pool_size=pool_size, dtype_mm=config.dtype_mm,
      reset_positions_on_segment=bool(getattr(config, "olmo_reset_positions_on_segment", True)),
      padding_input_token_id=pad if pad >= 0 else 100257,
      use_loss_weights=bool(getattr(config, "olmo_use_loss_weights", False)), include_router_token_mask=True,
      include_bidir_image_attention=bool(getattr(config, "olmo_bidirectional_image_attention", False)))
  schedule = mm.ImageSlotSchedule(16, 11088, 48192)
  text = mm.PrepackedTextRows(local_dir, cache_files=64)
  same = 0
  for (step, _), desc, logged in text_only:
    rows = [int(item.partition(":")[0]) for item in desc.split()]
    with mock.patch.object(mm.max_logging, "log") as log:
      loader = mm._PrepackedMixedHostLoader(  # pylint: disable=protected-access
          local_rows=rows, cutoff=16, text=text, schedule=schedule, image_loader_for_rank=lambda rank, consumed: iter(()),
          next_step=step, convert_kwargs=convert_kwargs, host=0, hash_steps=-1, replay_eos_mask=True, text_perm=perm)
      next(loader)
    line = [c.args[0] for c in log.call_args_list if c.args[0].startswith("SMALLMM-ROWS")][0]
    local_desc, _, local_hash = line.partition(" hash=")
    same += local_desc.split(" ", 3)[3] == desc and json.loads(local_hash) == logged
  rep.check(same == len(text_only) and same > 0,
            f"text-only host batches rebuilt on CPU from the text files equal the logged hashes ({same}/{len(text_only)})")


def main():
  mode, ref_dir, gate_dir = sys.argv[1:4]
  local_dir = sys.argv[sys.argv.index("--local") + 1] if "--local" in sys.argv else None
  ref, gate = read(ref_dir), read(gate_dir)
  rep = Report()
  rep.check(ref["files"] == 32 and gate["files"] == 32, f"32 host logs each (reference {ref['files']}, gate {gate['files']})")
  if mode == "off":
    run_off(rep, ref, gate)
  elif mode == "on":
    run_on(rep, ref, gate, local_dir)
  else:
    raise SystemExit(f"unknown mode {mode}")
  print("\nRESULT: " + ("FAIL" if rep.failed else "PASS"))
  sys.exit(1 if rep.failed else 0)


if __name__ == "__main__":
  main()
