#!/usr/bin/env python3
"""Render a bundle's production manifest from the control's rendered manifests.

  render_bundle_run.py <slice manifest> <recipe manifest> <out.yaml> <hypothesis> <arm> <mixture path>

<slice manifest>: the control arm that ran on the slice this run will use (its shard arguments, node count and
topology are kept). <recipe manifest>: the control arm whose TRAIN_ARGS this run uses (H319's winning arm). They are
the same file when the bundle runs on the winning arm's own slice. Changed against the slice manifest, and nothing
else: the run name, the object names, the image mixture, TRAIN_ARGS (if the recipe is another arm), and one more
read-only bucket mount for the new sources. The result is diffed against the slice manifest on stdout.
"""
import difflib
import re
import sys

NEW_DATA = "weka/oe-training-default/jasonr/v8-new-data"
MOUNT = f"""              - mountPath: /{NEW_DATA}
                name: weka-v8-new-data
                readOnly: true
"""
VOLUME = f"""            - csi:
                driver: gcsfuse.csi.storage.gke.io
                readOnly: true
                volumeAttributes:
                  bucketName: midtraining-data
                  hostNetworkPodKSA: "true"
                  mountOptions: only-dir={NEW_DATA},implicit-dirs,metadata-cache:ttl-secs:-1,metadata-cache:stat-cache-max-size-mb:-1,metadata-cache:type-cache-max-size-mb:-1,file-system:kernel-list-cache-ttl-secs:-1
              name: weka-v8-new-data
"""
TRAIN_ARGS = re.compile(r"^  TRAIN_ARGS:.*?(?=^  [A-Z_]+:)", re.S | re.M)


def one(pattern, text, flags=0):
  found = re.findall(pattern, text, flags)
  assert len(found) == 1, (pattern, len(found))
  return found[0]


def main():
  slice_path, recipe_path, out_path, hyp, arm, mixture = sys.argv[1:7]
  base, recipe = open(slice_path).read(), open(recipe_path).read()
  slice_arm = one(r"^  RUN_NAME: h319-v5-(\w+)-\dx\dx\d-s0$", base, re.M)
  recipe_arm = one(r"^  RUN_NAME: h319-v5-(\w+)-\dx\dx\d-s0$", recipe, re.M)
  topology = one(r"^  RUN_NAME: h319-v5-\w+-(\dx\dx\d)-s0$", base, re.M)
  assert one(r"gke-tpu-topology: (\dx\dx\d)", base) == topology
  out = base
  # 1. recipe
  out = TRAIN_ARGS.sub(lambda m: one(TRAIN_ARGS.pattern, recipe, re.S | re.M), out, count=1)
  # 2. names
  run = f"{hyp}-{arm}-{recipe_arm}-{topology}-s0"
  old_run = f"h319-v5-{slice_arm}-{topology}-s0"
  assert out.count(old_run) == 1
  out = out.replace(old_run, run)
  old_tag, tag = f"h319-v5-{slice_arm}", f"{hyp}-{arm}"
  assert out.count(old_tag) == 5, out.count(old_tag)   # env, launcher and JobSet names, and the two references
  out = out.replace(old_tag, tag)
  # 3. mixture
  old_mix = one(r"^  OLMO_MM_CONFIG: (\S+)$", out, re.M)
  out = out.replace(f"  OLMO_MM_CONFIG: {old_mix}\n", f"  OLMO_MM_CONFIG: {mixture}\n")
  # 4. the new-data mount, after the last existing weka mount and volume
  last_mount = """              - mountPath: /weka/oe-training-default/rustin/mmsft/v5_data
                name: weka-v5-data
                readOnly: true
"""
  assert out.count(last_mount) == 1
  out = out.replace(last_mount, last_mount + MOUNT)
  last_volume = "\n              name: weka-v5-data\n"   # the newline keeps the deeper-indented mount line from matching
  assert out.count(last_volume) == 1 and "weka-v8-new-data" not in base
  out = out.replace(last_volume, last_volume + VOLUME)
  open(out_path, "w").write(out)
  sys.stdout.writelines(difflib.unified_diff(base.splitlines(True), out.splitlines(True), "slice manifest", out_path, n=0))
  print(f"\nrun {run}; recipe {recipe_arm}; slice {topology} (from the {slice_arm} manifest)")


if __name__ == "__main__":
  main()
