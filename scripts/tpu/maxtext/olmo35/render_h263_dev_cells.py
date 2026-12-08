"""Render H263's Small dev cells (BFCL, IFEval, pooled HMMT, RULER+ 64K) for another export, as H273 registers them.

  python render_h263_dev_cells.py SPEC_DIR MODEL NAME_PREFIX OUT_DIR [--workspace W] [--user U] [--priority P]

SPEC_DIR holds the recorded H263 c16-agent5 cell specs (`beaker experiment spec <id>`), named by cell:
  bfcl.yaml            01M85PWY79GA9JHJ9JYSKXYENX  h263-c16a5-dev-bfcl
  pe-ifeval.yaml       01M85Q114PVM3HZHPWVM3S1MFK  h263-c16a5-dev-pe-ifeval
  pe-hmmt-feb-2025.yaml 01M85PZF97PJHART4EA1NJ3FDQ h263-c16a5-dev-pe-hmmt-feb-2025
  hmmt-nov-2025.yaml   01M85PY9APXBM50WC43P3T91S7  h263-c16a5-dev-hmmt-nov-2025
  hmmt-feb-2026.yaml   01M85PXH7H9T2BSM2JCX5EH4KY  h263-c16a5-dev-hmmt-feb-2026
  pe-rp64k.yaml        01M85Q5J50WPRG351H8W66ZH49  h263-c16a5-dev-pe-rp64k
MODEL is the served export (H263 served `hf_step16152-producer-assistant-history`; serve the same variant of the new
export). Only these change: the model / tokenizer path, the experiment name (NAME_PREFIX + cell), the experiment group
(the prefix's first token), a fresh olmo-eval run uuid and launch id (the resume cache is keyed by them), the result
description, the Beaker author / workspace env, the secrets' owner prefix, and the priority. Task, harness, image,
olmo-eval commit, serving flags, dependencies, hardware constraints and timeouts are the recorded ones.
"""

import argparse
import os
import re
import secrets
import uuid

CELLS = ["bfcl", "pe-ifeval", "pe-hmmt-feb-2025", "hmmt-nov-2025", "hmmt-feb-2026", "pe-rp64k"]
OLD_MODEL = "/weka/olmo-3p5-post-checkpoints/abhishekr/h263/c16-agent5/hf_step16152-producer-assistant-history"

ap = argparse.ArgumentParser()
ap.add_argument("spec_dir")
ap.add_argument("model")
ap.add_argument("prefix")
ap.add_argument("out_dir")
ap.add_argument("--workspace", default="ai2/olmo-instruct")  # H263's; it holds the holmes allocation
ap.add_argument(
    "--no-beaker-token",
    action="store_true",
    help="drop the BEAKER_TOKEN secret (olmo-eval uses it only for status reporting) when <user>_BEAKER_TOKEN "
    "is not in the workspace",
)
ap.add_argument("--user", default="jasonr")
ap.add_argument("--priority", default="urgent")
ap.add_argument("--cells", default=",".join(CELLS))
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)
group = a.prefix.split("-")[0]
for cell in a.cells.split(","):
    with open(os.path.join(a.spec_dir, f"{cell}.yaml")) as f:
        s = f.read()
    old_name = re.search(r"--experiment-name, ([^,\]]+),", s).group(1)
    name = f"{a.prefix}{cell}"
    assert s.count(OLD_MODEL) == 2, (cell, s.count(OLD_MODEL))
    s = s.replace(OLD_MODEL, a.model)
    s = s.replace(f"--experiment-name, {old_name},", f"--experiment-name, {name},")
    s = s.replace("--experiment-group, h263,", f"--experiment-group, {group},")
    s = re.sub(r"--run-uuid, [0-9a-f-]{36},", f"--run-uuid, {uuid.uuid4()},", s)
    s = re.sub(r"(name: OLMO_EVAL_LAUNCH_ID\n\s+value: )\S+", lambda m: m.group(1) + secrets.token_hex(6), s)
    s = re.sub(r"(name: BEAKER_AUTHOR\n\s+value: )\S+", lambda m: m.group(1) + a.user, s)
    s = re.sub(r"(name: BEAKER_WORKSPACE\n\s+value: )\S+", lambda m: m.group(1) + a.workspace, s)
    s = re.sub(r"(name: OLMO_EVAL_BEAKER_PRIORITY\n\s+value: )\S+", lambda m: m.group(1) + a.priority, s)
    s = re.sub(r"secret: abhishekr_", f"secret: {a.user}_", s)
    if a.no_beaker_token:
        s, n = re.subn(r"\n\s+- name: BEAKER_TOKEN\n\s+secret: \S+", "", s)
        assert n == 1, (cell, n)
    s = re.sub(r"(context:\n\s+priority: )\S+", lambda m: m.group(1) + a.priority, s)
    s = re.sub(
        r"^description: .*$", f"description: '{name}: H263 cell {old_name} on {a.model}'", s, count=1, flags=re.M
    )
    assert "abhishekr_" not in s and old_name not in s.split("description:", 1)[1].split("\n", 1)[1]
    with open(os.path.join(a.out_dir, f"{name}.yaml"), "w") as f:
        f.write(s)
    print(name)
