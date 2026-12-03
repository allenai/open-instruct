import base64
import copy
import glob
import json
import sys
import urllib.request

import yaml

S = sys.argv[1]
runner = base64.b64encode(open(S + "/evaluate_remote.py", "rb").read()).decode()
SCRIPT = """set -euo pipefail
python - <<'PY'
import base64, importlib.util, json, os, pathlib, subprocess
pathlib.Path('/tmp/evaluate.py').write_bytes(base64.b64decode('%s'))
receipt = json.loads(base64.b64decode('%s'))
spec = importlib.util.spec_from_file_location('evaluate', '/tmp/evaluate.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
args = m.command(receipt, pathlib.Path('/output'))
print(json.dumps(args), flush=True)
env = dict(os.environ); env.pop('PYTHONPATH', None)
subprocess.run(args, check=True, env=env)
PY
"""
ids = []
import time

RUN = "/weka/olmo-3p5-post-checkpoints/robertb/miles/h269-c18-v12-8n-stage1-lr7e6-s420/"
rc = {}
for f in glob.glob(S + "/rc0/*.json"):
    r = json.load(open(f))
    rc[r["tasks"][0]["task"]] = r
PREFIX = sys.argv[2]
CELLS = [(int(u), a, t, int(m)) for u, a, t, m in (c.split("|") for c in sys.argv[3:] if "|" in c)]
for update, src, task, mt in CELLS:
    r = copy.deepcopy(rc[src])
    r["update"] = update
    r["checkpoint"] = RUN + ("prepared/hf" if update == 0 else "eval-snapshots/update-%08d/hf" % update)
    r["tasks"] = [dict(r["tasks"][0], task=task, shard=task)]
    r["tasks"][0]["generation"] = dict(r["tasks"][0]["generation"], max_tokens=mt)
    if task in ("omniscience:judge", "mmlu_pro:cot"):
        r["tasks"][0]["scoring"] = {"limit": 1000}
    r["evaluation"]["save_requests"] = False
    name = "%s-u%d-%s" % (PREFIX, update, task.replace(":", "-").replace("_", "-"))
    spec = {
        "version": "v2",
        "description": "Olmo 3.5 Small (h269 update %d) on %s with a %d-token output budget (test-suite read); results stay in this dataset, nothing is published to W&B"
        % (r["update"], task, mt),
        "tasks": [
            {
                "name": "evaluation",
                "image": {"beaker": r["evaluation"]["image"]},
                "command": ["bash", "-c"],
                "arguments": [SCRIPT % (runner, base64.b64encode(json.dumps(r).encode()).decode())],
                "envVars": [
                    {"name": "HF_TOKEN", "secret": "kevinfarhat_HF_TOKEN_fg"},
                    {"name": "OPENAI_API_KEY", "secret": "openai_api_key"},
                    {"name": "BEAKER_ALLOW_SUBCONTAINERS", "value": "1"},
                    {"name": "BEAKER_SKIP_DOCKER_SOCKET", "value": "1"},
                ],
                "datasets": [
                    {"mountPath": "/weka/" + b, "source": {"weka": b}}
                    for b in (
                        "oe-training-default",
                        "oe-adapt-default",
                        "olmo-3p5-post-checkpoints",
                        "olmo-3p5-checkpoints",
                    )
                ],
                "result": {"path": "/output"},
                "resources": {"gpuCount": 1 + r["tasks"][0].get("auxiliary_gpus", 0), "sharedMemory": "32 GiB"},
                "context": {"priority": "urgent", "minRuntime": "2h0m0s", "autoResume": True},
                "constraints": {"cluster": ["ai2/holmes"]},
                "timeout": "12h0m0s",
            }
        ],
    }
    if "--dry" in sys.argv:
        print(name)
        continue
    req = urllib.request.Request(
        "https://beaker.org/api/v3/workspaces/ai2%2Folmo-rl/experiments?name=" + name,
        data=yaml.safe_dump(spec).encode(),
        headers={"Content-Type": "application/x-yaml"},
        method="POST",
    )
    time.sleep(6)
    i = json.load(urllib.request.urlopen(req, timeout=120))["id"]
    ids.append(i)
    print(name, "https://beaker.org/ex/" + i)
open(S + "/grid_ids.txt", "a").write("\n".join(ids) + "\n")
