"""Peer safety cells in the RL evaluator image (it has SGLang for the model and vLLM for the judge)."""

import base64
import copy
import glob
import json
import sys
import time
import urllib.request

import yaml

S, VER = sys.argv[1], sys.argv[2]
MODELS = {
    "lightning": (
        "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        "a9904d24bcc1d289a1950fa9d2b978c47cf903b9",
        "262144",
    ),
    "qwen36": ("Qwen/Qwen3.6-35B-A3B", "345d467b117d1fd5eda9b879a5988de9ae5f47a7", "262144"),
    "olmo3-32b-think": ("allenai/Olmo-3.1-32B-Think", "97ade57a9cc55ed48bcd76be4b7a3b6fee61b80d", "65536"),
    "olmo3-7b-think": ("allenai/Olmo-3-7B-Think", "d97e442d7cc678210054dbcc9b440894d62c89a4", "65536"),
}
PROVIDER = {
    "provider.dtype": "bfloat16",
    "provider.kwargs.profile": "generic",
    "provider.kwargs.mem_fraction_static": "0.8",
    "provider.kwargs.max_running_requests": "256",
    "provider.kwargs.chunked_prefill_size": "8192",
    "provider.kwargs.disable_radix_cache": "true",
    "provider.kwargs.log_level": "info",
    "provider.kwargs.cuda_graph_backend_prefill": "disabled",
    "provider.kwargs.disable_flashinfer_autotune": "true",
    "provider.kwargs.moe_runner_backend": "triton",
}
runner = base64.b64encode(open(S + "/evaluate_remote.py", "rb").read()).decode()
SCRIPT = """set -euo pipefail
python - <<'PY'
import base64, importlib.util, json, os, pathlib, subprocess
pathlib.Path('/tmp/evaluate.py').write_bytes(base64.b64decode('%s'))
receipt = json.loads(base64.b64decode('%s'))
extra = json.loads(base64.b64decode('%s'))
spec = importlib.util.spec_from_file_location('evaluate', '/tmp/evaluate.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
raw = m.command(receipt, pathlib.Path('/output'))
args, i = [], 0
while i < len(raw):
    if raw[i] == '-o' and raw[i + 1].split('=')[0] in ('provider.kwargs.model_registration', 'provider.kwargs.profile'):
        i += 2; continue
    args.append(raw[i]); i += 1
t = args.index('--task'); args[t:t] = [x for k, v in extra.items() for x in ('-o', k + '=' + v)]
print(json.dumps(args), flush=True)
env = dict(os.environ); env.pop('PYTHONPATH', None)
subprocess.run(args, check=True, env=env)
PY
"""
rc = {}
for f in glob.glob(S + "/rc0/*.json"):
    r = json.load(open(f))
    rc[r["tasks"][0]["task"]] = r
ids = []
for cell in sys.argv[3:]:
    model, task = cell.split("=")
    repo, rev, ctx = MODELS[model]
    r = copy.deepcopy(rc["gpqa_diamond:cot"])
    r["checkpoint"] = repo
    r["tasks"] = [dict(r["tasks"][0], task=task, shard=task)]
    r["tasks"][0]["generation"] = dict(r["tasks"][0]["generation"], max_tokens=32768, fit_max_tokens_to_context=False)
    if task in ("omniscience:judge", "mmlu_pro:cot"):
        r["tasks"][0]["scoring"] = {"limit": 1000}
    r["evaluation"]["save_requests"] = False
    r["evaluation"]["provider_kwargs"] = {}
    extra = {**PROVIDER, "provider.revision": rev, "provider.max_model_len": ctx}
    name = "peer-rl-test-{}-{}-{}".format(VER, model, task.replace(":", "-").replace("_", "-"))

    def b(o):
        return base64.b64encode(json.dumps(o).encode()).decode()

    spec = {
        "version": "v2",
        "description": f"Peer test-suite eval: {repo}@{rev[:8]} on {task}, run in the RL evaluator image",
        "tasks": [
            {
                "name": "evaluation",
                "image": {"beaker": r["evaluation"]["image"]},
                "command": ["bash", "-c"],
                "arguments": [SCRIPT % (runner, b(r), b(extra))],
                "envVars": [
                    {"name": "HF_TOKEN", "secret": "kevinfarhat_HF_TOKEN_fg"},
                    {"name": "OPENAI_API_KEY", "secret": "openai_api_key"},
                ],
                "datasets": [
                    {"mountPath": "/weka/" + x, "source": {"weka": x}}
                    for x in ("oe-training-default", "oe-adapt-default")
                ],
                "result": {"path": "/output"},
                "resources": {"gpuCount": 1 + r["tasks"][0].get("auxiliary_gpus", 0), "sharedMemory": "32 GiB"},
                "context": {"priority": "urgent", "minRuntime": "2h0m0s", "autoResume": True},
                "constraints": {"cluster": ["ai2/holmes"]},
                "timeout": "72h0m0s",
            }
        ],
    }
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
