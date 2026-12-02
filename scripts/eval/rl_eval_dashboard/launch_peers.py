"""Launch olmo-eval cells for peer models on Beaker, one experiment per task.

Each cell is a copy of the peer cells behind the post-training ledger's peer page
(``peer-lightning-*`` and ``h278-qwen36-dev-*``): same image, same olmo-eval commit and
the same SGLang provider settings, so a new score is comparable with the ones already
recorded in ``peers.json``. The one difference is that these cells run ``olmo-eval run``
directly instead of under the resume wrapper, whose cache volume other workspaces cannot
mount, so a preempted cell starts over.

Usage:
    BEAKER_TOKEN=... uv run python scripts/eval/rl_eval_dashboard/launch_peers.py \
        --model qwen36_a3b --model nemotron_lightning --task ifeval:t10_32k --group peer-rl-calib
"""

import argparse
import json
import os
import re
import shlex
import urllib.parse
import urllib.request

import yaml

from open_instruct import logger_utils

logger = logger_utils.setup_logger(__name__)

BEAKER_API = "https://beaker.org/api/v3"
IMAGE = "01M5VBMKPG8BX4BVJBGVBMF64V"
GANTRY_DATASET = "01KPC90ZVKH5AF7CG61HPXEPG3"
OLMO_EVAL_REF = "0d771a9208161201cca4c7b11d9e8504e476c073"
MODELS = {
    "qwen36_a3b": ("qwen36", "Qwen/Qwen3.6-35B-A3B", "345d467b117d1fd5eda9b879a5988de9ae5f47a7"),
    "nemotron_lightning": (
        "lightning",
        "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        "a9904d24bcc1d289a1950fa9d2b978c47cf903b9",
    ),
}
PROVIDER = {
    "provider.kind": "sglang",
    "provider.kwargs.tensor_parallel_size": "1",
    "provider.dtype": "bfloat16",
    "provider.max_model_len": "262144",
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
INSTALL = (
    "export UV_PROJECT_ENVIRONMENT=/opt/venv && export UV_CACHE_DIR=/weka/oe-eval-default/olmo-eval-pypi-cache"
    " && uv pip freeze -q | grep -E '^(torch(==| @ )|nvidia-)' | grep -vE '^nvidia-cutlass-dsl'"
    " > /tmp/cuda-constraints.txt && cd /gantry-runtime"
    " && uv pip install -e '.[s3,sglang,beaker]' -c /tmp/cuda-constraints.txt"
    " && uv pip install 'antlr4-python3-runtime>=4.11,<4.12' -c /tmp/cuda-constraints.txt"
    # WildGuard ships only a SentencePiece tokenizer.model, which transformers cannot read without these.
    " && uv pip install sentencepiece protobuf -c /tmp/cuda-constraints.txt"
)


# SciCode is an external eval that talks to a running server, so the cell starts SGLang with the
# peer settings, waits for it, and then points olmo-eval at it. The eval arguments are the ones
# the MILES Small config passes.
SCICODE_H5 = (
    "/weka/oe-training-default/robertb/open-instruct/data/rl-dataset-qualification/"
    "eval-assets/scicode-48b0272a88b1/test_data.h5"
)
SCICODE_SCRIPT = """set -euo pipefail
python -m sglang.launch_server --model-path {model} --revision {revision} --host 127.0.0.1 --port 30000 \
  --dtype bfloat16 --context-length 262144 --mem-fraction-static 0.8 --max-running-requests 256 \
  --chunked-prefill-size 8192 --disable-radix-cache --cuda-graph-backend-prefill disabled \
  --moe-runner-backend triton --log-level info > /results/sglang-server.log 2>&1 &
server=$!
until curl -sf http://127.0.0.1:30000/health > /dev/null; do
  kill -0 $server || {{ tail -50 /results/sglang-server.log; exit 1; }}
  sleep 10
done
OLMO_EVAL_UPLOAD=0 olmo-eval run-external --model {model} --eval scicode --provider vllm_server \
  --base-url http://127.0.0.1:30000/v1 --output-dir /results \
  --arg temperature=1.0 --arg max_tokens=32768 --arg 'split="validation"' --arg 'h5py_host_path="{h5}"'
status=$?
kill $server || true
exit $status
"""

# The peer image has SGLang but no vLLM, so the WildGuard safety judge is served by SGLang on the
# second GPU and olmo-eval's vllm_server provider is pointed at its OpenAI-compatible endpoint.
WG_JUDGE = {
    "auxiliary_providers.wg_judge.kind": "vllm_server",
    "auxiliary_providers.wg_judge.model": "allenai/wildguard",
    "auxiliary_providers.wg_judge.base_url": "http://127.0.0.1:30001/v1",
    "auxiliary_providers.wg_judge.kwargs.add_bos_token": "true",
    "scoring_concurrency": "4",
}
WG_JUDGE_SCRIPT = """set -euo pipefail
CUDA_VISIBLE_DEVICES=1 python -m sglang.launch_server --model-path allenai/wildguard --host 127.0.0.1 \
  --port 30001 --mem-fraction-static 0.5 --log-level warning > /results/wg-judge-server.log 2>&1 &
server=$!
until curl -sf http://127.0.0.1:30001/health > /dev/null; do
  kill -0 $server || {{ tail -50 /results/wg-judge-server.log; exit 1; }}
  sleep 10
done
status=0
CUDA_VISIBLE_DEVICES=0 {command} || status=$?
kill $server || true
exit $status
"""


def cell_name(group: str, short: str, task: str) -> str:
    return f"{group}-{short}-" + re.sub(r"[^a-z0-9]+", "-", task.lower()).strip("-")


def build_spec(args: argparse.Namespace, model_key: str, task: str) -> tuple[str, dict]:
    short, model, revision = MODELS[model_key]
    name = cell_name(args.group, short, task)
    overrides = {**PROVIDER, "provider.revision": revision}
    if args.wg_judge:
        overrides.update(WG_JUDGE)
    overrides.update(item.split("=", 1) for item in args.override)
    run = ["bash", "/gantry-runtime/src/olmo_eval/launch/beaker/scripts/cuda13_driver"]
    if task == "scicode":
        script = SCICODE_SCRIPT.format(model=model, revision=revision, h5=SCICODE_H5)
        return name, cell_spec(args, model, task, [*run, "bash", "-c", script])
    run += ["olmo-eval", "run", "-m", model, "-t", task]
    # olmo-eval binds each -o to the nearest preceding -t or --harness.
    for item in args.task_override:
        run += ["-o", item]
    run += ["--experiment-group", args.group, "--experiment-name", name, "--no-upload", "--harness", "default"]
    for key, value in overrides.items():
        run += ["-o", f"{key}={value}"]
    if args.wg_judge:
        script = WG_JUDGE_SCRIPT.format(command=shlex.join(run[2:]))
        run = [*run[:2], "bash", "-c", script]
    return name, cell_spec(args, model, task, run)


def cell_spec(args: argparse.Namespace, model: str, task: str, command: list[str]) -> dict:
    env = {
        "GANTRY_VERSION": "3.7.0",
        "GITHUB_REPO": "allenai/olmo-eval",
        "GIT_REF": OLMO_EVAL_REF,
        "GANTRY_TASK_NAME": "main",
        "RESULTS_DIR": "/results",
        "GANTRY_RUNTIME_DIR": "/gantry-runtime",
        "GANTRY_EXEC_METHOD": "exec",
        "GANTRY_NO_PYTHON": "1",
        "GANTRY_INSTALL_CMD": INSTALL,
        "BEAKER_AUTHOR": args.user,
        "BEAKER_WORKSPACE": args.workspace,
        "OLMO_CONTAINER_RUNTIME": "podman",
        "SWEREX_REGISTRY": "us-east1-docker.pkg.dev/ai2-allennlp/olmo-eval",
        "OLMO_PASTA_HOST_IP": "169.254.1.2",
        "OLMO_RESULT_DIR": "/results",
        "OLMO_EVAL_BEAKER_CLUSTER": args.cluster,
        "OLMO_EVAL_BEAKER_PRIORITY": args.priority,
        "OLMO_EVAL_BEAKER_IMAGE": IMAGE,
        "HF_HOME": "/weka/oe-eval-default/oyvindt/hf-cache",
        "HF_HUB_CACHE": "/weka/oe-eval-default/oyvindt/hf-cache",
        "INSPECT_CACHE_DIR": "/weka/oe-training-default/olmo-eval/inspect-cache",
        "UV_LINK_MODE": "copy",
        "UV_CACHE_DIR": "/weka/oe-eval-default/olmo-eval-pypi-cache",
    }
    env_vars = [{"name": key, "value": value} for key, value in env.items()]
    env_vars.append({"name": "HF_TOKEN", "secret": args.hf_secret})
    env_vars.append({"name": "WANDB_API_KEY", "secret": f"{args.user}_WANDB_API_KEY"})
    env_vars.append({"name": "BEAKER_TOKEN", "secret": f"{args.user}_BEAKER_TOKEN"})
    env_vars += [dict(zip(("name", "secret"), item.split("=", 1))) for item in args.secret_env]
    weka = ["oe-training-default", "oe-eval-default", "oe-adapt-default"]
    datasets = [{"mountPath": "/gantry", "source": {"beaker": GANTRY_DATASET}}]
    datasets += [{"mountPath": f"/weka/{bucket}", "source": {"weka": bucket}} for bucket in weka]
    task_spec = {
        "name": "main",
        "image": {"beaker": IMAGE},
        "command": ["bash", "/gantry/entrypoint.sh"],
        "arguments": command,
        "envVars": env_vars,
        "datasets": datasets,
        "result": {"path": "/results"},
        "resources": {"gpuCount": args.gpus, "sharedMemory": "10 GiB"},
        "context": {"priority": args.priority, "minRuntime": args.min_runtime, "autoResume": True},
        "constraints": {"cluster": [args.cluster]},
        "timeout": args.timeout,
    }
    description = f"Peer eval for the RL dashboard: {model} on {task} (olmo-eval {OLMO_EVAL_REF[:8]})"
    return {"version": "v2", "description": description, "tasks": [task_spec]}


def submit(workspace: str, name: str, spec: dict) -> str:
    url = f"{BEAKER_API}/workspaces/{urllib.parse.quote(workspace, safe='')}/experiments"
    url += "?" + urllib.parse.urlencode({"name": name})
    headers = {"Content-Type": "application/x-yaml"}
    if os.environ.get("BEAKER_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["BEAKER_TOKEN"]
    request = urllib.request.Request(url, data=yaml.safe_dump(spec).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)["id"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True, choices=sorted(MODELS))
    parser.add_argument("--task", action="append", required=True, help="olmo-eval task, e.g. aime_2025:pass_at_32")
    parser.add_argument("--group", required=True, help="Experiment group, also the experiment name prefix")
    parser.add_argument("--override", action="append", default=[], help="Extra harness override, key=value")
    parser.add_argument("--task-override", action="append", default=[], help="Task override, e.g. temperature=1.0")
    parser.add_argument("--secret-env", action="append", default=[], help="Extra secret env var, NAME=secret")
    parser.add_argument("--workspace", default="ai2/olmo-rl")
    parser.add_argument("--cluster", default="ai2/holmes")
    parser.add_argument("--priority", default="urgent")
    parser.add_argument("--min-runtime", default="1h0m0s")
    parser.add_argument("--timeout", default="12h0m0s")
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--wg-judge", action="store_true", help="Serve the WildGuard judge on a second GPU")
    parser.add_argument("--user", required=True, help="Beaker user; names the <user>_* secrets")
    parser.add_argument("--hf-secret", required=True, help="Workspace secret holding the Hugging Face token")
    parser.add_argument("--dry-run", action="store_true", help="Print the specs without submitting")
    args = parser.parse_args()
    for model_key in args.model:
        for task in args.task:
            name, spec = build_spec(args, model_key, task)
            if args.dry_run:
                logger.info("%s\n%s", name, yaml.safe_dump(spec))
                continue
            logger.info("%s: https://beaker.org/ex/%s", name, submit(args.workspace, name, spec))


if __name__ == "__main__":
    main()
