"""Build the Beaker spec for the Qwen4 HTTP eval job (image SGLang server, olmo-eval as client).

python make_eval_job.py NAME "OLMO-EVAL TASK ARGS" ["EXTRA SGLANG FLAGS"] > NAME.yaml

The task args follow --harness/provider overrides on the olmo-eval command line, e.g.
"-t aime_2025:pass_at_32_v2_t10_32k -o thinking_prefilled=false".
"""

import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE = "lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd"
OE_REF = "42ec92aace54cc988145fcc2b68fda742f7e5421"


def read(name):
    with open(os.path.join(HERE, name)) as f:
        return f.read()


def main():
    name, task_args = sys.argv[1], sys.argv[2]
    extra = sys.argv[3] if len(sys.argv) > 3 else "--sampling-defaults openai"
    script = read("eval_job.sh")
    script = script.replace("__PROBE__", read("probe_http.py").rstrip("\n"))
    script = script.replace("__SUMMARIZE__", read("summarize_eval.py").rstrip("\n"))
    spec = {
        "version": "v2",
        "description": f"{name}: Qwen4-35B-A3B on the image's sglang.launch_server, olmo-eval@{OE_REF[:8]} over HTTP: {task_args}",
        "tasks": [
            {
                "name": "main",
                "image": {"docker": IMAGE},
                "command": ["bash", "-c", script],
                "envVars": [
                    {"name": "HF_HUB_CACHE", "value": "/weka/oe-eval-default/oyvindt/hf-cache"},
                    {"name": "HF_TOKEN", "secret": "kevinfarhat_HF_TOKEN"},
                    {"name": "QWEN4_REV", "value": "849378c8db0d4537b7c6731738147378729d8920"},
                    {"name": "PYTHONUNBUFFERED", "value": "1"},
                    {"name": "OE_REF", "value": OE_REF},
                    {"name": "OE_TASK_ARGS", "value": task_args},
                    {"name": "SGLANG_EXTRA_FLAGS", "value": extra},
                ],
                "datasets": [{"mountPath": "/weka/oe-eval-default", "source": {"weka": "oe-eval-default"}}],
                "result": {"path": "/results"},
                "resources": {"gpuCount": 1, "sharedMemory": "32 GiB"},
                "context": {"priority": "urgent", "minRuntime": "2h0m0s", "autoResume": True},
                "constraints": {"cluster": ["ai2/holmes"]},
                "hostNetworking": False,
                "propagateFailure": False,
                "propagatePreemption": False,
                "timeout": "72h0m0s",
            }
        ],
    }
    yaml.safe_dump(spec, sys.stdout, sort_keys=False, width=1000, allow_unicode=True)


if __name__ == "__main__":
    main()
