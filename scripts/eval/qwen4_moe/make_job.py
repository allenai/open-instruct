"""Build the Beaker spec for the Qwen4 smoke/parity job: python make_job.py NAME > NAME.yaml"""

import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE = "lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd"


def main():
    name = sys.argv[1]
    script = open(os.path.join(HERE, "job.sh")).read()
    script = script.replace("__PHASE_A__", open(os.path.join(HERE, "phase_a_sglang.py")).read().rstrip("\n"))
    script = script.replace("__PHASE_B__", open(os.path.join(HERE, "phase_b_hf.py")).read().rstrip("\n"))
    spec = {
        "version": "v2",
        "description": f"{name}: Qwen4-35B-A3B SGLang smoke + HF parity (lmsysorg/sglang:qwen4 by digest)",
        "tasks": [{
            "name": "main",
            "image": {"docker": IMAGE},
            "command": ["bash", "-c", script],
            "envVars": [
                {"name": "HF_HUB_CACHE", "value": "/weka/oe-eval-default/oyvindt/hf-cache"},
                {"name": "HF_TOKEN", "secret": "kevinfarhat_HF_TOKEN"},
                {"name": "QWEN4_REV", "value": "849378c8db0d4537b7c6731738147378729d8920"},
                {"name": "PYTHONUNBUFFERED", "value": "1"},
            ],
            "datasets": [{"mountPath": "/weka/oe-eval-default", "source": {"weka": "oe-eval-default"}}],
            "result": {"path": "/results"},
            "resources": {"gpuCount": 1, "sharedMemory": "32 GiB"},
            "context": {"priority": "urgent", "minRuntime": "1h0m0s", "autoResume": True},
            "constraints": {"cluster": ["ai2/holmes"]},
            "hostNetworking": False,
            "propagateFailure": False,
            "propagatePreemption": False,
            "timeout": "72h0m0s",
        }],
    }
    yaml.safe_dump(spec, sys.stdout, sort_keys=False, width=1000, allow_unicode=True)


if __name__ == "__main__":
    main()
