"""Build the Beaker spec for the Qwen4 smoke/parity job.

python make_job.py NAME LABEL "EXTRA SGLANG FLAGS" [PREV_LABEL=RESULT_DATASET_ID[:SUBDIR] ...] > NAME.yaml
Each PREV dataset (an earlier job's result) is mounted read-only at /prev/PREV_LABEL, and phase B also scores
the phase A output in its SUBDIR (qwen4-smoke-1 wrote to the dataset root; later jobs write to LABEL/).
"""

import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE = "lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd"


def read(name):
    with open(os.path.join(HERE, name)) as f:
        return f.read()


def main():
    name, label, extra = sys.argv[1], sys.argv[2], sys.argv[3]
    prev = []
    for a in sys.argv[4:]:
        lab, ref = a.split("=", 1)
        ds, _, sub = ref.partition(":")
        prev.append((lab, ds, f"/prev/{lab}/{sub}".rstrip("/")))
    script = read("job.sh")
    script = script.replace("__PHASE_A__", read("phase_a_sglang.py").rstrip("\n"))
    script = script.replace("__PHASE_B__", read("phase_b_hf.py").rstrip("\n"))
    spec = {
        "version": "v2",
        "description": f"{name}: Qwen4-35B-A3B SGLang smoke + HF parity, {label} {extra}",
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
                    {"name": "RUN_LABEL", "value": label},
                    {"name": "HF_DTYPES", "value": "bfloat16,float32"},
                    {"name": "SGLANG_EXTRA_FLAGS", "value": extra},
                    {"name": "PREV_RUNS", "value": " ".join(f"{lab}={d}" for lab, _, d in prev)},
                ],
                "datasets": [{"mountPath": "/weka/oe-eval-default", "source": {"weka": "oe-eval-default"}}]
                + [{"mountPath": f"/prev/{lab}", "source": {"beaker": ds}} for lab, ds, _ in prev],
                "result": {"path": "/results"},
                "resources": {"gpuCount": 1, "sharedMemory": "32 GiB"},
                "context": {"priority": "urgent", "minRuntime": "1h0m0s", "autoResume": True},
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
