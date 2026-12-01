"""Plan evaluation milestones and submit ready policy snapshots to Beaker in the
background. A single coordinator claims milestone receipts and gives submission a
bounded window, allowing the training driver to continue while separate evaluator
jobs run. Busy submissions are recorded as skipped under the best-effort policy;
snapshot creation belongs to the trainer and evaluator execution to the worker.
"""

import argparse
import base64
import hashlib
import json
import re
import shlex
import subprocess
import sys
import threading
import uuid
from pathlib import Path

from open_instruct import logger_utils
from open_instruct.miles.errors import InputError
from open_instruct.miles.evaluation import evaluation_runner
from open_instruct.miles.infrastructure import artifacts as state
from open_instruct.miles.infrastructure import infra_timeouts

logger = logger_utils.setup_logger(__name__)

# Gated downloads used by the maintained safety panel. Keep planning offline;
# this is a narrow guard for known models, not a claim about arbitrary HF repos.
GATED_JUDGE_MODELS = {"allenai/wildguard", "google/gemma-2b"}
# olmo-eval task families whose datasets are gated, keyed by the task name before "_" or ":".
GATED_TASK_DATASETS = {"gpqa": "Idavidrein/gpqa"}
# olmo-eval task families that require an OpenAI judge secret in evaluation.secrets.
OPENAI_JUDGED_TASK_FAMILIES = {"multichallenge"}


def _merge_provider_kwargs(base_kwargs, task_kwargs):
    """Merge task provider_kwargs, replacing base options when switching serving profiles."""
    if not task_kwargs:
        return dict(base_kwargs)
    if "profile" in task_kwargs and task_kwargs["profile"] != base_kwargs.get("profile"):
        return dict(task_kwargs)
    return base_kwargs | task_kwargs


SCICODE_REFERENCE_SECRET = "SCICODE_H5PY_HOST_PATH"
SCICODE_REFERENCE_HELP = (
    "SciCode arguments.h5py_host_path must be an explicit absolute reference-data file path when set. "
    "Remove arguments.h5py_host_path to use the default SCICODE_H5PY_HOST_PATH Beaker secret, "
    "or replace the placeholder with your actual test_data.h5 path on an evaluator-mounted filesystem. "
    "Override evaluation.secrets.SCICODE_H5PY_HOST_PATH to select a different Beaker secret. "
    "If you do not want SciCode, remove its [[evaluation.tasks]] entry. "
    "Then rerun python -m open_instruct.miles plan <your-run-config> before launching."
)


def parse(value, launch):
    value = dict(value)
    allowed = {
        "mode",
        "interval",
        "initial",
        "final",
        "tasks",
        "image",
        "revision",
        "gpus",
        "cluster",
        "workspace",
        "budget",
        "secrets",
        "submit_timeout",
        "timeout",
        "provider_kwargs",
        "external_server_args",
    }
    if "server_args" in value:
        raise InputError("evaluation.server_args was replaced by provider_kwargs; use SGLang Python option names")
    if set(value) - allowed:
        raise InputError(f"Unknown evaluation fields: {sorted(set(value) - allowed)}")
    mode = value.setdefault("mode", "shared")
    if mode not in ("shared", "background"):
        raise InputError("evaluation.mode must be shared or background")
    if mode == "shared":
        if set(value) != {"mode"}:
            raise InputError(
                "evaluation settings require mode=background; shared evaluation uses existing data/miles fields"
            )
        return value
    defaults = dict(
        interval=20, initial=True, final=True, gpus=1, submit_timeout=30, timeout="3h", secrets={}, provider_kwargs={}
    )
    for key, default in defaults.items():
        value.setdefault(key, default)
    value.setdefault("external_server_args", [])
    for key in ("cluster", "workspace", "budget"):
        value.setdefault(key, launch[key])
    if type(value["interval"]) is not int or value["interval"] < 0:
        raise InputError("evaluation.interval must be a nonnegative integer (0 disables periodic evaluation)")
    for key in ("gpus", "submit_timeout"):
        if type(value[key]) is not int or value[key] < 1:
            raise InputError(f"evaluation.{key} must be a positive integer")
    for key in ("initial", "final"):
        if type(value[key]) is not bool:
            raise InputError(f"evaluation.{key} must be boolean")
    if not isinstance(value.get("image"), str) or not re.fullmatch(r"[0-9A-HJKMNP-TV-Z]{26}", value["image"]):
        raise InputError("evaluation.image must be an immutable Beaker image ID")
    if not isinstance(value.get("revision"), str) or not re.fullmatch(r"[0-9a-f]{40}", value["revision"]):
        raise InputError("evaluation.revision must pin the full olmo-eval Git commit")
    for key in ("cluster", "workspace", "budget", "timeout"):
        if not isinstance(value[key], str) or not value[key].strip():
            raise InputError(f"evaluation.{key} must be a nonempty string")
    secrets = value["secrets"]
    if not isinstance(secrets, dict) or any(
        not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) or not isinstance(secret, str) or not secret
        for key, secret in secrets.items()
    ):
        raise InputError("evaluation.secrets must map environment names to Beaker secret references")
    value["secrets"] = {
        key: secret for key, secret in launch["secrets"].items() if key in {"WANDB_API_KEY", "HF_TOKEN"}
    } | secrets
    kwargs = value["provider_kwargs"]
    if not isinstance(kwargs, dict) or any(
        not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", key) for key in kwargs
    ):
        raise InputError("evaluation.provider_kwargs must be a table of SGLang Python options")
    reserved = {
        "model",
        "model_name",
        "model_path",
        "tokenizer",
        "tokenizer_path",
        "revision",
        "host",
        "port",
        "tp_size",
        "tensor_parallel_size",
        "dp_size",
        "nnodes",
        "node_rank",
        "base_gpu_id",
        "gpu_id_step",
        "model_registration",
    }
    if reserved.intersection(kwargs):
        raise InputError(
            "evaluation.provider_kwargs cannot override snapshot, tokenizer, model registration or GPU allocation"
        )
    # Resolve against the checkpoint and assigned GPU inside the evaluator, not
    # the training cluster. Explicit generic remains available for unqualified models.
    value["provider_kwargs"] = kwargs = {"profile": "auto", **kwargs}
    server_args = value["external_server_args"]
    if not isinstance(server_args, list) or any(not isinstance(arg, str) for arg in server_args):
        raise InputError("evaluation.external_server_args must be a list of SGLang arguments for SciCode")
    server_reserved = {
        "--model",
        "--model-path",
        "--tokenizer-path",
        "--port",
        "--host",
        "--tp",
        "--tp-size",
        "--served-model-name",
    }
    if any(arg.split("=")[0] in server_reserved for arg in server_args):
        raise InputError(
            "evaluation.external_server_args cannot override snapshot, served model name, tokenizer, port or GPU allocation"
        )
    tasks = value.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise InputError("evaluation.tasks must be a nonempty list of olmo-eval tasks")
    names = set()
    for task in tasks:
        if not isinstance(task, dict) or set(task) - {
            "task",
            "interval",
            "generation",
            "scoring",
            "harness",
            "harness_preset",
            "kind",
            "arguments",
            "auxiliary_gpus",
            "shard",
            "runtime",
        }:
            raise InputError(
                "evaluation.tasks accept task, interval, generation, scoring, harness, harness_preset, kind, arguments, auxiliary_gpus, shard and runtime"
            )
        name = task.get("task")
        if not isinstance(name, str) or not name or name in names:
            raise InputError("evaluation task names must be nonempty and unique")
        names.add(name)
        auxiliary_gpus = task.get("auxiliary_gpus", 0)
        if type(auxiliary_gpus) is not int or auxiliary_gpus < 0:
            raise InputError("evaluation task auxiliary_gpus must be a nonnegative integer")
        if "shard" in task and (not isinstance(task["shard"], str) or not task["shard"].strip()):
            raise InputError("evaluation task shard must be a nonempty string")
        task_runtime = task.get("runtime", {})
        if not isinstance(task_runtime, dict) or set(task_runtime) - {
            "image",
            "revision",
            "provider_kwargs",
            "allow_extended_context",
            "save_requests",
        }:
            raise InputError(
                "evaluation task runtime accepts image, revision, provider_kwargs, allow_extended_context and save_requests"
            )
        if {"image", "revision"}.intersection(task_runtime) and not (
            re.fullmatch(r"[0-9A-HJKMNP-TV-Z]{26}", str(task_runtime.get("image", "")))
            and re.fullmatch(r"[0-9a-f]{40}", str(task_runtime.get("revision", "")))
        ):
            raise InputError("evaluation task runtime image and revision must be pinned together")
        task_kwargs = task_runtime.get("provider_kwargs", {})
        if not isinstance(task_kwargs, dict) or any(
            not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", key) or key in reserved
            for key in task_kwargs
        ):
            raise InputError(
                "evaluation task runtime provider_kwargs cannot override the frozen checkpoint or GPU allocation"
            )
        if type(task_runtime.get("allow_extended_context", False)) is not bool:
            raise InputError("evaluation task allow_extended_context must be boolean")
        if type(task_runtime.get("save_requests", True)) is not bool:
            raise InputError("evaluation task save_requests must be boolean")
        effective_kwargs = _merge_provider_kwargs(kwargs, task_kwargs)
        kind = task.get("kind", "task")
        if kind not in ("task", "external"):
            raise InputError("evaluation task kind must be task or external")
        if kind == "external":
            if server_args and effective_kwargs["profile"] != "generic":
                raise InputError(
                    "Profiled SciCode evaluation uses evaluation.provider_kwargs for serving settings. "
                    "Remove external_server_args, or select profile=generic for a manually configured server."
                )
            if not server_args:
                try:
                    evaluation_runner.scicode_server_options(effective_kwargs)
                except ValueError as error:
                    raise InputError(str(error)) from error
            if name != "scicode":
                raise InputError("Only scicode external evaluation has a supported artifact validation contract")
            if any(task.get(key) for key in ("generation", "scoring", "harness", "harness_preset")):
                raise InputError(
                    "External evaluation uses arguments instead of generation, scoring or harness settings"
                )
            arguments = task.get("arguments", {})
            if not isinstance(arguments, dict) or arguments.get("split") != "validation":
                raise InputError("SciCode development evaluation requires arguments.split=validation")
            # Templates stay loadable; validate_scicode_reference_path rejects unresolved paths at launch.
            if "h5py_host_path" in arguments and (
                not isinstance(arguments["h5py_host_path"], str) or not arguments["h5py_host_path"]
            ):
                raise InputError(SCICODE_REFERENCE_HELP)
        elif "arguments" in task:
            raise InputError("evaluation task arguments require kind=external")
        preset = task.get("harness_preset", "default")
        if not isinstance(preset, str) or not preset:
            raise InputError("evaluation task harness_preset must be a nonempty string")
        harness = task.get("harness", {})
        if not isinstance(harness, dict) or any(not isinstance(key, str) or not key for key in harness):
            raise InputError("evaluation task harness must be a table of flat olmo-eval harness overrides")
        if any(key == "provider" or key.startswith("provider.") for key in harness):
            raise InputError("evaluation task harness cannot override the frozen checkpoint provider")
        task.setdefault("interval", value["interval"])
        if type(task["interval"]) is not int or task["interval"] < 0:
            raise InputError("evaluation task interval must be a nonnegative integer (0 disables periodic evaluation)")
        for key in ("generation", "scoring"):
            task.setdefault(key, {})
            if not isinstance(task[key], dict):
                raise InputError(f"evaluation task {key} must be an override table")
            if any(name == "provider" or name.startswith("provider.") for name in task[key]):
                raise InputError("Use evaluation.provider_kwargs for provider options, not task overrides")
        # No credential values are accepted in overrides; use evaluator secrets.
        encoded = json.dumps(task).lower()
        if any(word in encoded for word in ("api_key", "password", "access_token", "api-key")):
            raise InputError("Use evaluation.secrets for credentials, not task overrides")
    if any(
        task.get("kind") == "external" and task["task"] == "scicode" and "h5py_host_path" not in task["arguments"]
        for task in tasks
    ):
        value["secrets"].setdefault(SCICODE_REFERENCE_SECRET, SCICODE_REFERENCE_SECRET)
    validate_judge_credentials(value)
    return value


def validate_scicode_reference_path(config):
    """Reject unresolved SciCode assets before allocating a training/evaluation job.

    Examples remain loadable for planning. The path belongs to the remote worker,
    so existence is checked there rather than on the submitting workstation.
    """
    for task in config.get("tasks", []):
        if task.get("kind") != "external" or task.get("task") != "scicode":
            continue
        if "h5py_host_path" not in task.get("arguments", {}):
            continue  # The evaluator resolves the default Beaker secret.
        path = task["arguments"]["h5py_host_path"]
        if (
            not isinstance(path, str)
            or not path.strip()
            or path != path.strip()
            or not Path(path).is_absolute()
            or re.search(r"YOUR_[A-Z_]+|[$<>]", path)
        ):
            raise InputError(SCICODE_REFERENCE_HELP)


def validate_judge_credentials(config):
    """Reject known gated managed-judge, OpenAI-judge, and dataset downloads without evaluator secrets."""
    has_hf = bool(config["secrets"].get("HF_TOKEN", "").strip())
    has_openai = bool(config["secrets"].get("OPENAI_API_KEY", "").strip())
    affected_hf = []
    affected_openai = []
    for task in config["tasks"]:
        if task.get("kind", "task") != "task" or not (config["initial"] or config["final"] or task["interval"] > 0):
            continue
        family = re.split(r"[_:]", task["task"], maxsplit=1)[0]
        if not has_hf:
            dataset = GATED_TASK_DATASETS.get(family)
            if dataset:
                affected_hf.append(f"{task['task']} (dataset={dataset})")
            harness = task.get("harness", {})
            for key, model in harness.items():
                if not re.fullmatch(r"auxiliary_providers\.[^.]+\.(model|tokenizer)", key):
                    continue
                provider = key.rsplit(".", 1)[0]
                if (
                    isinstance(model, str)
                    and model in GATED_JUDGE_MODELS
                    and harness.get(f"{provider}.kind") == "vllm_server"
                    and not harness.get(f"{provider}.base_url")
                ):
                    affected_hf.append(f"{task['task']} ({key}={model})")
        if not has_openai and family in OPENAI_JUDGED_TASK_FAMILIES:
            affected_openai.append(task["task"])
    if affected_hf:
        raise InputError(
            "Background evaluation requires an HF_TOKEN Beaker secret reference for gated judges or datasets: "
            + "; ".join(affected_hf)
            + '. Set evaluation.secrets.HF_TOKEN = "your-beaker-secret-name" or launch.secrets.HF_TOKEN '
            "(inherited by evaluation). The token's HF account must have accepted each model's or dataset's access terms. "
            "A token in the local environment is not forwarded to evaluator jobs."
        )
    if affected_openai:
        raise InputError(
            "Background evaluation requires an OPENAI_API_KEY Beaker secret reference for OpenAI-judged tasks: "
            + "; ".join(affected_openai)
            + '. Set evaluation.secrets.OPENAI_API_KEY = "your-beaker-secret-name".'
        )


def groups(config, update, total, *, force=False):
    """Merge coincident initial/periodic/final/stage-end milestones, grouped by harness settings."""
    selected = {}
    for task in config["tasks"]:
        due = config["initial"] if update == 0 else task["interval"] > 0 and update % task["interval"] == 0
        due = due or force or (update == total and config["final"])
        if due:
            key = json.dumps(
                {
                    "generation": task["generation"],
                    "kind": task.get("kind", "task"),
                    "harness_preset": task.get("harness_preset", "default"),
                    "harness": task.get("harness", {}),
                    "auxiliary_gpus": task.get("auxiliary_gpus", 0),
                    "shard": task.get("shard"),
                    "runtime": task.get("runtime", {}),
                },
                sort_keys=True,
            )
            selected.setdefault(key, []).append(task)
    return list(selected.values())


def total_updates(options):
    return (
        options["num_rollout"]
        * options["rollout_batch_size"]
        * options["n_samples_per_prompt"]
        // options["global_batch_size"]
    )


def snapshot(root, update):
    return Path(root) / "eval-snapshots" / f"update-{update:08d}" / "hf"


def plan(spec, options):
    config = spec.evaluation
    if config["mode"] != "background":
        return config
    total = total_updates(options)
    updates = {0} if config["initial"] else set()
    if config["final"]:
        updates.add(total)
    for task in config["tasks"]:
        if task["interval"] > 0:
            updates.update(range(task["interval"], total + 1, task["interval"]))
    return {
        **config,
        "mounts": spec.launch["weka_mounts"],
        "milestones": [
            {
                "update": update,
                "groups": groups(config, update, total),
                "snapshot": str(snapshot(spec.output["root"], update)),
            }
            for update in sorted(updates)
        ],
        "initial_checkpoint_reuse": spec.conversion["hf_output"],
        "retention": "manual cleanup only",
    }


def runtime(spec, options):
    return {
        **spec.evaluation,
        "root": spec.output["root"],
        "name": spec.name,
        "mounts": spec.launch["weka_mounts"],
        "total_updates": total_updates(options),
    }


def specification(receipt):
    config = receipt["evaluation"]
    validate_scicode_reference_path({"tasks": receipt.get("tasks", [])})
    # Carry the committed runner to the independent evaluator image. No source
    # checkout, dependency resolution or moving branch is used at job startup.
    runner = Path(__file__).with_name("evaluation_runner.py").read_bytes()
    if hashlib.sha256(runner).hexdigest() != receipt["runner_sha256"]:
        raise InputError("Evaluator runner differs from the recorded source; use its committed checkout")
    payload = base64.b64encode(json.dumps(receipt).encode()).decode()
    source = base64.b64encode(runner).decode()
    setup = f"import base64,pathlib; pathlib.Path('/tmp/evaluate.py').write_bytes(base64.b64decode({source!r})); pathlib.Path('/tmp/evaluation.json').write_bytes(base64.b64decode({payload!r}))"
    sandbox = any(
        task.get("kind") == "external" or task.get("harness_preset") == "codex_python"
        for task in receipt.get("tasks", [])
    )
    sandbox_env = (
        [{"name": name, "value": "1"} for name in ("BEAKER_ALLOW_SUBCONTAINERS", "BEAKER_SKIP_DOCKER_SOCKET")]
        if sandbox
        else []
    )
    context_env = (
        [{"name": "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN", "value": "1"}]
        if config.get("allow_extended_context", False)
        else []
    )
    return {
        "version": "v2",
        "budget": config["budget"],
        "description": f"MILES background evaluation {receipt['training']['name']} update {receipt['update']}",
        "tasks": [
            {
                "name": "evaluation",
                "image": {"beaker": config["image"]},
                "command": ["bash", "-c"],
                "arguments": [
                    f"set -euo pipefail\npython -c {shlex.quote(setup)}\npython /tmp/evaluate.py run /tmp/evaluation.json"
                ],
                "datasets": [{"mountPath": m["mount_path"], "source": {"weka": m["weka"]}} for m in config["mounts"]],
                "result": {"path": "/output"},
                "resources": {
                    "gpuCount": config["gpus"] + max(task.get("auxiliary_gpus", 0) for task in receipt["tasks"]),
                    "sharedMemory": "32 GiB",
                },
                "constraints": {"cluster": [config["cluster"]]},
                "context": {"priority": "high", "autoResume": True},
                "timeout": config["timeout"],
                "envVars": sandbox_env
                + context_env
                + [{"name": name, "secret": secret} for name, secret in config["secrets"].items()],
            }
        ],
    }


def submit(receipt, path):
    """One attempt with a hard process deadline. Timeout means ambiguous submission."""
    spec_path = path.with_suffix(".beaker.json")
    try:
        if receipt["update"] and not (Path(receipt["checkpoint"]) / ".complete").is_file():
            raise ValueError("Snapshot completion marker missing; refusing submission")
        state.atomic_json(spec_path, specification(receipt))
        with infra_timeouts.watch(
            "background evaluation submission", previous_timeout=receipt["evaluation"]["submit_timeout"]
        ):
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "open_instruct.miles.evaluation.evaluation_submit",
                    str(spec_path),
                    receipt["evaluation"]["workspace"],
                    f"miles-eval-{hashlib.sha256(receipt['evaluation']['root'].encode()).hexdigest()[:10]}-{receipt['update']}-{receipt['group_id']}",
                    str(int(infra_timeouts.seconds(receipt["evaluation"]["submit_timeout"]))),
                ],
                capture_output=True,
                text=True,
                timeout=infra_timeouts.seconds(receipt["evaluation"]["submit_timeout"]),
                check=True,
            )
        response = json.loads(result.stdout)
        experiment = response[0] if isinstance(response, list) else response
        receipt.update(status="submitted", experiment_id=experiment["id"])
    except Exception as error:
        # Do not persist child stdout/stderr: tools may echo credential values.
        receipt.update(
            status="submission_failed",
            error=type(error).__name__,
            diagnostic="Submission failed or timed out; inspect Beaker before manual resubmission. No automatic retry.",
        )
        if isinstance(error, InputError):
            # Our specification InputErrors contain controlled diagnostics, not
            # child output or credential values. Keep the actionable message.
            receipt["diagnostic"] = str(error)
        if isinstance(error, subprocess.CalledProcessError):
            receipt["exit_code"] = error.returncode
            try:
                # Only the controlled child emits this redacted JSON diagnostic.
                detail = json.loads((error.stderr or "").splitlines()[-1])
                if isinstance(detail, dict) and set(detail) == {"error", "message"}:
                    receipt["submission_error"] = detail
            except (ValueError, IndexError):
                pass
        logger.warning(
            "BACKGROUND EVALUATION GAP at update %s: %s; receipt %s",
            receipt["update"],
            receipt.get("submission_error", f"{receipt['error']}: {receipt['diagnostic']}"),
            path,
        )
    state.atomic_json(path, receipt)


# Bounded wait so final-checkpoint submissions finish reliably on clean exit without hanging training.
FINAL_DRAIN_TIMEOUT = 300.0


class Coordinator:
    """Driver-only submitter with one daemon worker and bounded drain at clean exit."""

    def __init__(self, config, training):
        self.config = config
        self.training = training
        self._lock = threading.Lock()
        self._worker_running = False
        self._pending_priority = []
        self.worker = None

    def dispatch(self, update, checkpoint, *, final=False, stage_end=False):
        self.dispatch_batch(
            [(update, checkpoint)], final=final, stage_end=stage_end, stage_end_update=update if stage_end else None
        )

    def dispatch_batch(self, milestones, *, final=False, stage_end=False, stage_end_update=None):
        """Accept one collection together; final/stage_end includes all tasks at the milestone update."""
        try:
            self._dispatch_batch(milestones, final=final, stage_end=stage_end, stage_end_update=stage_end_update)
        except Exception as error:
            # Local receipt/submission preparation is independent of trainer health.
            logger.warning("BACKGROUND EVALUATION GAP: cannot record/submit collection (%s)", type(error).__name__)

    def drain(self, timeout=None):
        """Wait up to a bounded deadline for the active submission worker before driver exit."""
        with self._lock:
            worker = self.worker
        if worker is None or not worker.is_alive():
            return True
        budget = FINAL_DRAIN_TIMEOUT if timeout is None else timeout
        worker.join(timeout=budget)
        if worker.is_alive():
            logger.warning(
                "BACKGROUND EVALUATION GAP: submission worker still active after %.1fs drain; "
                "remaining receipts stay pending on disk (inspect Beaker before manual resubmission with "
                "`python -m open_instruct.miles.evaluation.evaluation resubmit <receipt>`)",
                budget,
            )
            return False
        return True

    def _dispatch_batch(self, milestones, *, final=False, stage_end=False, stage_end_update=None):
        is_priority = (
            final
            or stage_end
            or (
                self.config.get("final", False)
                and any(update == self.config.get("total_updates") for update, _ in milestones)
            )
        )
        with self._lock:
            worker_active = self._worker_running
        # Periodic milestones stay best-effort and drop when the submitter is busy.
        # Final and stage-end milestones never drop: they queue behind the active worker so the
        # bounded shutdown drain submits them without blocking the training loop.
        busy = worker_active and not is_priority
        receipts = []
        for index, (update, checkpoint) in enumerate(milestones):
            is_last = index == len(milestones) - 1
            force_milestone = stage_end and (is_last if stage_end_update is None else update == stage_end_update)
            try:
                receipts.extend(
                    self._receipts(
                        update,
                        checkpoint,
                        busy=busy,
                        final=final and is_last,
                        force=force_milestone,
                        reclaim_skipped_busy=is_priority,
                    )
                )
            except Exception as error:
                logger.warning(
                    "BACKGROUND EVALUATION GAP at update %s: cannot record (%s)", update, type(error).__name__
                )
        if not receipts:
            return
        with self._lock:
            if self._worker_running:
                if is_priority:
                    self._pending_priority.extend(receipts)
                    return
                for receipt, path in receipts:
                    receipt.update(status="skipped_busy", diagnostic="Submission worker busy; milestone dropped")
                    state.atomic_json(path, receipt)
                return
            self._worker_running = True
            self.worker = threading.Thread(
                target=self._submit_loop, args=(receipts,), daemon=True, name="miles-evaluation-submit"
            )
            self.worker.start()

    def _submit_loop(self, receipts):
        batch = receipts
        try:
            while batch:
                self._submit(batch)
                with self._lock:
                    if self._pending_priority:
                        batch = self._pending_priority
                        self._pending_priority = []
                    else:
                        self._worker_running = False
                        return
        except BaseException:
            with self._lock:
                self._worker_running = False
            raise

    def _receipts(self, update, checkpoint, *, busy, final=False, force=False, reclaim_skipped_busy=False):
        if update == 0:
            state.atomic_json(
                snapshot(self.config["root"], 0).parent / "reference.json",
                {"checkpoint": str(checkpoint), "update": 0, "reuse_initial_hf": True},
            )
        eval_dir = Path(self.config["root"]) / "evaluation"
        claimed_tasks = set()
        if eval_dir.is_dir():
            for existing_path in eval_dir.glob(f"update-{update:08d}-*.json"):
                # Beaker submission specs share the receipt's stem, but their tasks are Beaker job specs.
                if existing_path.name.endswith(".beaker.json"):
                    continue
                try:
                    existing = json.loads(existing_path.read_text())
                except (OSError, ValueError):
                    continue
                if existing.get("status") != "skipped_busy":
                    claimed_tasks.update(task["task"] for task in existing.get("tasks", []) if isinstance(task, dict))
        receipts = []
        for tasks in groups(self.config, update, update if final else self.config["total_updates"], force=force):
            tasks = [task for task in tasks if task["task"] not in claimed_tasks]
            if not tasks:
                continue
            key = hashlib.sha256(json.dumps(tasks, sort_keys=True).encode()).hexdigest()[:16]
            path = eval_dir / f"update-{update:08d}-{key}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            # Exclusive claim also protects against a duplicate coordinator call.
            try:
                with path.open("x") as stream:
                    json.dump({"status": "claimed", "update": update}, stream)
            except FileExistsError:
                if not reclaim_skipped_busy:
                    continue  # Including ambiguous/failed attempts: never retry automatically.
                try:
                    existing = json.loads(path.read_text())
                except (OSError, ValueError):
                    continue
                # Only reclaim skipped_busy receipts, which never invoked Beaker submission.
                if existing.get("status") != "skipped_busy":
                    continue
            task_runtime = tasks[0].get("runtime", {})
            effective_config = (
                self.config
                | task_runtime
                | {
                    "provider_kwargs": _merge_provider_kwargs(
                        self.config["provider_kwargs"], task_runtime.get("provider_kwargs", {})
                    )
                }
                if task_runtime
                else self.config
            )
            receipt = dict(
                schema_version=1,
                update=update,
                checkpoint=str(checkpoint),
                tasks=tasks,
                group_id=key,
                evaluation=effective_config,
                training=self.training,
                status="pending",
                runner_sha256=hashlib.sha256(
                    Path(__file__).with_name("evaluation_runner.py").read_bytes()
                ).hexdigest(),
            )
            if busy:
                receipt.update(status="skipped_busy", diagnostic="Submission worker busy; milestone dropped")
                logger.warning("BACKGROUND EVALUATION GAP at update %s: submission worker busy", update)
            state.atomic_json(path, receipt)
            if receipt["status"] == "pending":
                receipts.append((receipt, path))
        return receipts

    @staticmethod
    def _submit(receipts):
        # Submit sequentially in the single daemon worker thread. Concurrent POSTs
        # to the same Beaker workspace trigger transient HTTP 409 write conflicts
        # that beaker-py reports as BeakerExperimentConflict; sequential submission
        # of a ~42-shard panel completes in ~45s, well within FINAL_DRAIN_TIMEOUT.
        for receipt, path in receipts:
            try:
                submit(receipt, path)
            except Exception as error:
                logger.warning("BACKGROUND EVALUATION GAP: receipt %s (%s)", path, type(error).__name__)


def main():
    parser = argparse.ArgumentParser(description="Manually resubmit one evaluation receipt; no automatic retries")
    parser.add_argument("command", choices=("resubmit",))
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text())
    # Preserve the old receipt/results and make the explicit new attempt reviewable.
    receipt.update(status="pending", group_id=uuid.uuid4().hex[:16], resubmission_of=str(args.receipt))
    receipt.pop("experiment_id", None)
    receipt.pop("error", None)
    path = args.receipt.with_name(f"{args.receipt.stem}-manual-{receipt['group_id']}.json")
    state.atomic_json(path, receipt)
    submit(receipt, path)
    print(path)
    if receipt["status"] != "submitted":
        raise SystemExit(1)


if __name__ == "__main__":
    main()


def training_snapshot(args, update):
    """Return a requested export path for the backend after an optimizer update."""
    config = args.background_evaluation
    if groups(config, update, config["total_updates"]):
        return str(snapshot(config["root"], update))
    return None


def updates_per_rollout(args):
    return args.rollout_batch_size * args.n_samples_per_prompt // args.global_batch_size


def mid_rollout_snapshot(args, update):
    # Only the optimizer loop can capture intermediate weights. The driver owns
    # the boundary so it can commit any native checkpoint before exporting HF.
    if update % updates_per_rollout(args) == 0:
        return None
    return training_snapshot(args, update)
