"""CPU regressions for TPU tooling; cloud commands and checkpoint I/O are replaced locally."""

import copy
import fcntl
import hashlib
import json
import math
import os
import random
import re
import runpy
import shutil
import subprocess
import sys
import types
from importlib import util
from pathlib import Path

import datasets
import numpy as np
import pyarrow as pa
import pytest
import torch
import yaml
from pyarrow import parquet as pq
from safetensors import torch as safetensors_torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts/tpu/maxtext"
BUILDERS = [
    ("data/build_full_dolci.py", "allenai/Dolci-Instruct-SFT"),
    ("olmo35/build_full_dolci_think.py", "allenai/Dolci-Think-SFT"),
]


def load_script(name):
    spec = util.spec_from_file_location("tpu_test_script", SCRIPTS / name)
    assert spec is not None and spec.loader is not None
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("script,dataset_id", BUILDERS)
def test_builder_resolves_one_revision_and_shards_each_row_once(monkeypatch, tmp_path, script, dataset_id):
    module = load_script(script)
    rows = datasets.Dataset.from_list(
        [
            {"id": str(i), "messages": [{"role": "assistant", "content": str(i)}], "source_dataset": "test"}
            for i in range(6)
        ]
    )
    calls = []

    def load(*args, **kwargs):
        calls.append((args, kwargs))
        return rows

    monkeypatch.setattr(module.datasets, "load_dataset", load)
    out = tmp_path / "shards"
    monkeypatch.setattr(sys, "argv", [script, str(out), "2", "7", "--revision", "one-commit"])
    module.main()
    assert calls == [((dataset_id,), {"revision": "one-commit", "split": "train", "cache_dir": None})]
    actual = [row for shard in out.glob("*.parquet") for row in pq.read_table(shard).to_pylist()]
    assert sorted(row["id"] for row in actual) == [str(i) for i in range(6)]
    assert all(row["messages"][0]["content"] == row["id"] for row in actual)


@pytest.mark.parametrize("script,dataset_id", BUILDERS)
def test_builder_refuses_old_output_before_loading(monkeypatch, tmp_path, script, dataset_id):
    module = load_script(script)
    stale = tmp_path / "train-00000-of-00003.parquet"
    stale.write_bytes(b"old dataset")
    monkeypatch.setattr(module.datasets, "load_dataset", lambda *a, **kw: pytest.fail("must reject before loading"))
    monkeypatch.setattr(sys, "argv", [script, str(tmp_path), "2", "7"])
    with pytest.raises(SystemExit, match="2"):
        module.main()
    assert stale.read_bytes() == b"old dataset"


@pytest.mark.parametrize("script,dataset_id", BUILDERS)
def test_builder_accepts_explicit_local_files(monkeypatch, tmp_path, script, dataset_id):
    module = load_script(script)
    source = tmp_path / "source.parquet"
    datasets.Dataset.from_list(
        [{"id": "a", "messages": [{"role": "assistant", "content": "hello"}], "source_dataset": "test"}]
    ).to_parquet(source)
    out = tmp_path / "out"
    monkeypatch.setattr(
        sys, "argv", [script, str(out), "1", "0", "--data-files", str(source), "--cache-dir", str(tmp_path / "cache")]
    )
    module.main()
    assert pq.read_table(next(out.glob("*.parquet"))).column("id").to_pylist() == ["a"]


def executable(path, source):
    path.write_text(source)
    path.chmod(0o755)


@pytest.mark.parametrize(
    "state,api_error,log_error,expected",
    [
        ("Completed", "0", "0", 0),
        ("Completed", "once", "0", 0),
        ("Failed", "0", "0", 1),
        ("", "0", "0", 124),
        ("", "42", "0", 42),
        ("Completed", "0", "1", 1),
    ],
)
def test_watcher_reports_outcome(tmp_path, state, api_error, log_error, expected):
    executable(
        tmp_path / "kubectl",
        """#!/bin/bash
case "$*" in
  *"get jobset"*)
    if [[ "$API_ERROR" == once ]]; then
      if [[ ! -e "$FAIL_ONCE" ]]; then touch "$FAIL_ONCE"; exit 42; fi
      printf '%s' "$FAKE_STATE"; exit 0
    fi
    printf '%s' "$FAKE_STATE"; exit "$API_ERROR" ;;
  *"get pods"*"-o name"*) echo pod/test ;;
  *"get pods"*) echo 'test 1/1 Running 0' ;;
  *"logs"*)
    [[ "$*" != *--request-timeout* ]] || exit 99
    echo 'step log'; exit "$LOG_ERROR" ;;
  *) exit 99 ;;
esac
""",
    )
    executable(tmp_path / "sleep", "#!/bin/sh\nexit 0\n")
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "FAKE_STATE": state,
        "API_ERROR": api_error,
        "FAIL_ONCE": str(tmp_path / "failed-once"),
        "LOG_ERROR": log_error,
        "RUNS_DIR": str(tmp_path / "logs"),
    }
    result = subprocess.run(
        ["bash", str(SCRIPTS / "k8s/watch_jobset.sh"), "job", "run", "1"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == expected, result.stdout + result.stderr
    if log_error == "0":
        assert (tmp_path / "logs/run/test.log").read_text() == "step log\n"
    if api_error == "42":
        assert "state=running" not in result.stdout


def test_watcher_collects_other_pods_after_one_log_failure(tmp_path):
    executable(
        tmp_path / "kubectl",
        """#!/bin/bash
case "$*" in
  *"get jobset"*) echo Completed ;;
  *"get pods"*"-o name"*) printf 'pod/bad\npod/good\n' ;;
  *"get pods"*) echo 'good 1/1 Running 0' ;;
  *"logs pod/bad"*) exit 1 ;;
  *"logs pod/good"*) echo 'good log' ;;
  *) exit 99 ;;
esac
""",
    )
    logs = tmp_path / "logs/run"
    logs.mkdir(parents=True)
    (logs / "bad.log").write_text("previous snapshot")
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "RUNS_DIR": str(tmp_path / "logs")}
    result = subprocess.run(
        ["bash", str(SCRIPTS / "k8s/watch_jobset.sh"), "job", "run", "1"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 1
    assert (logs / "good.log").read_text() == "good log\n"
    assert (logs / "bad.log").read_text() == "previous snapshot"


SMALL_3K = SCRIPTS / "k8s/olmo35-small-sft-8x8x48"


def overlay_generators(overlay):
    kustomization = yaml.safe_load((overlay / "kustomization.yaml").read_text())
    return {gen["name"].rsplit("-", 1)[1]: gen for gen in kustomization["configMapGenerator"]}


def overlay_env(overlay):
    return dict(literal.split("=", 1) for literal in overlay_generators(overlay)["env"]["literals"])


def test_small_sft_3k_pins_a_fork_commit_and_applies_no_patches():
    repo, sha = (SMALL_3K / "maxtext_source").read_text().split()
    assert repo == "https://github.com/abhishekraok/maxtext.git" and re.fullmatch("[0-9a-f]{40}", sha)
    assert overlay_generators(SMALL_3K)["launcher"]["files"] == [
        "train_sft_perf.sh",
        "perf_wrapper.py",
        "maxtext_source",
    ]
    assert not list(SMALL_3K.glob("*.patch"))
    launcher = (SMALL_3K / "train_sft_perf.sh").read_text()
    assert ".patch" not in launcher and not re.search(r"\bpatch\s+-", launcher)


def test_small_sft_3k_slice_mesh_and_batch_agree():
    env = overlay_env(SMALL_3K)
    tokens = env["EXTRA_ARGS"].split()
    args = dict(token.split("=", 1) for token in tokens)
    assert len(args) == len(tokens)  # no flag given twice
    jobset = yaml.safe_load((SMALL_3K / "jobset.yaml").read_text())
    job = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]
    pod = job["template"]["spec"]
    chips = math.prod(int(n) for n in pod["nodeSelector"]["cloud.google.com/gke-tpu-topology"].split("x"))
    assert chips == int(env["TOTAL_DEVICES"]) == 4 * job["parallelism"] == 4 * job["completions"]
    assert chips == math.prod(int(args[f"ici_{axis}_parallelism"]) for axis in ("data", "fsdp", "expert"))
    assert int(env["GLOBAL_BATCH"]) == chips * float(env["PER_DEVICE_BATCH"])  # no gradient accumulation
    names = {kind: gen["name"] for kind, gen in overlay_generators(SMALL_3K).items()}
    assert pod["containers"][0]["envFrom"][0]["configMapRef"]["name"] == names["env"]
    assert pod["volumes"][0]["configMap"]["name"] == names["launcher"]


@pytest.mark.parametrize(
    "case,code,stderr",
    [
        ("template", 2, "Set RUN_NAME"),
        ("pinned", 7, ""),
        ("bad pin", 2, "maxtext_source must hold"),
        ("empty base", 1, "LOAD_PARAMETERS_PATH"),
    ],
)
def test_small_sft_3k_launcher_fetches_the_pinned_commit(tmp_path, case, code, stderr):
    launcher = tmp_path / "launcher"
    launcher.mkdir()
    shutil.copy(SMALL_3K / "train_sft_perf.sh", launcher)
    shutil.copy(SMALL_3K / "maxtext_source", launcher)
    if case == "bad pin":
        (launcher / "maxtext_source").write_text("https://github.com/abhishekraok/maxtext.git b4fabf77\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # Stands in for python3: the batch arithmetic runs for real, the download script is captured and fails.
    executable(
        bin_dir / "python3",
        """#!/bin/bash
if [[ "$1" == - ]]; then cat > "$CAPTURE"; exit 7; fi
if [[ "$1" == -c && "$2" == *slots* ]]; then exec "$REAL_PYTHON" "$@"; fi
echo "$TMP_PATH"
""",
    )
    env = overlay_env(SMALL_3K)
    if case != "template":
        env.update(
            RUN_NAME="test-run",
            LOAD_PARAMETERS_PATH="gs://bucket/0/items",
            TRAIN_FILES="/data/stream/*.parquet",
            STEPS="10",
            LR_SCHEDULE_STEPS="10",
        )
    if case == "empty base":
        env["LOAD_PARAMETERS_PATH"] = ""  # would train from random init
    capture = tmp_path / "download.py"
    env = {
        **os.environ,
        **env,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "CAPTURE": str(capture),
        "REAL_PYTHON": sys.executable,
        "TMP_PATH": str(tmp_path),
    }
    result = subprocess.run(
        ["bash", str(launcher / "train_sft_perf.sh")], env=env, capture_output=True, text=True, timeout=15
    )
    assert result.returncode == code, result.stdout + result.stderr
    assert stderr in result.stderr
    if case == "pinned":
        _, sha = (SMALL_3K / "maxtext_source").read_text().split()
        assert f'"https://codeload.github.com/abhishekraok/maxtext/tar.gz/{sha}"' in capture.read_text()
    else:
        assert not capture.exists()


@pytest.mark.parametrize("image", ["image", "image-olmo35-rf", "image-olmo35-fs", "image-olmo35-dr"])
@pytest.mark.parametrize("service_account", ["", "projects/test/serviceAccounts/builder@example.com"])
def test_image_build_config_is_portable_and_account_is_optional(tmp_path, image, service_account):
    root = tmp_path / "maxtext"
    shutil.copytree(SCRIPTS / image, root / image)
    executable(
        root / "fetch_patches.sh",
        """#!/bin/bash
set -eu
read -r _ _ _ name < maxtext_source
mkdir -p patches
printf 'test patch\n' > "patches/$name"
""",
    )
    executable(
        tmp_path / "gcloud",
        """#!/bin/bash
for arg in "$@"; do
  case "$arg" in --config=*) cp "${arg#--config=}" "$CAPTURE_CONFIG" ;; esac
done
""",
    )
    capture = tmp_path / "build.yaml"
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "TMPDIR": str(tmp_path),
        "CAPTURE_CONFIG": str(capture),
        "BUILD_SERVICE_ACCOUNT": service_account,
    }
    result = subprocess.run(
        ["bash", str(root / image / "build.sh")], env=env, capture_output=True, text=True, timeout=15
    )
    assert result.returncode == 0, result.stdout + result.stderr
    config = yaml.safe_load(capture.read_text())
    assert config.get("serviceAccount", "") == service_account
    digest = hashlib.sha256((root / image / "Dockerfile").read_bytes() + b"test patch\n").hexdigest()[:8]
    prefix = {
        "image": "e259ed61-p",
        "image-olmo35-rf": "51f8cc4b-p907d86f3-rf",
        "image-olmo35-fs": "51f8cc4b-p907d86f3-rfb46e215e-bs3ec936c3-dc88c6c7ea-fs",
        "image-olmo35-dr": "51f8cc4b-p907d86f3-rfb46e215e-bs3ec936c3-dc88c6c7ea-dr",
    }[image]
    assert config["images"][0].endswith(prefix + digest)
    assert not list(tmp_path.glob("maxtext-build.*"))


def checkpoint_stubs(monkeypatch, state, saves=True):
    saved = {}

    def tree_map(fn, value, is_leaf=None):
        if is_leaf and is_leaf(value):
            return fn(value)
        return (
            {key: tree_map(fn, child, is_leaf) for key, child in value.items()}
            if isinstance(value, dict)
            else fn(value)
        )

    class Manager:
        def __init__(self, *args, **kwargs):
            saved["out"] = args[0]

        def save(self, step, args):
            if saves:
                saved.update(args)
            return saves  # orbax returns False when the step already exists

        def wait_until_finished(self):
            pass

    checkpoint = types.SimpleNamespace(
        PyTreeCheckpointer=lambda: types.SimpleNamespace(
            metadata=lambda path: types.SimpleNamespace(tree=state), restore=lambda *a, **kw: copy.deepcopy(state)
        ),
        RestoreArgs=lambda **kw: None,
        CheckpointManager=Manager,
        args=types.SimpleNamespace(Composite=lambda **kw: kw, PyTreeSave=lambda value: value),
    )
    monkeypatch.setitem(sys.modules, "jax", types.SimpleNamespace(tree=types.SimpleNamespace(map=tree_map)))
    monkeypatch.setitem(sys.modules, "orbax", types.SimpleNamespace(checkpoint=checkpoint))
    return saved


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("remote", [False, True])
def test_resize_handles_tunix_and_converter_layouts(monkeypatch, tmp_path, wrapped, remote):
    def leaf(value):
        return {"value": value} if wrapped else value

    params = {
        "token_embedder": {"embedding": leaf(np.arange(8).reshape(4, 2))},
        "decoder": {"logits_dense": {"kernel": leaf(np.arange(8).reshape(2, 4))}},
    }
    state = params if wrapped else {"params": {"params": params}}
    saved = checkpoint_stubs(monkeypatch, state)
    out = "gs://test-bucket/new-checkpoint" if remote else str(tmp_path / "out")
    monkeypatch.setattr(sys, "argv", ["resize_vocab.py", "source", out, "3"])
    runpy.run_path(str(SCRIPTS / "resize_vocab.py"), run_name="__main__")
    result = saved["items"] if wrapped else saved["items"]["params"]["params"]
    assert saved["out"] == out
    embedding = result["token_embedder"]["embedding"]
    kernel = result["decoder"]["logits_dense"]["kernel"]
    if wrapped:
        embedding, kernel = embedding["value"], kernel["value"]
    np.testing.assert_array_equal(embedding, np.arange(8).reshape(4, 2)[:3])
    np.testing.assert_array_equal(kernel, np.arange(8).reshape(2, 4)[:, :3])


def test_resize_refuses_existing_step(monkeypatch, tmp_path):
    params = {
        "token_embedder": {"embedding": np.arange(8).reshape(4, 2)},
        "decoder": {"logits_dense": {"kernel": np.arange(8).reshape(2, 4)}},
    }
    checkpoint_stubs(monkeypatch, {"params": {"params": params}}, saves=False)
    monkeypatch.setattr(sys, "argv", ["resize_vocab.py", "source", str(tmp_path / "out"), "3"])
    with pytest.raises(SystemExit, match="already holds step 0"):
        runpy.run_path(str(SCRIPTS / "resize_vocab.py"), run_name="__main__")


@pytest.mark.parametrize("kda_decay", [None, "decay-fp32", "fp32", "bf16-grid"])
def test_export_uses_sharded_reference_metadata_without_old_weights(monkeypatch, tmp_path, kda_decay):
    decay = {
        "A_log": np.array([1.234567], dtype=np.float32),
        "dt_bias": np.array([0.1234567, -0.2345678], dtype=np.float32),
    }
    convs = {f"{kind}_conv": np.full((2, 4), 1.234567 + i, dtype=np.float32) for i, kind in enumerate("qkv")}
    off_grid = [*decay.values(), *convs.values()]
    assert all(not torch.equal(value, value.bfloat16().float()) for value in map(torch.from_numpy, off_grid))
    scale = {"scale": np.ones(2, dtype=np.float32)}
    linear = {"kernel": np.ones((2, 2), dtype=np.float32)}
    projection_names = {
        "w_q": "q_proj",
        "w_k": "k_proj",
        "w_v": "v_proj",
        "f_proj_1": "f_proj_1",
        "f_proj_2": "f_proj_2",
        "w_b": "beta_proj",
        "g_proj_1": "g_proj_1",
        "g_proj_2": "g_proj_2",
        "w_out": "o_proj",
    }
    params = {
        "token_embedder": {"embedding": np.array([[1, 2]], dtype=np.float32)},
        "decoder": {
            "embedding_norm": {"scale": np.array([3, 4], dtype=np.float32)},
            "decoder_norm": {"scale": np.array([5, 6], dtype=np.float32)},
            "logits_dense": {"kernel": np.array([[7], [8]], dtype=np.float32)},
            "layers_0": {
                "layer_0": {
                    "attn_in_norm": scale,
                    "attn_out_norm": scale,
                    "ffn_in_norm": scale,
                    "ffn_out_norm": scale,
                    "mixer": {
                        **decay,
                        **{name: linear for name in projection_names},
                        "g_proj_2": {**linear, "bias": np.zeros(2, dtype=np.float32)},
                        **convs,
                        "o_norm": scale,
                    },
                    "shared_ffn": {"wi_0": linear, "wi_1": linear, "wo": linear},
                }
            },
        },
    }
    checkpoint_stubs(monkeypatch, {"params": {"params": params}})
    ref = tmp_path / "ref"
    ref.mkdir()
    shapes = {
        "model.embed_tokens.weight": (1, 2),
        "model.embed_norm.weight": (2,),
        "model.norm.weight": (2,),
        "lm_head.weight": (1, 2),
        **{
            f"model.layers.0.{position}_{block}_layernorm.weight": (2,)
            for position in ("pre", "post")
            for block in ("attention", "feedforward")
        },
        **{f"model.layers.0.self_attn.{name}": value.shape for name, value in decay.items()},
        **{f"model.layers.0.self_attn.{name}.weight": (2, 2) for name in projection_names.values()},
        **{f"model.layers.0.self_attn.{kind}_conv1d.weight": (2, 1, 4) for kind in "qkv"},
        "model.layers.0.self_attn.g_proj_2.bias": (2,),
        "model.layers.0.self_attn.o_norm.weight": (2,),
        **{f"model.layers.0.mlp.{name}_proj.weight": (2, 2) for name in ("gate", "up", "down")},
    }
    weight_map = {}
    for i, (key, shape) in enumerate(shapes.items()):
        name = f"model-{i}.safetensors"
        safetensors_torch.save_file({key: torch.zeros(shape, dtype=torch.bfloat16)}, str(ref / name))
        weight_map[key] = name
    (ref / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (ref / "config.json").write_text(
        json.dumps(
            {
                "vocab_size": 1,
                "num_hidden_layers": 1,
                "num_attention_heads": 1,
                "head_dim": 2,
                "layer_types": ["linear_attention"],
            }
        )
    )
    (ref / "chat_templates").mkdir()
    (ref / "chat_templates/default.jinja").write_text("template")
    out = tmp_path / "out"
    option = [] if kda_decay is None else ["--kda-decay", kda_decay]
    monkeypatch.setattr(sys, "argv", ["export", "source", str(ref), str(out), *option])
    runpy.run_path(str(SCRIPTS / "olmo35/export_maxtext_to_hf.py"), run_name="__main__")
    assert sorted(path.name for path in out.glob("*.safetensors")) == ["model.safetensors"]
    assert not (out / "model.safetensors.index.json").exists()
    assert (out / "chat_templates/default.jinja").read_text() == "template"
    actual = safetensors_torch.load_file(str(out / "model.safetensors"))
    torch.testing.assert_close(actual["lm_head.weight"], torch.tensor([[7, 8]], dtype=torch.bfloat16))
    # No option is decay-fp32: decay masters in float32, convolution weights rounded to bfloat16.
    mode = kda_decay or "decay-fp32"
    on_grid = lambda value: torch.from_numpy(value).bfloat16().float()  # noqa: E731
    for name, value in decay.items():
        tensor = actual[f"model.layers.0.self_attn.{name}"]
        assert tensor.dtype == torch.float32
        assert torch.equal(tensor, on_grid(value) if mode == "bf16-grid" else torch.from_numpy(value))
    for name, value in convs.items():
        tensor = actual[f"model.layers.0.self_attn.{name}1d.weight"]
        assert tensor.dtype == (torch.float32 if mode == "fp32" else torch.bfloat16)
        want = torch.from_numpy(value) if mode == "fp32" else on_grid(value)
        assert torch.equal(tensor.float().reshape(value.shape), want)
    floating = {name for name, tensor in actual.items() if tensor.dtype == torch.float32}
    assert len(floating) == (5 if mode == "fp32" else 2)


def test_export_refuses_existing_output(monkeypatch, tmp_path):
    checkpoint_stubs(monkeypatch, {})
    (tmp_path / "existing.safetensors").write_bytes(b"old model")
    monkeypatch.setattr(sys, "argv", ["export", "source", "reference", str(tmp_path)])
    with pytest.raises(ValueError, match="new or empty"):
        runpy.run_path(str(SCRIPTS / "olmo35/export_maxtext_to_hf.py"), run_name="__main__")
    assert (tmp_path / "existing.safetensors").read_bytes() == b"old model"


def test_count_tokens_writes_only_the_requested_output(tmp_path):
    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.chat_template = "{% for message in messages %}{{ message.content }} {% endfor %}"
    tokenizer.save_pretrained(tmp_path / "tokenizer")
    data = tmp_path / "data"
    data.mkdir()
    datasets.Dataset.from_list(
        [{"messages": [{"role": "assistant", "content": text}]} for text in ["hello", "hello world"]]
    ).to_parquet(data / "train.parquet")
    output = tmp_path / "lengths.npy"
    command = [
        sys.executable,
        str(SCRIPTS / "data/count_tokens.py"),
        str(data),
        "32",
        str(tmp_path / "tokenizer"),
        "--output",
        str(output),
        "--workers",
        "1",
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    np.testing.assert_array_equal(np.load(output), [1, 2])
    assert not (data / "dolci_lens.npy").exists()
    previous = output.read_bytes()
    result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert result.returncode != 0
    assert output.read_bytes() == previous


def test_olmo3_export_resolves_relative_paths_before_changing_directory(tmp_path):
    python = tmp_path / "python wrapper"
    trace = tmp_path / "trace.jsonl"
    executable(
        python,
        """#!/usr/bin/env python3
import json
import os
import subprocess
import sys
from pathlib import Path

with open(os.environ['TRACE'], 'a') as stream:
    stream.write(json.dumps(sys.argv[1:]) + '\\n')
if sys.argv[1] == '-c':
    if sys.argv[2] == 'import sys; print(sys.executable)':
        print(Path(__file__).resolve())
    else:
        subprocess.run([sys.executable, *sys.argv[1:]], check=True)
elif sys.argv[1] == '-':
    code = sys.stdin.read()
    if 'PyTreeCheckpointer' in code:
        assert Path(sys.argv[2]).is_absolute()
        print(100352)
    elif 'PreTrainedTokenizerFast' in code:
        assert all(Path(arg).is_absolute() for arg in sys.argv[2:])
        print('metadata copied')
    else:
        sys.argv = sys.argv[1:]
        exec(code)
elif sys.argv[1].endswith('resize_vocab.py'):
    assert Path(sys.argv[1]).is_absolute() and Path(sys.argv[1]).is_file()
    assert Path(sys.argv[2]).is_absolute()
    (Path(sys.argv[3]) / '0/items').mkdir(parents=True)
elif sys.argv[1] == '-m':
    assert sys.argv[2] == 'maxtext.checkpoint_conversion.to_huggingface'
    out = next(arg.split('=', 1)[1] for arg in sys.argv if arg.startswith('base_output_directory='))
    Path(out).mkdir()
else:
    raise SystemExit('unexpected Python invocation')
""",
    )
    for name in ["params", "tokenizer", "base", "maxtext", "scratch"]:
        (tmp_path / name).mkdir()
    env = {
        **os.environ,
        "PY": str(python),
        "MAXTEXT_DIR": str(tmp_path / "maxtext"),
        "TMPDIR": str(tmp_path / "scratch"),
        "TRACE": str(trace),
    }
    script = os.path.relpath(SCRIPTS / "export_hf.sh", tmp_path)
    result = subprocess.run(
        ["bash", script, "params", "out", "base", "tokenizer"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    calls = [json.loads(line) for line in trace.read_text().splitlines()]
    assert any(call[0].endswith("resize_vocab.py") for call in calls)
    assert (tmp_path / "out").is_dir()
    assert not list((tmp_path / "scratch").iterdir())


SMALL_ONE_COMMAND = SCRIPTS / "olmo35-small-sft/train.sh"
C18_MANIFEST = {"files": 66278, "rows": 1060448, "epochs": {"E1": 33139, "E2": 33139}}


def run_small_one_command(tmp_path, *extra, env=None, manifest=C18_MANIFEST):
    (tmp_path / "MANIFEST.json").write_text(json.dumps(manifest))
    args = ["--stream", str(tmp_path), "--base", "gs://b/items", "--output", "gs://o/runs", "--name", "c18-text-s0"]
    args += ["--chips", "3072", "--mesh", "ici_data_parallelism=24 ici_fsdp_parallelism=4 ici_expert_parallelism=32"]
    return subprocess.run(
        ["bash", str(SMALL_ONE_COMMAND), "--dry-run", *args, *extra],
        env={**os.environ, **(env or {})},
        capture_output=True,
        text=True,
        timeout=30,
    )


def dry_run_args(stdout):
    line = next(line for line in stdout.splitlines() if line.startswith("DRY_RUN:"))
    return dict(arg.split("=", 1) for arg in line.rstrip(")").split() if "=" in arg)


@pytest.mark.parametrize(
    "extra,steps,lr,rows_trained",
    [
        ((), 11046, 1.8e-4, 11046 * 96),  # no --epochs: all of C18's two epochs, at 96 rows
        (("--epochs", "0.5", "--rows", "16", "--chips", "512"), 16569, 7.3e-5, 16569 * 16),
        (("--epochs", "1", "--rows", "32", "--chips", "1024"), 16569, 1.8e-4 * math.sqrt(32 / 96), 16569 * 32),
    ],
)
def test_small_one_command_schedule_follows_epochs_and_rows(tmp_path, extra, steps, lr, rows_trained):
    result = run_small_one_command(tmp_path, *extra)
    assert result.returncode == 0, result.stdout + result.stderr
    args = dry_run_args(result.stdout)
    assert (
        int(args["steps"])
        == int(args["learning_rate_schedule_steps"])
        == int(args["OLMO_MM_TEXT_ROWS"]) // (rows_trained // steps)
        == steps
    )
    assert int(args["OLMO_MM_TEXT_ROWS"]) == rows_trained <= C18_MANIFEST["rows"]
    assert math.isclose(float(args["learning_rate"]), lr)
    warmup, decay = float(args["warmup_steps_fraction"]), float(args["wsd_decay_steps_fraction"])
    assert int(steps * warmup) == int(steps * 0.03) and int(steps * warmup) + int(steps * decay) == steps - 1
    assert (args["lr_schedule_type"], args["wsd_decay_style"], args["learning_rate_final_fraction"]) == (
        "wsd",
        "linear",
        "0.0",
    )
    assert int(args["skip_guard_max_skips"]) == round(steps / 100)
    assert args["load_parameters_path"] == "gs://b/items" and args["base_output_directory"] == "gs://o/runs"


def test_small_one_command_makes_local_paths_absolute(tmp_path):
    # The trainer runs from /deps, so a relative path must not be read against it.
    (tmp_path / "c18").mkdir()
    (tmp_path / "c18" / "MANIFEST.json").write_text(json.dumps(C18_MANIFEST))
    args = ["--stream", "c18/", "--base", "base/items", "--output", "runs", "--name", "c18-text-s0", "--chips", "3072"]
    result = subprocess.run(
        ["bash", str(SMALL_ONE_COMMAND), "--dry-run", *args, "--mesh", "ici_expert_parallelism=32"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    dry = dry_run_args(result.stdout)
    root = os.path.realpath(tmp_path)
    assert os.path.realpath(dry["OLMO_MM_TEXT_NPZ_DIR"]) == os.path.join(root, "c18", "steps")
    assert os.path.realpath(dry["load_parameters_path"]) == os.path.join(root, "base", "items")
    assert os.path.realpath(dry["base_output_directory"]) == os.path.join(root, "runs")


@pytest.mark.parametrize(
    "extra,env,manifest,message",
    [
        (("--epochs", "3"), {}, C18_MANIFEST, "0 < epochs <= 2"),
        (("--mesh", "per_device_batch_size=1"), {}, C18_MANIFEST, "per_device_batch_size comes from"),
        ((), {"LIBTPU_INIT_ARGS": "--xla_tpu_enable_async_ragged_all_to_all=true"}, C18_MANIFEST, "must not set"),
        ((), {}, {"files": 3, "rows": 48, "epochs": {"E1": 2, "E2": 1}}, "equal epochs"),
        ((), {}, {"files": 0, "rows": 0, "epochs": {"E1": 0}}, "must be positive"),
        (("--name", "../x"), {}, C18_MANIFEST, "--name must start"),
        (("--rows", "29", "--chips", "100"), {}, C18_MANIFEST, "MaxText turns into 28 rows"),
        ((), {}, {**C18_MANIFEST, "sequence_length": 262144}, "rows of 262144 tokens"),
        (("--extra", "context_parallel_load_balance=True"), {}, C18_MANIFEST, "must stay False"),
    ],
)
def test_small_one_command_refuses_bad_settings(tmp_path, extra, env, manifest, message):
    result = run_small_one_command(tmp_path, *extra, env=env, manifest=manifest)
    assert result.returncode != 0
    assert message in result.stdout + result.stderr
    assert "DRY_RUN:" not in result.stdout


def test_small_one_command_trains_131072_token_rows(tmp_path):
    # A stream of 131,072-token rows: half the rows per step, so the same tokens per step and the same LR.
    long = {**C18_MANIFEST, "sequence_length": 131072}
    mesh = "custom_mesh_and_rule=cp-as-ep ici_data_parallelism=12 ici_fsdp_parallelism=1"
    mesh += " ici_context_parallelism=64 ici_expert_parallelism=4"
    result = run_small_one_command(tmp_path, "--mesh", mesh, "--extra", "kda_pallas_fused=false", manifest=long)
    assert result.returncode == 0, result.stdout + result.stderr
    args = dry_run_args(result.stdout)
    assert (int(args["steps"]), int(args["OLMO_MM_TEXT_ROWS"])) == (1060448 // 48, 1060448 // 48 * 48)
    assert (float(args["per_device_batch_size"]), float(args["learning_rate"])) == (48 / 3072, 1.8e-4)
    assert (args["max_target_length"], args["context_parallel_load_balance"]) == ("131072", "False")
    assert args["ici_context_parallelism"] == "64" and "x 48 rows x 131072 tokens" in result.stdout
    assert result.stdout.rstrip().endswith("kda_pallas_fused=false)")  # --extra stays last
    # At 65,536 nothing is added, and 16 long rows take the LR of 32 short ones.
    assert "max_target_length" not in dry_run_args(run_small_one_command(tmp_path).stdout)
    short = run_small_one_command(tmp_path, "--rows", "16", "--chips", "1024", manifest=long)
    assert math.isclose(float(dry_run_args(short.stdout)["learning_rate"]), 1.8e-4 * math.sqrt(32 / 96))


def test_small_one_command_v4_flags_are_optional(tmp_path):
    on = run_small_one_command(tmp_path, env={"LIBTPU_INIT_ARGS": "", "TPU_MEGACORE": ""})
    off = run_small_one_command(tmp_path, "--no-v4-flags", env={"LIBTPU_INIT_ARGS": "", "TPU_MEGACORE": ""})
    assert on.returncode == off.returncode == 0, on.stderr + off.stderr
    assert "TPU_MEGACORE MEGACORE_DENSE" in on.stdout and "xla_tpu_scoped_vmem_limit_kib" in on.stdout
    assert "libtpu     : <unset>; TPU_MEGACORE <unset>" in off.stdout


SMALL_PREPARE = "olmo35-small-sft/prepare.py"


@pytest.fixture
def prepare(monkeypatch, tmp_path):
    """prepare.py with a word-level tokenizer standing in for C18's (its hashes and special ids pinned instead)."""
    module = load_script(SMALL_PREPARE)
    words = ["[UNK]", "<|im_start|>", "<|im_end|>", "<|endoftext|>", "system", "user", "assistant", "document"]
    backend = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words + [f"w{i}" for i in range(64)])}, "[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", eos_token="<|endoftext|>")
    tokenizer.chat_template = (
        "{% for m in messages %}<|im_start|> {{ m.role }} {{ m.content }}"
        "{% if m.role == 'assistant' %} <|endoftext|>{% else %} <|im_end|>{% endif %} {% endfor %}"
        "{% if add_generation_prompt %}<|im_start|> assistant {% endif %}"
    )
    tokenizer.save_pretrained(tmp_path / "tokenizer")
    pins = {
        name: hashlib.sha256((tmp_path / "tokenizer" / name).read_bytes()).hexdigest()
        for name in module.TOKENIZER_SHA256
    }
    monkeypatch.setattr(module, "TOKENIZER_SHA256", pins)
    monkeypatch.setattr(module, "SPECIAL_IDS", {"<|im_start|>": 1})
    monkeypatch.setattr(module, "EOS_ID", 3)
    monkeypatch.setattr(module, "PAD_ID", 0)  # no pad token: the unknown token's id
    return module


def words(rng, n):
    return " ".join(f"w{rng.randrange(64)}" for _ in range(n))


def write_chats(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    datasets.Dataset.from_list(rows).to_parquet(path)


def test_prepare_packs_every_document_once_per_epoch_for_train_sh(prepare, tmp_path):
    rnd = random.Random(0)

    def chat(i):
        turns = [("user", rnd.randint(1, 50)), ("assistant", rnd.randint(1, 400))]
        return {"id": str(i), "source": "s", "messages": [{"role": r, "content": words(rnd, n)} for r, n in turns]}

    write_chats(tmp_path / "text" / "a.parquet", [chat(i) for i in range(20)])
    write_chats(tmp_path / "text" / "b.parquet", [chat(i) for i in range(20, 30)])
    replay = [{"role": "document", "content": words(rnd, 70_000)}]  # longer than a row: keeps its first 65,536
    write_chats(tmp_path / "long" / "pool-0.parquet", [{"id": "r", "source": "replay", "messages": replay}])
    write_chats(tmp_path / "long" / "stats.parquet", [{"id": "x", "n": 1}])  # no messages; the glob leaves it out
    out = tmp_path / "stream"
    args = ["--data", str(tmp_path / "text"), "--data", str(tmp_path / "long" / "pool-*.parquet")]
    args += ["--epochs", "2", "--tokenizer", str(tmp_path / "tokenizer"), "--output", str(out), "--workers", "1"]
    prepare.main(args)

    manifest = json.loads((out / "MANIFEST.json").read_text())
    assert (manifest["files"], manifest["rows"], manifest["epochs"]) == (2, 32, {"E1": 1, "E2": 1})
    counts = ("documents_per_epoch", "truncated_per_epoch", "untrained_per_epoch")
    assert [manifest[k] for k in counts] == [31, 1, 0]
    sums = dict(line.split()[::-1] for line in (out / "SHA256SUMS").read_text().splitlines())
    assert sums == {
        f"steps/step0000{k}.npz": hashlib.sha256((out / f"steps/step0000{k}.npz").read_bytes()).hexdigest()
        for k in (1, 2)
    }
    # The rendered documents, each as (tokens, labels).
    rendered = []
    for part in ("a", "b", "pool-0"):
        ids = np.fromfile(out / "render" / part / "input_ids.i32", dtype="<i4")
        mask = np.fromfile(out / "render" / part / "label_mask.u8", dtype="u1").astype(bool)
        for row in pq.read_table(out / "render" / part / "rows.parquet").to_pylist():
            span = slice(row["offset"], row["offset"] + row["length"])
            rendered.append((ids[span].tobytes(), mask[span].tobytes()))
    assert max(len(t) for t, _ in rendered) == 4 * 65_536
    first_orders = []
    for k in (1, 2):
        with np.load(out / f"steps/step0000{k}.npz") as step:
            assert list(step.files) == ["input_ids", "label_mask", "doc_lens_flat", "doc_lens_offsets"]
            ids, mask, flat, offsets = (step[f] for f in step.files)
        assert ids.shape == mask.shape == (16, 65_536) and len(offsets) == 17
        packed = []
        for r in range(16):
            pos = 0
            for n in flat[offsets[r] : offsets[r + 1]]:
                packed.append((ids[r, pos : pos + n].tobytes(), mask[r, pos : pos + n].tobytes()))
                assert not mask[r, pos]  # no loss on a document's first token
                pos += n
            assert not ids[r, pos:].any() and not mask[r, pos:].any()
        assert sorted(packed) == sorted(rendered)  # every document exactly once per epoch
        first_orders.append(packed)
    assert first_orders[0] != first_orders[1]

    # Resuming rewrites a missing step file byte for byte; a finished stream is refused.
    before = (out / "steps/step00002.npz").read_bytes()
    with pytest.raises(SystemExit, match="that stream is finished"):
        prepare.main(args)
    (out / "MANIFEST.json").unlink()
    (out / "steps/step00002.npz").unlink()
    prepare.main(args)
    assert (out / "steps/step00002.npz").read_bytes() == before

    # train.sh reads the stream: two epochs of 16 rows at 16 rows a step.
    result = run_small_one_command(out, "--rows", "16", "--chips", "16", manifest=manifest)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (dry_run_args(result.stdout)["steps"], dry_run_args(result.stdout)["OLMO_MM_TEXT_ROWS"]) == ("2", "32")


def test_prepare_row_length_drops_and_skips(prepare, tmp_path):
    def chat(i, n):
        turns = [{"role": "user", "content": "w1"}, {"role": "assistant", "content": " ".join(["w2"] * n)}]
        return {"id": str(i), "source": "s", "messages": turns}

    # 32 chats that fit a 100-token row three at a time, and three that do not fit one.
    rows = [chat(i, 20) for i in range(32)] + [chat(i, 200) for i in range(32, 35)]
    rows += [{"id": "bad", "source": "s", "messages": rows[0]["messages"][1:]}]  # opens with an assistant turn
    write_chats(tmp_path / "a" / "x.parquet", rows)
    args = ["--data", str(tmp_path / "a"), "--epochs", "1", "--tokenizer", str(tmp_path / "tokenizer")]
    args += ["--workers", "1", "--sequence-length", "100"]

    def run(name, *extra):
        prepare.main([*args, "--output", str(tmp_path / name), *extra])
        manifest = json.loads((tmp_path / name / "MANIFEST.json").read_text())
        with np.load(tmp_path / name / "steps" / "step00001.npz") as step:
            return manifest, step["input_ids"].shape, sorted(step["doc_lens_flat"].tolist())

    with pytest.raises(SystemExit, match="row 35: it opens with an assistant turn"):
        run("stop")
    manifest, shape, lengths = run("truncate", "--bad-rows", "skip")
    counts = (
        "sequence_length",
        "documents_per_epoch",
        "truncated_per_epoch",
        "dropped_per_epoch",
        "skipped_per_epoch",
    )
    assert [manifest[k] for k in counts] == [100, 35, 3, 0, 1] and manifest["rows"] == 16 and shape == (16, 100)
    short = lengths[0]
    assert short < 34 and lengths == [short] * 32 + [100] * 3
    manifest, shape, lengths = run("drop", "--bad-rows", "skip", "--over-length", "drop")
    assert [manifest[k] for k in counts] == [100, 32, 0, 3, 1] and shape == (16, 100) and lengths == [short] * 32
    assert [manifest["inputs"][0][k] for k in ("rows", "dropped", "skipped")] == [32, 3, 1]
    # train.sh trains 65,536-token rows only.
    result = run_small_one_command(tmp_path / "drop", "--rows", "16", "--chips", "16", manifest=manifest)
    assert result.returncode != 0 and "rows of 100 tokens" in result.stderr

    # A render is reused only under the settings that made it.
    (tmp_path / "drop" / "MANIFEST.json").unlink()
    with pytest.raises(SystemExit, match="was rendered with"):
        prepare.main([*args, "--output", str(tmp_path / "drop"), "--bad-rows", "skip"])


def test_prepare_split_rows_writes_the_same_stream(prepare, tmp_path):
    rnd = random.Random(1)
    rows = [
        {
            "id": None,
            "source": "s",
            "messages": [{"role": "user", "content": "w1"}, {"role": "assistant", "content": a}],
        }
        for a in (words(rnd, rnd.randint(1, 30)) for _ in range(70))
    ]
    (tmp_path / "a").mkdir()
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "a" / "x.parquet", row_group_size=10)  # 7 row groups
    assert [(name, groups, first) for name, groups, first in prepare.pieces(tmp_path / "a" / "x.parquet", 25)] == [
        ("x.rg00000-00003", [0, 1, 2], 0),
        ("x.rg00003-00006", [3, 4, 5], 30),
        ("x.rg00006-00007", [6], 60),
    ]
    args = ["--data", str(tmp_path / "a"), "--epochs", "2", "--tokenizer", str(tmp_path / "tokenizer")]
    args += ["--sequence-length", "64", "--workers", "1"]
    prepare.main([*args, "--output", str(tmp_path / "whole")])
    prepare.main([*args, "--output", str(tmp_path / "split"), "--split-rows", "25"])
    whole, split = (json.loads((tmp_path / name / "MANIFEST.json").read_text()) for name in ("whole", "split"))
    assert whole == split and whole["inputs"][0]["rows"] == 70
    assert (tmp_path / "whole" / "SHA256SUMS").read_text() == (tmp_path / "split" / "SHA256SUMS").read_text()
    ids = pq.read_table(tmp_path / "split" / "render" / "x.rg00003-00006" / "rows.parquet")["id"].to_pylist()
    assert ids == [f"x.parquet:{i}" for i in range(30, 60)]  # a row without an id is named by its place in the file


def test_prepare_labels_and_tool_conversion(prepare, tmp_path):
    prepare.init(tmp_path / "tokenizer")
    turns = [
        {"role": "system", "content": "w1"},
        {"role": "user", "content": "w2 w3"},
        {"role": "assistant", "content": "w4 w5"},
        {"role": "user", "content": "w6"},
        {"role": "assistant", "content": "w7"},
    ]
    tokens, labels, uncapped = prepare.render_one(turns)
    text = prepare.TOKENIZER.convert_ids_to_tokens(tokens.tolist())
    trained = [t for t, keep in zip(text, labels) if keep]
    assert trained == ["w4", "w5", "<|endoftext|>", "w7", "<|endoftext|>"] and uncapped == len(tokens)
    tokens, labels, _ = prepare.render_one([{"role": "document", "content": "w1 w2"}])
    assert prepare.TOKENIZER.convert_ids_to_tokens(tokens.tolist()) == ["w1", "w2", "<|endoftext|>"]
    assert labels.tolist() == [0, 1, 1]

    # prerender.py's conversion: tools into the system message, structured calls rendered; rendered rows pass as is.
    rendered = {"messages": [{"role": "assistant", "content": "", "tool_calls": ["<tool_call>x</tool_call>"]}]}
    assert prepare.template_messages(rendered) is rendered["messages"]
    tools = json.dumps([{"name": "f", "parameters": {}}])
    call = {"function": {"name": "f", "arguments": json.dumps({"x": 1, "y": "a b"})}}
    row = {
        "tools": tools,
        "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [call]}],
    }
    system, user, assistant = prepare.template_messages(row)
    assert (
        system["content"].startswith(prepare.DEFAULT_SYSTEM + "\n\n# Tools\n\n")
        and '\n{"name": "f",' in system["content"]
    )
    assert assistant["tool_calls"] == [
        "<tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n<parameter=y>\na b\n</parameter>\n</function>\n</tool_call>"
    ]
    assert user == {"role": "user", "content": "q", "reasoning_content": None, "tool_calls": None}
    # Tools as JSON text (or none) keep exactly what each row held; a struct reads keys a row lacks back as nulls.
    messages = pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))
    for tools in (pa.null(), pa.string(), pa.large_string()):
        assert not prepare.lossy_structs(pa.schema([("messages", messages), ("tools", tools)]))
    assert prepare.lossy_structs(
        pa.schema([("messages", messages), ("tools", pa.list_(pa.struct([("n", pa.int64())])))])
    )


def test_prepare_packing_is_c18s():
    # Layout hashes from C18's own packer and epoch order (pack_layout_13082f4a.py, pack_c17.py as pack_c18.py ran
    # it), on these lengths: epoch 1 in input order with seed 0, epoch 2 after Random("h269-c18-epoch2") with seed 1.
    module = load_script(SMALL_PREPARE)
    docs = [module.Doc(0, i, (i * 7919) % 30011 + 1, 0) for i in range(2000)]
    expected = {
        1: "142c090f26993845642230fbb574adeb2fc0fa386242e6239ecbfbd1482f80a3",
        2: "3462cb87d32c2d9e2636f8c0f7b524d2bba990ff3482ed040d5c103c60dabe17",
    }
    for epoch, digest in expected.items():
        order = module.epoch_order(docs, epoch, "h269-c18")
        bins = module.layout(order, seed=epoch - 1)
        assert len(bins) == 480 == module.rows_for(sum(d.length for d in docs))
        assert hashlib.sha256(json.dumps([[order[i].offset for i in b] for b in bins]).encode()).hexdigest() == digest
    # Where whole documents need more rows than 98% plus C18's 2% of growth, the epoch takes the rows best-fit needs.
    bins = module.layout([module.Doc(0, i, 40_000, 0) for i in range(1024)], seed=0)
    assert len(bins) == 1024 > module.rows_for(1024 * 40_000) * 1.02 and sorted(map(len, bins)) == [1] * 1024
    # Documents that fill whole files exactly, fewer than the 98% count: one file.
    assert len(module.layout([module.Doc(0, i, 65_536, 0) for i in range(16)], seed=0)) == 16


@pytest.mark.parametrize(
    "case,message",
    [
        ("tokenizer", "not C18's"),
        ("schema", "has no `messages` column"),
        ("names", "share a name"),
        ("few", "cannot fill"),
        ("empty", "holds no documents"),
        ("changed", "rendered from other contents"),
        ("arguments", "as JSON strings"),
        ("assistant-first", "row 0: it opens with an assistant turn"),
        ("no-assistant", "row 0: it has no assistant turn"),
        ("untrained", "trains no token"),
        ("locked", "in use by another prepare.py"),
        ("rewritten", "step00001.npz is not what these arguments write"),
    ],
)
def test_prepare_refuses_bad_inputs(prepare, tmp_path, case, message):
    chat = {
        "id": "0",
        "source": "s",
        "messages": [{"role": "user", "content": "w1"}, {"role": "assistant", "content": "w2"}],
    }
    write_chats(tmp_path / "a" / "x.parquet", [chat] * (3 if case == "few" else 20))
    if case == "empty":
        datasets.Dataset.from_list([chat]).select([]).to_parquet(tmp_path / "a" / "x.parquet")
    data = ["--data", str(tmp_path / "a")]
    if case == "schema":
        write_chats(tmp_path / "a" / "stats.parquet", [{"id": "x"}])
    if case == "arguments":
        call = {"function": {"name": "f", "arguments": {"x": 1}}}
        write_chats(
            tmp_path / "a" / "x.parquet", [{**chat, "messages": [{"role": "assistant", "tool_calls": [call]}]}]
        )
    if case in ("assistant-first", "no-assistant"):
        kept = slice(1, None) if case == "assistant-first" else slice(0, 1)
        write_chats(tmp_path / "a" / "x.parquet", [{**chat, "messages": chat["messages"][kept]}] * 20)
    if case == "untrained":  # the prompt fills the window, so truncation cuts every answer
        long = [{"role": "user", "content": " ".join(["w1"] * 65_536)}, chat["messages"][1]]
        write_chats(tmp_path / "a" / "x.parquet", [{**chat, "messages": long}] * 2)
    if case == "names":
        write_chats(tmp_path / "b" / "x.parquet", [chat])
        data += ["--data", str(tmp_path / "b")]
    if case == "tokenizer":
        (tmp_path / "tokenizer" / "chat_template.jinja").write_text("{{ messages }}")
    args = [
        *data,
        "--epochs",
        "1",
        "--tokenizer",
        str(tmp_path / "tokenizer"),
        "--output",
        str(tmp_path / "o"),
        "--workers",
        "1",
    ]
    if case in ("changed", "rewritten"):  # a render is reused only for the same input bytes; a step file is checked
        prepare.main(args)
        (tmp_path / "o" / "MANIFEST.json").unlink()
        if case == "changed":
            write_chats(tmp_path / "a" / "x.parquet", [chat] * 21)
        else:
            np.savez_compressed(tmp_path / "o" / "steps" / "step00001.npz", input_ids=np.zeros((16, 65_536), "<i4"))
    if case == "locked":
        (tmp_path / "o").mkdir()
        held = (tmp_path / "o" / ".lock").open("w")
        fcntl.flock(held, fcntl.LOCK_EX)
    with pytest.raises(SystemExit, match=message):
        prepare.main(args)
