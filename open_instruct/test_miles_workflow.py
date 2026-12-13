"""Researcher workflow ownership, source immutability and resume boundaries."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from open_instruct.miles.datasets import run_data
from open_instruct.miles.errors import InputError
from open_instruct.miles.execution import workflow


class Spec:
    def __init__(self, root, source, template=None):
        self.model = {"source": str(source), "format": "hf"}
        if template:
            self.model["hf_template"] = str(template)
        self.conversion = {"hf_output": str(root / "prepared" / "hf")}
        self.output = {"root": str(root), "export_hf": True, "hf_dir": str(root / "export")}
        self.launch = {"auto_resume": True, "max_retries": -1}
        self.data = {"tasks": [{"task": "multiplication", "train_count": 1}]}
        self.evaluation = {"mode": "shared"}
        self.judges = {"judges": {}, "rubrics": {}, "judging": {"bindings": {}}}

    def to_dict(self):
        return {key: getattr(self, key) for key in ("model", "conversion", "output", "launch", "data")}

    def plan(self):
        return self.to_dict()

    def compile(self, prepared=None):
        values = {"save": str(Path(self.output["root"]) / "checkpoints"), "seed": 17, "rollout_max_prompt_len": 2048}
        values.update(prepared or {})
        return SimpleNamespace(
            miles=values, core=SimpleNamespace(max_sequence_length=8192), plan=lambda: {"miles": values}
        )


@pytest.fixture
def spec(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text('{"model_type":"toy"}')
    (source / "model.safetensors").write_bytes(b"weight fixture")
    (source / "tokenizer.json").write_text('{"original":true}')
    (source / "tokenizer_config.json").write_text('{"chat_template":"original"}')
    (source / "chat_template.jinja").write_text("original")
    nested = source / "chat_templates"
    nested.mkdir()
    (nested / "tool.jinja").write_text("source tool template")
    return Spec(tmp_path / "run", source)


@pytest.mark.parametrize("model_auto_map", [{}, {"AutoTokenizer": ["obsolete_tokenizer.Tokenizer", None]}])
def test_template_directory_never_writes_through_source_links(spec, tmp_path, monkeypatch, model_auto_map):
    template = tmp_path / "template"
    template.mkdir()
    (template / "tokenizer_config.json").write_text('{"chat_template":"replacement"}')
    spec.model["hf_template"] = str(template)
    source = Path(spec.model["source"])
    (source / "config.json").write_text(json.dumps({"model_type": "toy", "auto_map": model_auto_map}))
    before = {str(path.relative_to(source)): path.read_bytes() for path in source.rglob("*") if path.is_file()}

    class Tokenizer:
        chat_template = "replacement template"

        def save_pretrained(self, staging):
            (staging / "tokenizer.json").write_text("replacement vocab")
            (staging / "tokenizer_config.json").write_text('{"tokenizer_class":"GPT2Tokenizer"}')
            (staging / "chat_template.jinja").write_text("replacement template")
            (staging / "chat_templates").mkdir()
            (staging / "chat_templates/tool.jinja").write_text("replacement tool template")

    monkeypatch.setattr(
        workflow.importlib,
        "import_module",
        lambda name: SimpleNamespace(load_tokenizer=lambda *args, **kwargs: Tokenizer()),
    )
    target = Path(workflow.prepare_model(spec))
    after = {str(path.relative_to(source)): path.read_bytes() for path in source.rglob("*") if path.is_file()}
    assert before == after
    assert (target / "model.safetensors").is_symlink()
    assert not (target / "tokenizer.json").is_symlink()
    assert not (target / "chat_templates").is_symlink()
    assert (target / "tokenizer.json").read_text() == "replacement vocab"
    assert workflow.prepare_model(spec) == str(target)


def test_file_template_replaces_only_prepared_copy(spec, tmp_path):
    template = tmp_path / "replacement.jinja"
    template.write_text("replacement")
    spec.model["hf_template"] = str(template)
    target = Path(workflow.prepare_model(spec))
    assert (target / "chat_template.jinja").read_text() == "replacement"
    assert (Path(spec.model["source"]) / "chat_template.jinja").read_text() == "original"


@pytest.mark.parametrize("location", ["source", "prepared"])
def test_prepared_model_reuse_rejects_metadata_changes(spec, location):
    target = Path(workflow.prepare_model(spec))
    chosen = Path(spec.model["source"]) if location == "source" else target
    (chosen / "tokenizer_config.json").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        workflow.prepare_model(spec)


def test_incomplete_model_is_not_adopted(spec):
    Path(spec.conversion["hf_output"]).mkdir(parents=True)
    with pytest.raises(InputError, match="incomplete"):
        workflow.prepare_model(spec)


def test_prepare_model_rejects_missing_local_auto_map_module(spec):
    source = Path(spec.model["source"])
    (source / "config.json").write_text(
        json.dumps(
            {
                "model_type": "olmo3moe",
                "auto_map": {
                    "AutoConfig": "configuration_olmo3moe.Olmo3MoeConfig",
                    "AutoModelForCausalLM": "modeling_olmo3moe.Olmo3MoeForCausalLM",
                },
            }
        )
    )
    (source / "configuration_olmo3moe.py").write_text("# config\n")
    with pytest.raises(InputError, match=r"modeling_olmo3moe\.py"):
        workflow.prepare_model(spec)


def test_prepare_model_accepts_present_or_remote_auto_map_modules(spec):
    source = Path(spec.model["source"])
    (source / "config.json").write_text(
        json.dumps(
            {
                "model_type": "olmo3moe",
                "auto_map": {
                    "AutoConfig": "allenai/example--configuration_olmo3moe.Olmo3MoeConfig",
                    "AutoModelForCausalLM": "modeling_olmo3moe.Olmo3MoeForCausalLM",
                },
            }
        )
    )
    (source / "modeling_olmo3moe.py").write_text("# modeling\n")
    target = Path(workflow.prepare_model(spec))
    assert (target / "modeling_olmo3moe.py").is_file()


def test_prepare_model_checks_transitive_auto_map_imports_without_executing_code(spec):
    source = Path(spec.model["source"])
    (source / "config.json").write_text(
        json.dumps({"auto_map": {"AutoModelForCausalLM": "modeling_olmo3moe.Olmo3MoeForCausalLM"}})
    )
    (source / "modeling_olmo3moe.py").write_text("from .moe_numerics import names\n")
    (source / "moe_numerics.py").write_text("from .configuration_olmo3moe import config\n")
    with pytest.raises(InputError, match=r"configuration_olmo3moe\.py"):
        workflow.prepare_model(spec)
    assert not Path(spec.conversion["hf_output"]).exists()

    (source / "configuration_olmo3moe.py").write_text(
        "raise RuntimeError('preparation must not import checkpoint code')\n"
    )
    target = Path(workflow.prepare_model(spec))
    assert (target / "configuration_olmo3moe.py").is_file()
    assert workflow.prepare_model(spec) == str(target)


def test_emo_checkpoint_requires_explicit_ignore_emo(spec):
    source = Path(spec.model["source"])
    (source / "config.json").write_text(
        json.dumps(
            {
                "model_type": "olmo3moe",
                "n_routed_experts": 256,
                "emo_min_document_expert_pool": 8,
                "emo_max_document_expert_pool": 256,
                "emo_eval_document_expert_pool": 256,
                "emo_eos_token_id": 100257,
            }
        )
    )
    with pytest.raises(InputError, match=r"model\.ignore_emo"):
        workflow.prepare_model(spec)


def test_ignore_emo_clears_prepared_config_without_mutating_source(spec, caplog):
    source = Path(spec.model["source"])
    original = {
        "model_type": "olmo3moe",
        "n_routed_experts": 256,
        "emo_min_document_expert_pool": 8,
        "emo_max_document_expert_pool": 256,
        "emo_eval_document_expert_pool": 256,
        "emo_eos_token_id": 100257,
    }
    (source / "config.json").write_text(json.dumps(original))
    spec.model["ignore_emo"] = True

    with caplog.at_level("WARNING"):
        target = Path(workflow.prepare_model(spec))

    assert json.loads((source / "config.json").read_text()) == original
    prepared = json.loads((target / "config.json").read_text())
    assert prepared["model_type"] == "olmo3moe"
    assert prepared["n_routed_experts"] == 256
    for field in workflow.EMO_FIELDS:
        assert prepared[field] is None
    marker = json.loads((target / "workflow-model.json").read_text())
    assert marker["identity"]["ignore_emo"] is True
    assert "Cleared EMo metadata" in caplog.text
    # Repeat preparation reuses the prepared directory cleanly.
    assert workflow.prepare_model(spec) == str(target)
    # Toggling ignore_emo on an existing prepared root fails identity validation.
    spec.model["ignore_emo"] = False
    with pytest.raises(InputError, match="identity changed"):
        workflow.prepare_model(spec)


@pytest.mark.parametrize(
    "config_data",
    [
        {
            "model_type": "olmo3moe",
            "n_routed_experts": 256,
            "emo_min_document_expert_pool": 8,
            "emo_max_document_expert_pool": 256,
            "emo_eval_document_expert_pool": 64,
            "emo_eos_token_id": 100257,
        },
        {
            "model_type": "olmo3moe",
            "n_routed_experts": 4,
            "emo_min_document_expert_pool": 2,
            "emo_max_document_expert_pool": 4,
        },
        {
            "model_type": "olmo3moe",
            "emo_min_document_expert_pool": 8,
            "emo_max_document_expert_pool": 32,
            "emo_eval_document_expert_pool": 32,
        },
    ],
)
def test_ignore_emo_rejects_reduced_or_omitted_eval_expert_pool(spec, config_data):
    source = Path(spec.model["source"])
    (source / "config.json").write_text(json.dumps(config_data))
    spec.model["ignore_emo"] = True
    with pytest.raises(InputError, match="emo_eval_document_expert_pool"):
        workflow.prepare_model(spec)


def test_ignore_emo_on_non_emo_checkpoint_is_noop_and_resume_compatible(spec):
    source = Path(spec.model["source"])
    raw = '{"model_type":"toy"}'
    (source / "config.json").write_text(raw)
    # Simulate an existing pre-change run created without model.ignore_emo.
    with pytest.raises(RuntimeError, match="interrupted"), workflow.run_directory(spec):
        target = Path(workflow.prepare_model(spec))
        raise RuntimeError("interrupted")
    assert (target / "config.json").read_text() == raw
    assert "ignore_emo" not in json.loads((target / "workflow-model.json").read_text())["identity"]

    # Resuming the same non-EMo run with ignore_emo=True succeeds and reuses prepared/hf.
    spec.model["ignore_emo"] = True
    with workflow.run_directory(spec) as (_, state):
        assert state["status"] == "preparing"
        assert workflow.prepare_model(spec) == str(target)
    assert (target / "config.json").read_text() == raw


def test_run_directory_exclusive_and_failure_recorded(spec):
    with pytest.raises(RuntimeError, match="deliberate"), workflow.run_directory(spec):
        with (
            pytest.raises(InputError, match="Another process.*shared-filesystem lock recovery"),
            workflow.run_directory(spec),
        ):
            pytest.fail("must not acquire the same lock twice")
        raise RuntimeError("deliberate")
    root = Path(spec.output["root"])
    state = json.loads((root / "workflow.json").read_text())
    assert state["status"] == "failed" and "deliberate" in state["error"]
    with workflow.run_directory(spec) as (_, retry):
        assert retry["status"] == "preparing"


def test_changed_run_spec_cannot_resume(spec):
    with workflow.run_directory(spec):
        pass
    spec.data["tasks"][0]["train_count"] = 2
    with pytest.raises(ValueError, match="configuration changed"), workflow.run_directory(spec):
        pytest.fail("changed spec accepted")


@pytest.mark.parametrize("completion", ("updates", "deadline", "exhausted", "empty_exhausted", "epochs"))
def test_execute_failure_then_resume_uses_checkpoint_and_same_preparation(spec, monkeypatch, completion):
    root = Path(spec.output["root"])
    preparation_calls = []
    training_calls = []

    def prepare_data(data, hf_checkpoint, output, **kwargs):
        preparation_calls.append((data.copy(), hf_checkpoint, output, kwargs))
        output.mkdir(exist_ok=True)
        (output / "train.jsonl").write_text(json.dumps({"metadata": {"verifiers": []}}) + "\n")
        (output / "verifiers.json").write_text("{}")
        return {
            "prompt_data": str(output / "train.jsonl"),
            "eval_prompt_data": [],
            "reward_config": str(output / "verifiers.json"),
            "manifest": str(output / "manifest.json"),
        }

    def train(config, *, export_hf):
        training_calls.append((dict(config.miles), export_hf))
        if len(training_calls) == 1:
            checkpoint = Path(config.miles["save"])
            checkpoint.mkdir()
            (checkpoint / "core-latest.json").write_text("{}")
            raise RuntimeError("interrupted after durable save")
        return {
            "updates": {"updates": 2},
            "epochs": {"completed_rollout_ids": [0, 1], "num_rollout": 2},
            "deadline": {"completed_rollout_ids": [0], "stopped_for_time": True},
            "exhausted": {"completed_rollout_ids": [0], "pools_exhausted": True},
            "empty_exhausted": {"completed_rollout_ids": [], "start_rollout_id": 1, "pools_exhausted": True},
        }[completion]

    monkeypatch.setattr(run_data, "prepare_data", prepare_data)
    monkeypatch.setattr(workflow, "train_config", train)
    with pytest.raises(RuntimeError, match="interrupted"):
        workflow.execute(spec)
    assert json.loads((root / "workflow.json").read_text())["status"] == "failed"
    result = workflow.execute(spec)
    assert result["status"] == "complete"
    assert preparation_calls[0] == preparation_calls[1]
    assert "load" not in training_calls[0][0]
    assert training_calls[1][0]["load"] == str(root / "checkpoints")
    assert training_calls[1][1] == spec.output["hf_dir"]
    with pytest.raises(InputError, match="already completed"):
        workflow.execute(spec)


def test_resumable_time_stop_leaves_the_run_open(spec, monkeypatch):
    root = Path(spec.output["root"])
    training_calls = []

    def prepare_data(data, hf_checkpoint, output, **kwargs):
        output.mkdir(exist_ok=True)
        (output / "train.jsonl").write_text(json.dumps({"metadata": {"verifiers": []}}) + "\n")
        (output / "verifiers.json").write_text("{}")
        return {"prompt_data": str(output / "train.jsonl"), "reward_config": str(output / "verifiers.json")}

    def train(config, *, export_hf):
        training_calls.append(dict(config.miles))
        if len(training_calls) == 1:
            checkpoint = Path(config.miles["save"])
            checkpoint.mkdir()
            (checkpoint / "core-latest.json").write_text("{}")
        return {
            "completed_rollout_ids": [0],
            "stopped_for_time": True,
            "time_stop_resumable": len(training_calls) == 1,
        }

    monkeypatch.setattr(run_data, "prepare_data", prepare_data)
    monkeypatch.setattr(workflow, "train_config", train)
    assert workflow.execute(spec)["status"] == "stopped"
    assert workflow.execute(spec)["status"] == "complete"
    assert training_calls[1]["load"] == str(root / "checkpoints")
    with pytest.raises(InputError, match="already completed"):
        workflow.execute(spec)


def test_attempts_on_one_output_root_share_a_wandb_run_id(spec, monkeypatch):
    root = Path(spec.output["root"])
    compile_spec = spec.compile
    spec.compile = lambda prepared=None: _with_wandb(compile_spec(prepared))
    run_ids = []

    def prepare_data(data, hf_checkpoint, output, **kwargs):
        output.mkdir(exist_ok=True)
        (output / "train.jsonl").write_text(json.dumps({"metadata": {"verifiers": []}}) + "\n")
        (output / "verifiers.json").write_text("{}")
        return {"prompt_data": str(output / "train.jsonl"), "reward_config": str(output / "verifiers.json")}

    def train(config, *, export_hf):
        run_ids.append(config.miles["wandb_run_id"])
        return {"completed_rollout_ids": [0], "stopped_for_time": True, "time_stop_resumable": len(run_ids) == 1}

    monkeypatch.setattr(run_data, "prepare_data", prepare_data)
    monkeypatch.setattr(workflow, "train_config", train)
    workflow.execute(spec)
    workflow.execute(spec)
    assert run_ids[0] == run_ids[1] == (root / "wandb_run_id").read_text().strip()


def _with_wandb(config):
    config.miles.update(use_wandb=True, wandb_project="p")
    return config


@pytest.mark.parametrize("verifier", ["general-quality", "custom-quality"])
def test_execute_rechecks_missing_judges_before_training_on_resume(spec, tmp_path, monkeypatch, verifier):
    prompt = tmp_path / "train.jsonl"
    prompt.write_text(json.dumps({"metadata": {"verifiers": [{"name": verifier, "target": ""}]}}) + "\n")
    registry = tmp_path / "verifiers.json"
    registry.write_text(
        json.dumps({verifier: {"factory": "open_instruct.miles.rewards.judge_registry.NamedJudgeVerifier"}})
    )

    def prepared(*args, **kwargs):
        assert kwargs["registry_overrides"] == {}
        return {"prompt_data": str(prompt), "reward_config": str(registry)}

    monkeypatch.setattr(run_data, "prepare_data", prepared)
    monkeypatch.setattr(workflow, "train_config", lambda *args, **kwargs: pytest.fail("training must not start"))
    for _ in range(2):
        with pytest.raises(InputError, match=f"Missing named judge binding.*{verifier}") as error:
            workflow.execute(spec)
        assert f'[judging.bindings."{verifier}"]' in str(error.value)
        state = json.loads((Path(spec.output["root"]) / "workflow.json").read_text())
        assert state["status"] == "failed"
        assert "training_started_unix" not in state


def test_auto_resume_false_blocks_retry(spec):
    spec.launch["auto_resume"] = False
    with workflow.run_directory(spec):
        pass
    with pytest.raises(InputError, match="auto_resume is false"), workflow.run_directory(spec):
        pytest.fail("retry accepted")


def test_template_directory_removes_stale_standalone_template(spec, tmp_path, monkeypatch):
    template = tmp_path / "template"
    template.mkdir()
    (template / "tokenizer_config.json").write_text('{"chat_template":"replacement"}')
    spec.model["hf_template"] = str(template)

    class Tokenizer:
        chat_template = "replacement template"

        def save_pretrained(self, staging):
            (staging / "tokenizer_config.json").write_text('{"chat_template":"replacement"}')

    monkeypatch.setattr(
        workflow.importlib,
        "import_module",
        lambda name: SimpleNamespace(load_tokenizer=lambda *args, **kwargs: Tokenizer()),
    )
    target = Path(workflow.prepare_model(spec))
    assert not (target / "chat_template.jinja").exists()
    assert not (target / "chat_templates").exists()
    assert (Path(spec.model["source"]) / "chat_template.jinja").read_text() == "original"


def test_nested_model_destination_cannot_write_source(spec):
    spec.conversion["hf_output"] = str(Path(spec.model["source"]) / "prepared")
    with pytest.raises(ValueError, match="read-only source"):
        workflow.prepare_model(spec)
    assert not list(Path(spec.model["source"]).glob(".*preparing*"))


def test_execute_uses_real_immutable_data_under_separate_prepared_directory(spec, monkeypatch):
    class Tokenizer:
        chat_template = "template"

        def apply_chat_template(self, messages, **kwargs):
            return messages[-1]["content"] + "|assistant:"

        def encode(self, text, **kwargs):
            return list(text.encode())

    monkeypatch.setattr(run_data, "_tokenizer", lambda path: Tokenizer())
    calls = []

    def train(config, **kwargs):
        data_path = Path(config.miles["prompt_data"])
        assert data_path == Path(spec.output["root"]) / "prepared/data/train.jsonl"
        calls.append(data_path.read_bytes())
        if len(calls) == 1:
            raise RuntimeError("failure before checkpoint")
        return None

    monkeypatch.setattr(workflow, "train_config", train)
    with pytest.raises(RuntimeError, match="before checkpoint"):
        workflow.execute(spec)
    assert workflow.execute(spec)["status"] == "complete"
    assert calls[0] == calls[1]


def test_native_converter_uses_saved_geometry_without_forward_claim(spec, tmp_path, monkeypatch):
    saved = {"model": {"width": 1024}, "dataset": {"tokenizer": {"identifier": "fixture"}}}
    calls = []

    def convert(source, target, model, tokenizer, **kwargs):
        calls.append((source, target, model.copy(), tokenizer.copy(), kwargs))
        model["width"] = 1
        tokenizer["identifier"] = "changed"

    modules = {
        "olmo_core.nn.hf.convert_checkpoint": SimpleNamespace(
            load_config=lambda path: saved, convert_checkpoint_to_hf=convert
        ),
        "olmo_core.config": SimpleNamespace(DType=lambda name: name),
        "torch": SimpleNamespace(device=lambda name: name),
    }
    monkeypatch.setattr(workflow.importlib, "import_module", modules.__getitem__)
    target = tmp_path / "native-export"
    workflow._convert_native(spec, target)
    assert saved["model"]["width"] == 1024
    assert saved["dataset"]["tokenizer"]["identifier"] == "fixture"
    assert calls[0][-1]["dtype"] == "bfloat16"
    assert calls[0][-1]["device"] == "cpu"
    assert calls[0][-1]["validate"] is False


def test_attempt_ledger_counts_every_start(spec):
    for expected in range(3):
        with workflow.run_directory(spec) as (root, state):
            assert state["attempt"] == expected
        ledger = json.loads((Path(root) / "attempts.json").read_text())
        assert [entry["attempt"] for entry in ledger] == list(range(expected + 1))
        assert all(entry["started_unix"] > 0 for entry in ledger)


def test_max_retries_stops_a_run_that_keeps_restarting(spec):
    """Beaker restarts a preempted task without limit; this is the only thing that counts."""
    spec.launch["max_retries"] = 2
    for _ in range(3):
        with workflow.run_directory(spec):
            pass
    with pytest.raises(InputError, match="max_retries=2 after 3 starts"), workflow.run_directory(spec):
        pytest.fail("a fourth start must be refused")


def test_max_retries_zero_allows_the_first_start_and_no_retry(spec):
    spec.launch["max_retries"] = 0
    with workflow.run_directory(spec):
        pass
    with pytest.raises(InputError, match="max_retries=0 after 1 starts"), workflow.run_directory(spec):
        pytest.fail("a retry must be refused when none are allowed")


def test_the_default_cap_never_refuses_a_restart(spec):
    assert spec.launch["max_retries"] == -1
    for _ in range(5):
        with workflow.run_directory(spec):
            pass
    assert len(json.loads((Path(spec.output["root"]) / "attempts.json").read_text())) == 5


def test_raising_the_cap_lets_a_stopped_run_continue(spec):
    spec.launch["max_retries"] = 0
    with workflow.run_directory(spec):
        pass
    with pytest.raises(InputError, match="max_retries"), workflow.run_directory(spec):
        pytest.fail("refused as configured")
    spec.launch["max_retries"] = 3
    with workflow.run_directory(spec) as (_, state):
        assert state["attempt"] == 1


def test_a_run_recorded_before_the_cap_existed_still_resumes(spec):
    """Older runs recorded no max_retries; adding the field must not block their resume."""
    with workflow.run_directory(spec):
        pass
    root = Path(spec.output["root"])
    recorded = json.loads((root / "run-spec.json").read_text())
    recorded["launch"].pop("max_retries")
    (root / "run-spec.json").write_text(json.dumps(recorded))
    previous = json.loads((root / "workflow.json").read_text())
    previous["spec_sha256"] = workflow.fingerprint(recorded)
    assert workflow.recovery_configuration_matches(root, previous, spec.to_dict())
