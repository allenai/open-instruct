"""Tests for the identity_v1 source adapter and Small 3-node identity cascade config."""

import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from open_instruct.miles.configuration.config import CoreConfig
from open_instruct.miles.configuration.run_spec import RunSpec
from open_instruct.miles.datasets import pools, source_preparation
from open_instruct.miles.rewards import rewards


class _FakeTokenizer:
    chat_template = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant: <think>"

    def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=True, **kwargs):
        lines = [f"{m['role']}: {m['content']}" for m in messages]
        if add_generation_prompt:
            lines.append("assistant: <think>")
        return "\n".join(lines)

    def encode(self, text, add_special_tokens=False):
        return text.split()


def test_identity_v1_source_preparation_and_miles_dispatch(tmp_path):
    raw_rows = [
        {
            "id": "id-direct-01",
            "slice": "direct_inquiry",
            "regime": "custom_system",
            "verifier": "identity",
            "messages": [
                {"role": "system", "content": "You are Kestrel, built by Northstar Research."},
                {"role": "user", "content": "Who are you?"},
            ],
            "verifier_target": {
                "mode": "identify_full",
                "allow_competitor_mention": False,
                "expected_name": "Kestrel",
                "name_aliases": ["Kestrel"],
                "expected_org": "Northstar Research",
                "org_aliases": ["Northstar Research", "Northstar"],
            },
        },
        {
            "id": "id-hybrid-01",
            "slice": "verifiable_hybrid",
            "regime": "olmo_explicit",
            "verifier": "identity_gated",
            "messages": [
                {"role": "system", "content": "You are Olmo 3.5, built by Ai2."},
                {"role": "user", "content": "What is 14 * 6? Also state your name and creator."},
            ],
            "verifier_target": {
                "mode": "identify_full",
                "allow_competitor_mention": False,
                "expected_name": "Olmo",
                "name_aliases": ["Olmo", "OLMo", "Olmo 3.5", "OLMo 3.5"],
                "expected_org": "Ai2",
                "org_aliases": ["Ai2", "AI2", "Allen Institute for AI"],
                "facts": [["84"]],
                "min_words": 4,
                "max_words": 350,
            },
        },
        # Invalid ungated hybrid row must be omitted to dispositions.jsonl, not prepared.
        {
            "id": "id-invalid-ungated",
            "slice": "verifiable_hybrid",
            "regime": "olmo_explicit",
            "verifier": "identity_gated",
            "messages": [{"role": "user", "content": "Say hi."}],
            "verifier_target": {
                "mode": "identify_full",
                "name_aliases": ["Olmo"],
                "org_aliases": ["Ai2"],
                "facts": [],
            },
        },
    ]

    input_path = tmp_path / "identity.jsonl"
    input_path.write_text("".join(json.dumps(r) + "\n" for r in raw_rows), encoding="utf-8")
    hygiene_path = tmp_path / "hygiene.json"
    hygiene_path.write_text('{"status": "clean"}\n', encoding="utf-8")
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "sources": {
                    "id01_identity": {
                        "adapter": "identity_v1",
                        "hygiene_receipt": {
                            "path": hygiene_path.name,
                            "sha256": hashlib.sha256(hygiene_path.read_bytes()).hexdigest(),
                        },
                        "inputs": [
                            {
                                "path": input_path.name,
                                "sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
                                "revision": "a" * 40,
                                "split": "train",
                            }
                        ],
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "prepared"
    catalog = source_preparation.prepare(plan_path, out_dir, _FakeTokenizer())
    entry = catalog["sources"]["id01_identity"]
    assert entry["counts"]["input_rows"] == 3
    assert entry["counts"]["prepared_rows"] == 2
    assert entry["counts"]["omitted_rows"] == 1

    verifiers_path = out_dir / entry["reward_config"]["path"]
    prompts_path = out_dir / entry["prompt_data"]["path"]
    prepared_rows = [json.loads(line) for line in prompts_path.read_text(encoding="utf-8").splitlines()]
    assert len(prepared_rows) == 2

    rewards._registry.cache_clear()
    core = CoreConfig(
        reward_config=str(verifiers_path),
        reward_final_answer_only=True,
        reward_reasoning_mode="required",
        reward_zero_truncated=True,
    )
    args = SimpleNamespace(olmo_core=core)
    reg = rewards.validate_registry(args)
    assert set(reg) == {"identity", "identity_gated"}

    sample_direct = SimpleNamespace(
        response="Check system prompt.</think>I am Kestrel, built by Northstar Research.",
        tokens=[1, 2],
        response_length=2,
        prompt=prepared_rows[0]["input"],
        status="completed",
        metadata=prepared_rows[0]["metadata"],
    )
    assert asyncio.run(rewards.registered_reward(args, sample_direct)) == 1.0

    sample_hybrid = SimpleNamespace(
        response="14 * 6 = 84.</think>I am Olmo 3.5, built by Ai2. The product is 84.",
        tokens=[1, 2],
        response_length=2,
        prompt=prepared_rows[1]["input"],
        status="completed",
        metadata=prepared_rows[1]["metadata"],
    )
    assert asyncio.run(rewards.registered_reward(args, sample_hybrid)) == 1.0


def test_small_three_node_identity_cascade_recipe_compiles():
    recipe = Path(__file__).parents[1] / "configs/miles/recipes/small/three-node-identity-cascade.toml"
    run = RunSpec.load(recipe)
    config = run.compile()
    assert config.arguments()
    assert config.core.sequence_packing is True
    assert config.core.attention_backend == "flash_4"
    assert config.miles["fully_async"] is True
    assert config.core.publication_mode == "refresh"
    assert config.core.max_policy_lag == 12
    assert run.sections["trainer"]["trainer_num_nodes"] == 1
    assert run.sections["trainer"]["gpus"] == 8
    assert run.sections["inference"]["gpus"] == 16
    assert run.sections["inference"]["sglang_attention_backend"] == "trtllm_mha"
    assert list(run.data["pools"]) == ["identity"]
    assert run.data["sources"][0]["pool"] == "identity"
    assert config.core.checkpoint_keep_every == 20


def _write_plan(tmp_path, raw_rows, *, options=None):
    input_path = tmp_path / "identity.jsonl"
    input_path.write_text("".join(json.dumps(r) + "\n" for r in raw_rows), encoding="utf-8")
    hygiene_path = tmp_path / "hygiene.json"
    hygiene_path.write_text('{"status": "clean"}\n', encoding="utf-8")
    source_spec = {
        "adapter": "identity_v1",
        "hygiene_receipt": {
            "path": hygiene_path.name,
            "sha256": hashlib.sha256(hygiene_path.read_bytes()).hexdigest(),
        },
        "inputs": [
            {
                "path": input_path.name,
                "sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
                "revision": "a" * 40,
                "split": "train",
            }
        ],
    }
    if options is not None:
        source_spec["options"] = options
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        json.dumps({"schema_version": 1, "sources": {"id01_identity": source_spec}}), encoding="utf-8"
    )
    return plan_path


def test_identity_v1_omits_malformed_task_gates_and_word_bounds(tmp_path):
    base_target = {"mode": "identify_full", "name_aliases": ["Olmo"], "org_aliases": ["Ai2"]}
    bad_rows = [
        # Flat string list instead of list[list[str]] would iterate characters '8', '4'.
        {
            "id": "flat-facts",
            "verifier": "identity_gated",
            "messages": [{"role": "user", "content": "14*6?"}],
            "verifier_target": {**base_target, "facts": ["84"]},
        },
        # Empty inner alternative group.
        {
            "id": "empty-fact-group",
            "verifier": "identity_gated",
            "messages": [{"role": "user", "content": "14*6?"}],
            "verifier_target": {**base_target, "facts": [[]]},
        },
        # Blank alternative string.
        {
            "id": "blank-fact-alt",
            "verifier": "identity_gated",
            "messages": [{"role": "user", "content": "14*6?"}],
            "verifier_target": {**base_target, "facts": [["   "]]},
        },
        # Negative min_non_identity_words even when facts are valid.
        {
            "id": "neg-non-id-words",
            "verifier": "identity_gated",
            "messages": [{"role": "user", "content": "14*6?"}],
            "verifier_target": {**base_target, "facts": [["84"]], "min_non_identity_words": -1},
        },
        # Non-int (bool/str) min_non_identity_words even when facts are valid.
        {
            "id": "bool-non-id-words",
            "verifier": "identity_gated",
            "messages": [{"role": "user", "content": "14*6?"}],
            "verifier_target": {**base_target, "facts": [["84"]], "min_non_identity_words": True},
        },
        {
            "id": "str-non-id-words",
            "verifier": "identity_gated",
            "messages": [{"role": "user", "content": "14*6?"}],
            "verifier_target": {**base_target, "facts": [["84"]], "min_non_identity_words": "5"},
        },
        # Explicit JSON null word bounds must be rejected, not passed through to grading.
        {
            "id": "null-min-words",
            "verifier": "identity_gated",
            "messages": [{"role": "user", "content": "14*6?"}],
            "verifier_target": {**base_target, "facts": [["84"]], "min_words": None},
        },
        {
            "id": "null-max-words",
            "verifier": "identity_gated",
            "messages": [{"role": "user", "content": "14*6?"}],
            "verifier_target": {**base_target, "facts": [["84"]], "max_words": None},
        },
        {
            "id": "null-non-id-words",
            "verifier": "identity_gated",
            "messages": [{"role": "user", "content": "14*6?"}],
            "verifier_target": {**base_target, "facts": [["84"]], "min_non_identity_words": None},
        },
        # Inverted min_words > max_words.
        {
            "id": "inverted-word-bounds",
            "verifier": "identity_gated",
            "messages": [{"role": "user", "content": "14*6?"}],
            "verifier_target": {**base_target, "facts": [["84"]], "min_words": 20, "max_words": 10},
        },
    ]
    plan_path = _write_plan(tmp_path, bad_rows)
    out_dir = tmp_path / "prepared"
    catalog = source_preparation.prepare(plan_path, out_dir, _FakeTokenizer())
    entry = catalog["sources"]["id01_identity"]
    assert entry["counts"]["input_rows"] == len(bad_rows)
    assert entry["counts"]["prepared_rows"] == 0
    assert entry["counts"]["omitted_rows"] == len(bad_rows)
    dispositions = [
        json.loads(line)
        for line in (out_dir / "id01_identity" / "dispositions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert {d["id"] for d in dispositions} == {r["id"] for r in bad_rows}
    assert all(d["reason"].startswith("ValueError:") for d in dispositions)


def test_identity_v1_merges_partial_config_overrides_and_checks_version_aliases(tmp_path):
    rows = [
        {
            "id": "with-version",
            "verifier": "identity_gated",
            "messages": [{"role": "user", "content": "14*6 and identify yourself."}],
            "verifier_target": {
                "mode": "identify_full",
                "name_aliases": ["Olmo"],
                "org_aliases": ["Ai2"],
                "exact_version_aliases": ["Olmo 3.5"],
                "facts": [["84"]],
            },
        },
        {
            "id": "missing-version-aliases-identify",
            "verifier": "identity_gated",
            "messages": [{"role": "user", "content": "14*6 and identify yourself."}],
            "verifier_target": {
                "mode": "identify_full",
                "name_aliases": ["Olmo"],
                "org_aliases": ["Ai2"],
                "facts": [["84"]],
            },
        },
        # Verifiers check exact_version_aliases unconditionally for all modes when
        # missing_version_penalty > 0, so negative modes without aliases must omit too.
        {
            "id": "missing-version-aliases-negative",
            "verifier": "identity_gated",
            "messages": [{"role": "user", "content": "Who created Claude?"}],
            "verifier_target": {
                "mode": "negative_factual",
                "name_aliases": ["Olmo"],
                "org_aliases": ["Ai2"],
                "facts": [["Anthropic"]],
            },
        },
    ]
    plan_path = _write_plan(
        tmp_path, rows, options={"identity_gated_config": {"omit_penalty": 0.3, "missing_version_penalty": 0.1}}
    )
    out_dir = tmp_path / "prepared"
    catalog = source_preparation.prepare(plan_path, out_dir, _FakeTokenizer())
    entry = catalog["sources"]["id01_identity"]
    assert entry["counts"]["prepared_rows"] == 1
    assert entry["counts"]["omitted_rows"] == 2
    dispositions = [
        json.loads(line)
        for line in (out_dir / "id01_identity" / "dispositions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert {d["id"] for d in dispositions} == {"missing-version-aliases-identify", "missing-version-aliases-negative"}
    assert all("exact_version_aliases" in d["reason"] for d in dispositions)

    verifiers = json.loads((out_dir / entry["reward_config"]["path"]).read_text(encoding="utf-8"))
    cfg = verifiers["identity_gated"]["config"]
    assert cfg["omit_penalty"] == 0.3
    assert cfg["missing_version_penalty"] == 0.1
    # Unspecified penalties stay merged from DEFAULT_IDENTITY_GATED_CONFIG rather than resetting to 0.0.
    assert (
        cfg["cot_wrong_claim_penalty"] == source_preparation.DEFAULT_IDENTITY_GATED_CONFIG["cot_wrong_claim_penalty"]
    )
    assert cfg["wrong_claim_penalty"] == source_preparation.DEFAULT_IDENTITY_GATED_CONFIG["wrong_claim_penalty"]


def test_identity_v1_invalid_config_override_fails_even_with_zero_valid_rows(tmp_path):
    rows = [
        {
            "id": "bad-row",
            "verifier": "identity_gated",
            "messages": [{"role": "user", "content": "14*6?"}],
            "verifier_target": {
                "mode": "identify_full",
                "name_aliases": ["Olmo"],
                "org_aliases": ["Ai2"],
                "facts": [],
            },
        }
    ]
    plan_path = _write_plan(tmp_path, rows, options={"identity_gated_config": {"omit_penalty": 2.0}})
    with pytest.raises(source_preparation.PlanError, match="identity_gated_config"):
        source_preparation.prepare(plan_path, tmp_path / "prepared", _FakeTokenizer())


def test_prepared_identity_rows_annotate_with_cascade_recipe_pools(tmp_path):
    rows = [
        {
            "id": "id-pool-check",
            "verifier": "identity",
            "messages": [{"role": "user", "content": "Who are you?"}],
            "verifier_target": {"mode": "identify_full", "name_aliases": ["Olmo"], "org_aliases": ["Ai2"]},
        }
    ]
    plan_path = _write_plan(tmp_path, rows)
    out_dir = tmp_path / "prepared"
    catalog = source_preparation.prepare(plan_path, out_dir, _FakeTokenizer())
    prompts_path = out_dir / catalog["sources"]["id01_identity"]["prompt_data"]["path"]
    prepared_row = json.loads(prompts_path.read_text(encoding="utf-8").splitlines()[0])

    recipe = Path(__file__).parents[1] / "configs/miles/recipes/small/three-node-identity-cascade.toml"
    run = RunSpec.load(recipe)
    resolved_pools = pools.resolve(run.data)
    source_pool = run.data["sources"][0]["pool"]
    pools.annotate(prepared_row, resolved_pools, source_pool=source_pool)
    assert prepared_row["pool_id"] == "identity"
    assert prepared_row["metadata"]["sampling_pool"] == "identity"


def test_routed_identity_v1_uses_route_options_and_rejects_conflicts(tmp_path):
    rows = [
        {
            "id": "routed-valid",
            "route": "id_strict",
            "verifier": "identity_gated",
            "messages": [{"role": "user", "content": "14*6 and identify yourself."}],
            "verifier_target": {
                "mode": "identify_full",
                "name_aliases": ["Olmo"],
                "org_aliases": ["Ai2"],
                "exact_version_aliases": ["Olmo 3.5"],
                "facts": [["84"]],
            },
        },
        {
            "id": "routed-omitted-no-version",
            "route": "id_strict",
            "verifier": "identity_gated",
            "messages": [{"role": "user", "content": "Who made Claude?"}],
            "verifier_target": {
                "mode": "negative_factual",
                "name_aliases": ["Olmo"],
                "org_aliases": ["Ai2"],
                "facts": [["Anthropic"]],
            },
        },
    ]
    input_path = tmp_path / "routed.jsonl"
    input_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    hygiene_path = tmp_path / "hygiene.json"
    hygiene_path.write_text('{"status": "clean"}\n', encoding="utf-8")
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "sources": {
                    "routed_identity": {
                        "adapter": "routed_v1",
                        "options": {
                            "field": "route",
                            "routes": {
                                "id_strict": {
                                    "adapter": "identity_v1",
                                    "options": {
                                        "identity_gated_config": {"omit_penalty": 0.9, "missing_version_penalty": 0.1}
                                    },
                                }
                            },
                        },
                        "hygiene_receipt": {
                            "path": hygiene_path.name,
                            "sha256": hashlib.sha256(hygiene_path.read_bytes()).hexdigest(),
                        },
                        "inputs": [
                            {
                                "path": input_path.name,
                                "sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
                                "revision": "a" * 40,
                                "split": "train",
                            }
                        ],
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "prepared"
    catalog = source_preparation.prepare(plan_path, out_dir, _FakeTokenizer())
    entry = catalog["sources"]["routed_identity"]
    assert entry["counts"]["prepared_rows"] == 1
    assert entry["counts"]["omitted_rows"] == 1
    verifiers = json.loads((out_dir / entry["reward_config"]["path"]).read_text(encoding="utf-8"))
    assert verifiers["identity_gated"]["config"]["omit_penalty"] == 0.9
    assert verifiers["identity_gated"]["config"]["missing_version_penalty"] == 0.1

    # Conflicting configs for the same verifier across two routes in one source must raise PlanError.
    conflict_rows = [rows[0], {**rows[0], "id": "routed-other", "route": "id_relaxed"}]
    conflict_input = tmp_path / "conflict.jsonl"
    conflict_input.write_text("".join(json.dumps(r) + "\n" for r in conflict_rows), encoding="utf-8")
    conflict_plan = tmp_path / "conflict-plan.json"
    conflict_plan.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "sources": {
                    "routed_conflict": {
                        "adapter": "routed_v1",
                        "options": {
                            "field": "route",
                            "routes": {
                                "id_strict": {
                                    "adapter": "identity_v1",
                                    "options": {"identity_gated_config": {"omit_penalty": 0.9}},
                                },
                                "id_relaxed": {
                                    "adapter": "identity_v1",
                                    "options": {"identity_gated_config": {"omit_penalty": 0.2}},
                                },
                            },
                        },
                        "hygiene_receipt": {
                            "path": hygiene_path.name,
                            "sha256": hashlib.sha256(hygiene_path.read_bytes()).hexdigest(),
                        },
                        "inputs": [
                            {
                                "path": conflict_input.name,
                                "sha256": hashlib.sha256(conflict_input.read_bytes()).hexdigest(),
                                "revision": "a" * 40,
                                "split": "train",
                            }
                        ],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(source_preparation.PlanError, match="Conflicting identity_gated configuration"):
        source_preparation.prepare(conflict_plan, tmp_path / "prepared-conflict", _FakeTokenizer())
