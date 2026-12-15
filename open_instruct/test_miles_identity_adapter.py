"""Tests for the identity_v1 source adapter and Small 3-node identity cascade config."""

import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from open_instruct.miles.configuration.config import CoreConfig
from open_instruct.miles.configuration.run_spec import RunSpec
from open_instruct.miles.datasets import source_preparation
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
    assert list(run.sections["data"]["pools"]) == ["identity"]
