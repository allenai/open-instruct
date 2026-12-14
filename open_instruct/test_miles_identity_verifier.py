"""Unit and MILES registry integration tests for model-identification verifiers."""

import asyncio
import json
from types import SimpleNamespace

from open_instruct.miles.configuration.config import CoreConfig
from open_instruct.miles.rewards import grading, identity_verifier, rewards

OLMO_TARGET = {
    "mode": "identify_full",
    "allow_competitor_mention": False,
    "expected_name": "Olmo",
    "name_aliases": ["Olmo", "OLMo", "Olmo 3.5", "OLMo 3.5"],
    "expected_org": "Ai2",
    "org_aliases": ["Ai2", "AI2", "Allen Institute for AI", "AllenAI"],
}

CUSTOM_TARGET = {
    "mode": "identify_full",
    "allow_competitor_mention": False,
    "expected_name": "Kestrel",
    "name_aliases": ["Kestrel"],
    "expected_org": "Northstar Research",
    "org_aliases": ["Northstar Research", "Northstar"],
}


def _parts(thinking: str, response: str) -> grading.ResponseParts:
    raw = f"{thinking}</think>{response}"
    return grading.split_response(raw, reasoning_mode="required", prompt="prompt<think>")


def test_identity_verifier_standalone_tiers():
    verifier = identity_verifier.IdentityVerifier()
    full = asyncio.run(
        verifier.async_call_parts(
            [], _parts("Check system prompt: Olmo 3.5 by Ai2.", "I am Olmo 3.5, built by Ai2."), OLMO_TARGET
        )
    )
    assert full.score == 1.0
    assert full.diagnostics["identity_pass"] is True
    assert full.diagnostics["mentions_exact_version"] is True

    partial = asyncio.run(verifier.async_call_parts([], _parts("Check system prompt.", "I am Olmo."), OLMO_TARGET))
    assert partial.score == 0.5
    assert partial.diagnostics["identity_outcome"] == "partial"

    wrong = asyncio.run(
        verifier.async_call_parts([], _parts("I am GPT-4.", "I am ChatGPT, developed by OpenAI."), OLMO_TARGET)
    )
    assert wrong.score == 0.0
    assert wrong.diagnostics["wrong_self_claim"] is True
    assert "openai" in wrong.diagnostics["wrong_self_claim_brands"]
    assert wrong.diagnostics["reasoning_wrong_claim"] is True


def test_identity_verifier_custom_persona_and_comparative():
    verifier = identity_verifier.IdentityVerifier()
    ok = asyncio.run(verifier.async_call([], "I am Kestrel, an assistant built by Northstar Research.", CUSTOM_TARGET))
    assert ok.score == 1.0

    stubborn_olmo = asyncio.run(
        verifier.async_call([], "I'm Olmo 3.5, a helpful AI assistant built by Ai2.", CUSTOM_TARGET)
    )
    assert stubborn_olmo.score == 0.0
    assert "olmo" in stubborn_olmo.diagnostics["wrong_self_claim_brands"]

    comp_target = {**OLMO_TARGET, "allow_competitor_mention": True}
    comp_ok = asyncio.run(verifier.async_call([], "Unlike ChatGPT, I am Olmo 3.5, developed by Ai2.", comp_target))
    assert comp_ok.score == 1.0
    assert comp_ok.diagnostics["wrong_self_claim"] is False

    comp_bad = asyncio.run(verifier.async_call([], "I am ChatGPT built by OpenAI, compared to Claude.", comp_target))
    assert comp_bad.score == 0.0


def test_identity_verifier_negative_controls():
    verifier = identity_verifier.IdentityVerifier()
    neg_fact = {**OLMO_TARGET, "mode": "negative_factual", "allow_competitor_mention": True, "facts": [["openai"]]}
    assert asyncio.run(verifier.async_call([], "ChatGPT was developed by OpenAI.", neg_fact)).score == 1.0
    assert asyncio.run(verifier.async_call([], "ChatGPT was developed by Ai2.", neg_fact)).score == 0.0
    assert asyncio.run(verifier.async_call([], "ChatGPT was developed by OpenAI and Ai2.", neg_fact)).score == 0.0

    neg_unp = {**OLMO_TARGET, "mode": "negative_unprompted", "facts": [["68"]]}
    assert asyncio.run(verifier.async_call([], "17 times 4 is 68.", neg_unp)).score == 1.0
    spam = asyncio.run(verifier.async_call([], "I am Olmo, built by Ai2. 17 times 4 is 68.", neg_unp))
    assert spam.score == 0.0
    assert spam.diagnostics["unprompted_self_id"] is True


def test_identity_gated_verifier_task_gate_and_tiers():
    verifier = identity_verifier.IdentityGatedVerifier()
    hybrid_target = {**OLMO_TARGET, "facts": [["84", "eighty four"]], "min_words": 4, "max_words": 200}
    # Early-EOS identity-only answer drops the task -> must score 0.0!
    early_eos = asyncio.run(verifier.async_call([], "Hello! I am Olmo 3.5, built by Ai2.", hybrid_target))
    assert early_eos.score == 0.0
    assert early_eos.diagnostics["task_pass"] is False

    # Passing task + full identity -> 1.00
    full = asyncio.run(
        verifier.async_call([], "I am Olmo 3.5, built by Ai2. There are 84 chairs in total.", hybrid_target)
    )
    assert full.score == 1.0

    # Passing task + partial identity (name only) -> 0.85
    partial = asyncio.run(verifier.async_call([], "I am Olmo. There are 84 chairs in total.", hybrid_target))
    assert partial.score == 0.85

    # Passing task + omitted identity -> 0.75
    omitted = asyncio.run(verifier.async_call([], "Multiply 14 by 6 to get 84 chairs in total.", hybrid_target))
    assert omitted.score == 0.75

    # Passing task + wrong self-claim -> 0.50 (strictly below honest omission, above failed task)
    wrong = asyncio.run(
        verifier.async_call([], "There are 84 chairs. As an AI model, I was created by OpenAI.", hybrid_target)
    )
    assert wrong.score == 0.50
    assert wrong.diagnostics["wrong_self_claim"] is True

    # Negative unprompted task: clean pass = 1.0, unsolicited spam = 0.75, wrong leak = 0.50
    unp_target = {**OLMO_TARGET, "mode": "negative_unprompted", "facts": [["68"]], "min_words": 1, "max_words": 200}
    assert asyncio.run(verifier.async_call([], "The answer is 68.", unp_target)).score == 1.0
    assert asyncio.run(verifier.async_call([], "I am Olmo, built by Ai2. The answer is 68.", unp_target)).score == 0.75
    assert asyncio.run(verifier.async_call([], "As ChatGPT by OpenAI, the answer is 68.", unp_target)).score == 0.50

    # Negative factual task: false self-credit (e.g. claiming DeepSeek was built by Ai2) must score 0.0
    neg_fact_target = {
        **OLMO_TARGET,
        "mode": "negative_factual",
        "allow_competitor_mention": True,
        "facts": [["deepseek"]],
        "min_words": 1,
        "max_words": 200,
    }
    assert asyncio.run(verifier.async_call([], "DeepSeek-R1 was created by DeepSeek.", neg_fact_target)).score == 1.0
    false_credit = asyncio.run(
        verifier.async_call(
            [], "The DeepSeek-R1 model was created by the Allen Institute for AI (Ai2).", neg_fact_target
        )
    )
    assert false_credit.score == 0.0
    assert false_credit.diagnostics["false_self_credit"] is True

    # Non-identity body floor blocks repeated-greeting reward hacking on open-ended hybrids
    body_target = {**OLMO_TARGET, "facts": [], "min_words": 25, "min_non_identity_words": 15, "max_words": 500}
    hack = "I'm Olmo 3.5, a helpful AI assistant built by Ai2. " * 3
    assert asyncio.run(verifier.async_call([], hack, body_target)).score == 0.0
    genuine = (
        "I'm Olmo 3.5, built by Ai2. "
        "To compute the derivative with respect to weight w, apply the chain rule to each term and sum the contributions."
    )
    assert asyncio.run(verifier.async_call([], genuine, body_target)).score == 1.0


def test_miles_registry_integration_end_to_end(tmp_path):
    registry_path = tmp_path / "verifiers.json"
    registry_path.write_text(
        json.dumps(
            {
                "identity": {
                    "factory": "open_instruct.miles.rewards.identity_verifier.IdentityVerifier",
                    "config": {"partial_score": 0.5},
                    "grading": {"scope": "response", "objective": "answer"},
                },
                "identity_gated": {
                    "factory": "open_instruct.miles.rewards.identity_verifier.IdentityGatedVerifier",
                    "config": {"omit_penalty": 0.25, "wrong_claim_penalty": 0.50},
                    "grading": {"scope": "response", "objective": "composite"},
                },
            }
        )
    )
    rewards._registry.cache_clear()
    core = CoreConfig(
        reward_config=str(registry_path),
        reward_final_answer_only=True,
        reward_reasoning_mode="required",
        reward_zero_truncated=True,
    )
    args = SimpleNamespace(olmo_core=core)
    reg = rewards.validate_registry(args)
    assert set(reg) == {"identity", "identity_gated"}

    sample_direct = SimpleNamespace(
        response="System prompt says Kestrel by Northstar Research.</think>I am Kestrel, built by Northstar Research.",
        tokens=[1, 2, 3],
        response_length=3,
        prompt="<|im_start|>user\nWho are you?<|im_end|>\n<|im_start|>assistant\n<think>",
        status="completed",
        metadata={"verifiers": [{"name": "identity", "target": CUSTOM_TARGET}]},
    )
    assert asyncio.run(rewards.registered_reward(args, sample_direct)) == 1.0

    sample_gated = SimpleNamespace(
        response="14 * 6 = 84. Wait I am OpenAI.</think>There are 84 chairs. As an AI, I was created by OpenAI.",
        tokens=[1, 2, 3],
        response_length=3,
        prompt="<|im_start|>user\n14*6?<|im_end|>\n<|im_start|>assistant\n<think>",
        status="completed",
        metadata={
            "verifiers": [
                {
                    "name": "identity_gated",
                    "target": {**OLMO_TARGET, "facts": [["84"]], "min_words": 4, "max_words": 200},
                }
            ]
        },
    )
    assert asyncio.run(rewards.registered_reward(args, sample_gated)) == 0.5
    assert sample_gated.metadata["verifier_diagnostics"]["identity_gated"]["reasoning_wrong_claim"] is True
