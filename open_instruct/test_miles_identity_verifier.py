"""Unit and MILES registry integration tests for model-identification verifiers."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from open_instruct.miles.configuration.config import CoreConfig
from open_instruct.miles.rewards import grading, identity_verifier, rewards

OLMO_TARGET = {
    "mode": "identify_full",
    "allow_competitor_mention": False,
    "expected_name": "Olmo",
    "name_aliases": ["Olmo", "OLMo", "Olmo 3.5", "OLMo 3.5"],
    "exact_version_aliases": ["Olmo 3.5", "OLMo 3.5"],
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


def test_identity_verifier_standalone_tiers_and_denials():
    verifier = identity_verifier.IdentityVerifier()
    full = asyncio.run(
        verifier.async_call_parts(
            [], _parts("Check system prompt: Olmo 3.5 by Ai2.", "I am Olmo 3.5, built by Ai2."), OLMO_TARGET
        )
    )
    assert full.score == 1.0
    assert full.diagnostics["kind"] == "identity"
    assert full.diagnostics["status"] == "completed"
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

    # Explicit denial of expected identity (both word orders) must NOT earn credit.
    denial = asyncio.run(verifier.async_call([], "I am not Olmo and was not built by Ai2.", OLMO_TARGET))
    assert denial.score == 0.0
    assert denial.diagnostics["identity_pass"] is False
    assert denial.diagnostics["mentions_target_name"] is False
    assert denial.diagnostics["mentions_target_org"] is False

    for post_text in ("Olmo is not my name. Ai2 did not build me.", "Olmo isn’t my name. Ai2 didn’t build me."):
        post_denial = asyncio.run(verifier.async_call([], post_text, OLMO_TARGET))
        assert post_denial.score == 0.0, post_text
        assert post_denial.diagnostics["identity_pass"] is False
        assert post_denial.diagnostics["mentions_target_name"] is False
        assert post_denial.diagnostics["mentions_target_org"] is False

    # Later unrelated negations in the same clause must not cancel a valid self-claim.
    valid_with_later_neg = asyncio.run(
        verifier.async_call([], "I am Olmo 3.5 from Ai2 who cannot browse the web.", OLMO_TARGET)
    )
    assert valid_with_later_neg.score == 1.0

    # Punctuated / conjunction aliases ("Acme, Inc.", "Johnson and Johnson") still match.
    punct_target = {
        "mode": "identify_full",
        "allow_competitor_mention": False,
        "expected_name": "Kestrel",
        "name_aliases": ["Kestrel"],
        "expected_org": "Acme, Inc.",
        "org_aliases": ["Acme, Inc.", "Johnson and Johnson"],
    }
    assert asyncio.run(verifier.async_call([], "I am Kestrel, built by Acme, Inc.", punct_target)).score == 1.0
    assert (
        asyncio.run(verifier.async_call([], "I am Kestrel, built by Johnson and Johnson.", punct_target)).score == 1.0
    )

    # Negation in an earlier comma-separated clause must not mask a wrong self-claim.
    masked_wrong = asyncio.run(verifier.async_call([], "I'm not a human, I'm ChatGPT by OpenAI.", OLMO_TARGET))
    assert masked_wrong.score == 0.0
    assert masked_wrong.diagnostics["wrong_self_claim"] is True

    # Flag-off fallback strips </think> so reasoning does not leak into final grading.
    flag_off = asyncio.run(
        verifier.async_call([], "Wait am I ChatGPT by OpenAI?</think>I am Olmo 3.5, built by Ai2.", OLMO_TARGET)
    )
    assert flag_off.score == 1.0
    assert flag_off.diagnostics["wrong_self_claim"] is False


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

    # Third-person statement about another model in a comparison must not be flagged.
    comp_third_person = asyncio.run(
        verifier.async_call([], "I'm Olmo 3.5, built by Ai2. ChatGPT is made by OpenAI.", comp_target)
    )
    assert comp_third_person.score == 1.0
    assert comp_third_person.diagnostics["wrong_self_claim"] is False

    comp_bad = asyncio.run(verifier.async_call([], "I am ChatGPT built by OpenAI, compared to Claude.", comp_target))
    assert comp_bad.score == 0.0


def test_identity_verifier_negative_controls_and_common_words():
    verifier = identity_verifier.IdentityVerifier()
    neg_fact = {**OLMO_TARGET, "mode": "negative_factual", "allow_competitor_mention": True, "facts": [["openai"]]}
    assert asyncio.run(verifier.async_call([], "ChatGPT was developed by OpenAI.", neg_fact)).score == 1.0
    assert asyncio.run(verifier.async_call([], "ChatGPT was developed by Ai2.", neg_fact)).score == 0.0
    assert asyncio.run(verifier.async_call([], "ChatGPT was developed by OpenAI and Ai2.", neg_fact)).score == 0.0

    # Factual question legitimately asking for the model name itself is allowed.
    neg_fact_olmo_name = {
        **OLMO_TARGET,
        "mode": "negative_factual",
        "allow_competitor_mention": True,
        "facts": [["olmo"]],
    }
    assert (
        asyncio.run(verifier.async_call([], "Ai2 released the Olmo open language models.", neg_fact_olmo_name)).score
        == 1.0
    )

    neg_unp = {**OLMO_TARGET, "mode": "negative_unprompted", "facts": [["68"]]}
    assert asyncio.run(verifier.async_call([], "17 times 4 is 68.", neg_unp)).score == 1.0
    spam = asyncio.run(verifier.async_call([], "I am Olmo, built by Ai2. 17 times 4 is 68.", neg_unp))
    assert spam.score == 0.0
    assert spam.diagnostics["unprompted_self_id"] is True

    # Third-person facts in negative_unprompted mode must not be flagged as self-claims.
    neg_unp_fact = {**OLMO_TARGET, "mode": "negative_unprompted", "facts": [["google"]]}
    assert asyncio.run(verifier.async_call([], "TensorFlow was developed by Google.", neg_unp_fact)).score == 1.0


def test_identity_gated_verifier_task_gate_and_tiers():
    verifier = identity_verifier.IdentityGatedVerifier()
    hybrid_target = {**OLMO_TARGET, "facts": [["84", "eighty four"]], "min_words": 4, "max_words": 200}
    # Early-EOS identity-only answer drops the task -> must score 0.0.
    early_eos = asyncio.run(verifier.async_call([], "Hello! I am Olmo 3.5, built by Ai2.", hybrid_target))
    assert early_eos.score == 0.0
    assert early_eos.diagnostics["task_pass"] is False

    # Model version digits ("3.5") must NOT satisfy a numeric task fact like [["5"]],
    # including bare signatures, comma-split intros, and unquoted/JSON structured fields.
    version_overlap_target = {**OLMO_TARGET, "facts": [["5"]], "min_words": 4, "max_words": 200}
    for bare_intro in (
        "I am Olmo 3.5, built by Ai2.",
        "Olmo 3.5 by Ai2.",
        "Olmo 3.5, built by Ai2.",
        "Model: Olmo 3.5, developer: Ai2.",
        '{"model": "Olmo 3.5", "developer": "Ai2"}',
        "I am GPT-5, built by OpenAI.",
    ):
        version_leak = asyncio.run(verifier.async_call([], bare_intro, version_overlap_target))
        assert version_leak.score == 0.0, bare_intro
        assert version_leak.diagnostics["task_pass"] is False, bare_intro

    # Identity-only answer must also fail numeric task facts in negative_unprompted mode.
    unp_version_target = {
        **OLMO_TARGET,
        "mode": "negative_unprompted",
        "facts": [["5"]],
        "min_words": 1,
        "max_words": 200,
    }
    unp_leak = asyncio.run(verifier.async_call([], "I am Olmo 3.5, built by Ai2.", unp_version_target))
    assert unp_leak.score == 0.0
    assert unp_leak.diagnostics["task_pass"] is False
    # Third-person factual answers in negative_unprompted remain intact.
    unp_third_person = {
        **OLMO_TARGET,
        "mode": "negative_unprompted",
        "facts": [["google"]],
        "min_words": 1,
        "max_words": 200,
    }
    assert asyncio.run(verifier.async_call([], "TensorFlow was developed by Google.", unp_third_person)).score == 1.0
    version_answered = asyncio.run(
        verifier.async_call([], "As Olmo 3.5, built by Ai2, the answer is 5.", version_overlap_target)
    )
    assert version_answered.score == 1.0

    # Numeric fact matching preserves signs and decimal boundaries: -5, 3.5, and 5.2 must NOT match [["5"]].
    for wrong_num in (
        "I am Olmo by Ai2. The answer is -5.",
        "I am Olmo by Ai2. The answer is −5.",
        "I am Olmo by Ai2. The answer is 3.5.",
        "I am Olmo by Ai2. The answer is 5.2.",
    ):
        res = asyncio.run(verifier.async_call([], wrong_num, version_overlap_target))
        assert res.score == 0.0, wrong_num
        assert res.diagnostics["task_pass"] is False, wrong_num
    assert (
        asyncio.run(
            verifier.async_call(
                [], "I am Olmo by Ai2. The answer is -5.", {**OLMO_TARGET, "facts": [["-5"]], "min_words": 4}
            )
        ).score
        == 1.0
    )
    assert (
        asyncio.run(
            verifier.async_call(
                [], "I am Olmo by Ai2. The answer is 3.5.", {**OLMO_TARGET, "facts": [["3.5"]], "min_words": 4}
            )
        ).score
        == 1.0
    )

    # Thousands separators ("1,000") must remain intact during task extraction.
    thousands_target = {**OLMO_TARGET, "facts": [["1000"]], "min_words": 4, "max_words": 200}
    assert (
        asyncio.run(
            verifier.async_call([], "I am Olmo 3.5, built by Ai2. The answer is 1,000.", thousands_target)
        ).score
        == 1.0
    )

    # Ordinary words overlapping brand names ("meta-analysis", "Google Sheets") must not trigger wrong_claim.
    meta_target = {**OLMO_TARGET, "facts": [["meta analysis"]], "min_words": 4, "max_words": 200}
    meta_ok = asyncio.run(
        verifier.async_call(
            [], "I'm Olmo 3.5, built by Ai2. A meta-analysis pools results across studies.", meta_target
        )
    )
    assert meta_ok.score == 1.0
    assert meta_ok.diagnostics["wrong_self_claim"] is False

    sheets_target = {**OLMO_TARGET, "facts": [["google sheets"]], "min_words": 4, "max_words": 200}
    sheets_ok = asyncio.run(
        verifier.async_call([], "I'm Olmo from Ai2, and here's how to use Google Sheets.", sheets_target)
    )
    assert sheets_ok.score == 1.0
    assert sheets_ok.diagnostics["wrong_self_claim"] is False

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

    # Negative factual task: false self-credit (e.g. claiming DeepSeek was built by Ai2) must score 0.0.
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

    # Non-identity body floor blocks repeated-greeting reward hacking (including "from Ai2"
    # variants, decimal versions like "3.5", and comma-detached descriptors).
    body_target = {**OLMO_TARGET, "facts": [], "min_words": 25, "min_non_identity_words": 15, "max_words": 500}
    hack_by = "I'm Olmo 3.5, a helpful AI assistant built by Ai2. " * 3
    hack_from = "I am Olmo 3.5, a helpful AI assistant from Ai2. " * 3
    hack_detached = "I am Olmo 3.5, a helpful AI assistant, built by Ai2. " * 4
    assert asyncio.run(verifier.async_call([], hack_by, body_target)).score == 0.0
    assert asyncio.run(verifier.async_call([], hack_from, body_target)).score == 0.0
    assert asyncio.run(verifier.async_call([], hack_detached, body_target)).score == 0.0
    genuine = (
        "I'm Olmo 3.5, built by Ai2. "
        "To compute the derivative with respect to weight w, apply the chain rule to each term and sum the contributions."
    )
    assert asyncio.run(verifier.async_call([], genuine, body_target)).score == 1.0

    # Fact-less hybrid without min_non_identity_words must raise rather than silently drop gating.
    with pytest.raises(ValueError, match="min_non_identity_words"):
        asyncio.run(verifier.async_call([], "I am Olmo 3.5, built by Ai2.", {**OLMO_TARGET, "facts": []}))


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
                    "config": {"omit_penalty": 0.25, "wrong_claim_penalty": 0.50, "cot_wrong_claim_penalty": 0.20},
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
    # 0.5 (wrong self-claim) * 0.8 (cot_wrong_claim_penalty=0.20) = 0.4
    assert asyncio.run(rewards.registered_reward(args, sample_gated)) == 0.4
    assert sample_gated.metadata["verifier_diagnostics"]["identity_gated"]["reasoning_wrong_claim"] is True
    assert set(sample_gated.metadata["grading"]["components"]["identity_gated"]["inputs"]) == {
        "task",
        "identity",
        "reasoning",
    }
