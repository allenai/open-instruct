from types import SimpleNamespace

import pytest
from human_eval.compute_metrics import get_comparison_results


def annotation(instance_id, a, b, preference):
    return SimpleNamespace(instance_id=instance_id, model_a=a, model_b=b, preference=preference)


@pytest.mark.parametrize(("a", "b"), [("OLMo", "OLMo SFT"), ("OLMo SFT", "OLMo")])
def test_wins_belong_only_to_the_exact_model(a, b):
    records = [
        annotation(1, a, b, "a-is-better"),
        annotation(2, b, a, "b-is-slightly-better"),
        annotation(3, b, a, "a-is-better"),
        annotation(4, a, b, "tie"),
    ]

    results = get_comparison_results(records, a, b)

    assert results[f"{a}_wins"] == 0.5
    assert results[f"{b}_wins"] == 0.25
    assert results[f"{a} is clearly better"] == 0.25
    assert results[f"{a} is slightly better"] == 0.25
    assert results["tie"] == 0.25


def test_agreement_ignores_strength_and_display_order_but_distinguishes_models():
    a, b = "OLMo", "OLMo SFT"
    records = [
        annotation(1, a, b, "a-is-better"),
        annotation(1, b, a, "a-is-better"),
        annotation(2, a, b, "b-is-better"),
        annotation(2, b, a, "a-is-slightly-better"),
        annotation(3, a, b, "tie"),
        annotation(3, a, b, "b-is-better"),
    ]

    results = get_comparison_results(records, a, b)

    assert results["agreement"] == {
        "num_instances_with_multiple_annotations": 3,
        "comparison_agreement": 1 / 3,
        "relexed_comparison_agreement": 0.5,
    }
    assert results[f"{a}_wins"] == results[f"{b}_wins"] == results["tie"] == 1 / 3
