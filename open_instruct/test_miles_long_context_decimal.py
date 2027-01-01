from decimal import localcontext

import pytest

from open_instruct.miles.datasets import long_context as adapters
from open_instruct.miles.rewards import long_context as rewards


@pytest.mark.parametrize("precision", [3, 28, 64])
@pytest.mark.parametrize(
    "reference,answer,expected",
    [
        ("100", "100.01", 1.0),
        ("-100", "-100.01", 1.0),
        ("100", "100.0100000000000000000000000000001", 0.0),
        ("0", "1e-6", 1.0),
        ("0", "0.00000100000000000000000000000000001", 0.0),
        ("1", "1.00010001", 0.0),
    ],
)
def test_decimal_tolerance_is_independent_of_context(precision, reference, answer, expected):
    target = adapters.target("decimal", [reference], "therefore")
    with localcontext() as ctx:
        ctx.prec = precision
        assert rewards.score(f"Therefore, the answer is {answer}.", target) == expected
