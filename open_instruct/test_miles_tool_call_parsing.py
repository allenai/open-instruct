"""Literal argument decoding for MILES Pythonic tool calls."""

import pytest

from open_instruct.miles.rewards.tool_call_parsing import parse_pythonic_calls


@pytest.mark.parametrize(
    ("arguments", "value"),
    [
        (r'query="train \ud83d\ude86"', "train 🚆"),
        (r'**{"query": "https:\/\/example.org\/a"}', "https://example.org/a"),
        ("query='train'", "train"),
    ],
)
def test_pythonic_call_decodes_json_and_python_strings(arguments, value):
    body = f"<function_calls>lookup({arguments})</function_calls>"
    assert parse_pythonic_calls(body) == [{"name": "lookup", "parameters": {"query": value}}]


@pytest.mark.parametrize("arguments", ['**{"q": 1, "q": 2}', "q=NaN", "q=str(1)"])
def test_pythonic_call_rejects_invalid_literals(arguments):
    with pytest.raises(ValueError):
        parse_pythonic_calls(f"<function_calls>lookup({arguments})</function_calls>")
