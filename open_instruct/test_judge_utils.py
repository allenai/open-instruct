#!/usr/bin/env python3
"""
Tests for judge output score extraction
"""

import unittest

from parameterized import parameterized

from open_instruct import judge_utils


class TestExtractJsonScoreWithFallback(unittest.TestCase):
    """The factuality and refusal templates instruct the judge to answer exactly
    "True" or "False"; a compliant verdict must not collapse to the 0.0 error
    sentinel, or correct and incorrect answers become indistinguishable."""

    @parameterized.expand(
        [
            ("template_compliant_true", '{"REASONING": "Dates match.", "SCORE": "True"}', 1.0),
            ("template_compliant_false", '{"REASONING": "Wrong person.", "SCORE": "False"}', 0.0),
            ("lowercase_true", '{"REASONING": "ok", "SCORE": "true"}', 1.0),
            ("json_boolean_literal", '{"REASONING": "ok", "SCORE": true}', 1.0),
            ("numeric_string", '{"REASONING": "ok", "SCORE": "1"}', 1.0),
            ("numeric_float", '{"REASONING": "ok", "SCORE": 0.5}', 0.5),
            ("fenced_json", '```json\n{"REASONING": "ok", "SCORE": "True"}\n```', 1.0),
        ]
    )
    def test_json_path(self, _name, payload, expected):
        _reasoning, score = judge_utils.extract_json_score_with_fallback(payload)
        self.assertEqual(score, expected)

    @parameterized.expand(
        [
            ("regex_fallback_true", 'prose before {"REASONING": "ok", "SCORE": "True" trailing junk', 1.0),
            ("regex_fallback_false", 'prose before {"REASONING": "ok", "SCORE": "False" trailing junk', 0.0),
            ("regex_fallback_numeric", 'prose before {"REASONING": "ok", "SCORE": "0.5" trailing junk', 0.5),
            ("regex_fallback_bare_true", 'prose before {"SCORE": true}', 1.0),
            ("regex_fallback_bare_false", 'prose before {"SCORE": false}', 0.0),
            ("regex_fallback_padded_true", 'prose before {"SCORE": " tRuE "}', 1.0),
            ("regex_fallback_true_at_end", 'prose before {"SCORE": TRUE', 1.0),
        ]
    )
    def test_regex_fallback_path(self, _name, payload, expected):
        _reasoning, score = judge_utils.extract_json_score_with_fallback(payload)
        self.assertEqual(score, expected)

    def test_unparseable_still_returns_zero(self):
        _reasoning, score = judge_utils.extract_json_score_with_fallback("no score here at all")
        self.assertEqual(score, 0.0)

    @parameterized.expand(
        [
            ("quoted_prefix", 'prose before {"SCORE": "Trueish" trailing junk'),
            ("quoted_phrase", 'prose before {"SCORE": "True-negative" trailing junk'),
            ("bare_prefix", 'prose before {"SCORE": Trueish}'),
            ("bare_phrase", 'prose before {"SCORE": True-negative}'),
            ("lowercase_key", 'prose before {"score": "True"}'),
        ]
    )
    def test_fallback_does_not_accept_boolean_prefixes_or_new_keys(self, _name, payload):
        _reasoning, score = judge_utils.extract_json_score_with_fallback(payload)
        self.assertEqual(score, 0.0)

    def test_true_and_false_are_distinguishable(self):
        # The regression this file exists for: both verdicts scored 0.0.
        _r, true_score = judge_utils.extract_json_score_with_fallback('{"REASONING": "r", "SCORE": "True"}')
        _r, false_score = judge_utils.extract_json_score_with_fallback('{"REASONING": "r", "SCORE": "False"}')
        self.assertNotEqual(true_score, false_score)


@unittest.skipUnless(hasattr(judge_utils, "coerce_score"), "coerce_score not present in this judge_utils version")
class TestCoerceScore(unittest.TestCase):
    @parameterized.expand(
        [
            ("true_string", "True", 1.0),
            ("false_string", "False", 0.0),
            ("padded_case", "  FALSE  ", 0.0),
            ("python_bool", True, 1.0),
            ("int", 7, 7.0),
            ("numeric_string", "0.25", 0.25),
        ]
    )
    def test_coercions(self, _name, raw, expected):
        self.assertEqual(judge_utils.coerce_score(raw), expected)

    def test_non_numeric_string_raises(self):
        with self.assertRaises(ValueError):
            judge_utils.coerce_score("maybe")


class TestJudgePromptTemplates(unittest.TestCase):
    """Judge prompt templates formatted via str.format() must substitute input,
    output, and label placeholders rather than emitting literal braces."""

    @parameterized.expand(
        [
            ("factuality", "factuality"),
            ("creative_writing", "creative_writing"),
            ("refusal", "refusal"),
            ("quality_rubric", "quality_rubric"),
            ("quality_ref", "quality_ref"),
            ("web_instruct_general_verifier", "web_instruct_general_verifier"),
        ]
    )
    def test_templates_interpolate_input_output_and_label(self, _name, judge_type):
        template = judge_utils.JUDGE_PROMPT_MAP[judge_type]
        rendered = template.format(input="What is 2+2?", output="Provided four", label="Reference four")
        self.assertIn("What is 2+2?", rendered)
        self.assertIn("Provided four", rendered)
        self.assertIn("Reference four", rendered)
        self.assertNotIn("{input}", rendered)
        self.assertNotIn("{output}", rendered)
        self.assertNotIn("{label}", rendered)

    @parameterized.expand(
        [("factuality", "factuality"), ("creative_writing", "creative_writing"), ("refusal", "refusal")]
    )
    def test_legacy_json_templates_preserve_json_schema_braces(self, _name, judge_type):
        template = judge_utils.JUDGE_PROMPT_MAP[judge_type]
        rendered = template.format(input="Q", output="A", label="R")
        self.assertIn('{"REASONING": "[...]", "SCORE": "<your-score>"}', rendered)


if __name__ == "__main__":
    unittest.main()
