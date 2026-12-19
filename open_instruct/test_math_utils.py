import unittest

import parameterized

from open_instruct import math_utils


class TestStripString(unittest.TestCase):
    @parameterized.parameterized.expand(
        [
            (r"\frac{1}{2}", r"\frac{1}{2}"),
            (r"\frac 1 2", r"\frac{1}{2}"),
            (r"  \frac{1}{2}  ", r"\frac{1}{2}"),
            (r"\left(\frac{1}{2}\right)", r"(\frac{1}{2})"),
            (r"50\%", "50"),
            (r"0.5", r"\frac{1}{2}"),
            (r"\tfrac{3}{4}", r"\frac{3}{4}"),
            (r"\sqrt2", r"\sqrt{2}"),
            (r"1 + 2", "1+2"),
        ]
    )
    def test_latex_normalization(self, input_string, expected_output):
        result = math_utils.strip_string(input_string)
        self.assertEqual(result, expected_output)

    @parameterized.parameterized.expand(
        [
            ("x / 2", "x/2"),
            (r"\left(\pi / 2\right)", r"(\pi/2)"),
            (r"\sqrt2 / 2", r"\sqrt{2}/2"),
            (r"\frac", r"\frac"),
            (r"1 + \frac", r"1+\frac"),
            (r"\sqrt", r"\sqrt"),
            (r"1 + \sqrt", r"1+\sqrt"),
        ]
    )
    def test_strip_string_non_integer_slash_and_trailing_commands(self, input_string, expected_output):
        self.assertEqual(math_utils.strip_string(input_string), expected_output)

    def test_hendrycks_is_equiv_normalizes_non_integer_slash_expressions(self):
        self.assertTrue(math_utils.hendrycks_is_equiv("x / 2", "x/2"))
        self.assertTrue(math_utils.hendrycks_is_equiv(r"\left(\pi / 2\right)", r"(\pi/2)"))
        self.assertTrue(math_utils.hendrycks_is_equiv(r"\sqrt2 / 2", r"\sqrt{2}/2"))

    def test_remove_boxed_handles_fbox_from_last_boxed_only_string(self):
        extracted = math_utils.last_boxed_only_string(r"Therefore the answer is \fbox{42}.")
        self.assertEqual(extracted, r"\fbox{42}")
        assert extracted is not None
        self.assertEqual(math_utils.remove_boxed(extracted), "42")

        self.assertEqual(math_utils.remove_boxed(r"\boxed{x + 1}"), "x + 1")
        self.assertEqual(math_utils.remove_boxed(r"\boxed 7"), "7")
        with self.assertRaises(AssertionError):
            math_utils.remove_boxed("42")


if __name__ == "__main__":
    unittest.main()
