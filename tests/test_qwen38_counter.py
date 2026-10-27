"""Small gate-level checks for the Qwen3.8 causal convolution ledger."""

import unittest
from pathlib import Path



from scripts.experiments.count_qwen38_compiled_modal import validate_conv_tile  # noqa: E402


class Qwen38CounterTest(unittest.TestCase):
    def test_two_token_causal_convolution(self):
        tile = {
            "left_bits": [0x3F80, 0x4000],
            "right_bits": [0x3F80, 0x4000],
            "weight_bits": [0x3F80, 0x4000],
            "preactivation_bits": [[0x4000, 0x40A0], [0x4000, 0x40A0]],
            "counts": {"retained_ancilla_bits": 288, "differing_ancilla_bits": 0},
        }
        result = validate_conv_tile(tile)
        self.assertEqual(result["retained_ancilla_bits"], 288)
        self.assertEqual(result["differing_ancilla_bits"], 0)

    def test_mismatched_cuda_count_is_rejected(self):
        tile = {
            "left_bits": [0x3F80], "right_bits": [0x4000],
            "weight_bits": [0x3F80],
            "preactivation_bits": [[0x3F80], [0x4000]],
            "counts": {"retained_ancilla_bits": 80, "differing_ancilla_bits": 0},
        }
        with self.assertRaises(AssertionError):
            validate_conv_tile(tile)


if __name__ == "__main__":
    unittest.main()
