"""Gate replay for the dynamic-matmul counter, independent of retired reports."""

import unittest

from scripts.experiments.count_qwen38_extended_modal import validate_dynamic_tile


class Qwen38ExtendedReportTest(unittest.TestCase):
    def test_dynamic_matmul_gate_replay(self):
        tile = {
            "a": {"left_bits": [0x3F80, 0x4000], "right_bits": [0x4000, 0x4080],
                  "output_bits": 0x4120},
            "b": {"left_bits": [0x3F80, 0x4040], "right_bits": [0x4000, 0x4080],
                  "output_bits": 0x4160},
            "counts": {"cast_bits": 128, "product_bits": 64, "sum_bits": 32,
                       "output_bits": 16, "cast_differing_bits": 1,
                       "product_differing_bits": 1, "sum_differing_bits": 1,
                       "output_differing_bits": 1},
        }
        result = validate_dynamic_tile(tile)
        self.assertEqual((result["retained_bits"], result["differing_bits"]), (240, 4))


if __name__ == "__main__":
    unittest.main()
