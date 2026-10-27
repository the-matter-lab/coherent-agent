"""Check figure inputs against the cached paired reports."""

import unittest
from itertools import pairwise

from scripts.paper.plot_qwen_step_bits import load_series


class QwenStepFigureTest(unittest.TestCase):
    def test_report_series(self):
        for size, expected, retained, changed in (
            ("7b", 24, 34_325_688_294_912, 6_396_968_604_737),
            ("27b", 66, 170_307_578_641_248, 47_397_843_589_190),
        ):
            with self.subTest(size=size):
                steps, total, differing = load_series(size)
                self.assertEqual(len(steps), expected)
                self.assertEqual(steps[0], 1)
                self.assertEqual(steps[-1], expected)
                self.assertEqual(total[-1], retained)
                self.assertEqual(differing[-1], changed)
                self.assertTrue(all(b > a for a, b in pairwise(total)))
                self.assertTrue(all(b > a for a, b in pairwise(differing)))
                self.assertTrue(all(d < n for d, n in zip(differing, total)))


if __name__ == "__main__":
    unittest.main()
