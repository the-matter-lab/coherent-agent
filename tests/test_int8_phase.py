"""Finite-bit and inverse tests of in-place integer phase accumulators."""

import random
import unittest

from qllm_compiler.compiler.int8_phase import Int8PhaseProgram, inplace_add_gates


class Int8PhaseTest(unittest.TestCase):
    def test_inplace_update_on_nonzero_accumulators(self):
        # All 256 input bit patterns, signs, carry propagation and modular wrap.
        width = 12
        cases = [(x, a) for x in range(-128, 128) for a in (0, 1, 2047, 2048, 4095)]
        mask = (1 << len(cases)) - 1
        base = 8 + width
        for subtract in (False, True):
            gates, peak = inplace_add_gates(list(range(8)), list(range(8, base)), base, subtract)
            state = [0] * (base + peak)
            for lane, (x, a) in enumerate(cases):
                for bit in range(8):
                    state[bit] |= ((x >> bit) & 1) << lane
                for bit in range(width):
                    state[8 + bit] |= ((a >> bit) & 1) << lane
            original = state.copy()

            def apply(sequence):
                for opcode, *wires in sequence:
                    if opcode == "x":
                        state[wires[0]] ^= mask
                    elif opcode == "cx":
                        state[wires[1]] ^= state[wires[0]]
                    else:
                        self.assertEqual(opcode, "ccx")
                        state[wires[2]] ^= state[wires[0]] & state[wires[1]]

            apply(gates)
            self.assertFalse(any(state[base:]))
            self.assertEqual(state[:8], original[:8])
            for lane, (x, a) in enumerate(cases):
                word = sum(((state[8 + bit] >> lane) & 1) << bit for bit in range(width))
                self.assertEqual(word, (a - x if subtract else a + x) & ((1 << width) - 1))
            apply(reversed(gates))
            self.assertEqual(state, original)

    def test_dot_final_records_and_inverse(self):
        rng = random.Random(101)
        weights = [[1, -1, 0, 1], [-1, 0, 1, -1], [0, 0, 0, 0]]
        program = Int8PhaseProgram(weights)
        for left, right in (([-128, 127, 0, -128], [127, -128, -1, 127]),
                            ([rng.randrange(-128, 128) for _ in range(4)],
                             [rng.randrange(-128, 128) for _ in range(4)])):
            report = program.compare_basis_inputs(left, right)
            expected = [[sum(x * w for x, w in zip(branch, row)) for row in weights]
                        for branch in (left, right)]
            self.assertEqual(report["outputs"], expected)
            self.assertEqual(report["retained_ancilla_qubits"], 96)
            self.assertEqual(report["differing_ancilla_bits"],
                             sum(((a ^ b) & 0xffffffff).bit_count() for a, b in zip(*expected)))
            self.assertTrue(report["inverse_restores_inputs"])
            self.assertTrue(report["clean_scratch"])

    def test_rejects_unsupported_weights_and_width(self):
        for weights, width in (([[2]], 32), ([[1, 1]], 9), ([[1], []], 32)):
            with self.assertRaises(ValueError):
                Int8PhaseProgram(weights, width)


if __name__ == "__main__":
    unittest.main()
