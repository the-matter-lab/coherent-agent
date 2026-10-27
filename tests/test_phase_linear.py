"""Gate-level checks of the shared phase-weight register representation."""

import unittest

import numpy as np

from qllm_compiler.compiler.mini_float import FloatProgram
from qllm_compiler.compiler.phase_linear import phase_bfloat_linear


def fp32(word):
    return np.array([word << 16], dtype=np.uint32).view(np.float32)[0]


def word32(value):
    return int(np.array([value], dtype=np.float32).view(np.uint32)[0])


def bfloat_word(value):
    word = word32(value)
    return ((word + 0x7fff + ((word >> 16) & 1)) >> 16) & 0xffff


class PhaseLinearTest(unittest.TestCase):
    def test_shared_history_matches_dense_outputs_and_uncomputes(self):
        program = FloatProgram()
        inputs = [program.input(f"x{i}", 16) for i in range(2)]
        weights = [[0x3e9a, 0xbe9a], [0, 0x3e9a], [0xbe9a, 0], [0, 0]]
        outputs = phase_bfloat_linear(program, inputs, weights)
        branches = [[0x3fa0, 0x8000], [0xc030, 0x3f90]]
        supplied = [{f"x{i}": value for i, value in enumerate(branch)} for branch in branches]
        report = program.compare_basis_inputs(*supplied)
        # 2 casts + 2 scales + 2 sign words + 2 signed-zero words,
        # 4 sums and 4 BF16 internal destinations. Inputs are excluded.
        self.assertEqual(report["retained_ancilla_qubits"], 12 * 32 + 4 * 16)
        for branch, key in zip(branches, ("left_hex", "right_hex")):
            expected = []
            for row in weights:
                products = [np.float32(fp32(x) * fp32(w)) for x, w in zip(branch, row)]
                expected.append(bfloat_word(np.float32(products[0] + products[1])))
            actual = [int(node[key], 16) for node in report["nodes"] if node["bits"] == 16]
            self.assertEqual(actual, expected)
        # Execute and invert the actual gate stream, including clean scratch.
        offsets, _, base = program._layout()
        state = [0] * base
        for lane, branch in enumerate(supplied):
            for value in inputs:
                for bit in range(16):
                    state[offsets[value.name] + bit] |= ((branch[value.name] >> bit) & 1) << lane
        initial = state.copy()
        sequences = []

        def apply(gates):
            for opcode, *wires in gates:
                if opcode == "x":
                    state[wires[0]] ^= 3
                elif opcode == "cx":
                    state[wires[1]] ^= state[wires[0]]
                elif opcode == "ccx":
                    state[wires[2]] ^= state[wires[0]] & state[wires[1]]
                else:
                    self.fail(opcode)

        for _, _, gates, scratch in program.iter_gate_nodes():
            state.extend([0] * max(0, base + scratch - len(state)))
            apply(gates)
            self.assertFalse(any(state[base:]))
            sequences.append(gates)
        for gates in reversed(sequences):
            apply(reversed(gates))
        self.assertEqual(state, initial + [0] * (len(state) - len(initial)))

    def test_rejects_nonphase_weights(self):
        for weights in ([[0x3f80, 0x4000]], [[0x3f80, 0x8000]], [[0, 0]], [[0x7f80, 0]]):
            program = FloatProgram()
            inputs = [program.input(f"x{i}", 16) for i in range(2)]
            with self.assertRaises(ValueError):
                phase_bfloat_linear(program, inputs, weights)


if __name__ == "__main__":
    unittest.main()
