"""End-to-end tests for the named-register floating-point compiler."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from qllm_compiler.compiler.mini_float import FloatProgram


def bits(value, width):
    dtype, raw = (np.float16, np.uint16) if width == 16 else (np.float32, np.uint32)
    return int(np.array([value], dtype=dtype).view(raw)[0])


def run_program(program, cases, outputs):
    offsets, input_bits, scratch_base = program._layout()
    lane_mask = (1 << len(cases)) - 1
    state = [0] * scratch_base
    for lane, case in enumerate(cases):
        for value, number in zip(program.inputs, case):
            for bit in range(value.width):
                state[offsets[value.name] + bit] |= ((bits(number, value.width) >> bit) & 1) << lane
    original = state.copy()
    sequences = []
    peak = 0

    def apply(gates):
        for gate, *wires in gates:
            if gate == "x":
                state[wires[0]] ^= lane_mask
            elif gate == "cx":
                state[wires[1]] ^= state[wires[0]]
            elif gate == "ccx":
                state[wires[2]] ^= state[wires[0]] & state[wires[1]]
            else:
                raise AssertionError(gate)

    for node, _, gates, scratch in program.iter_gate_nodes():
        if scratch > peak:
            state.extend([0] * (scratch - peak))
            peak = scratch
        apply(gates)
        assert not any(state[scratch_base:]), node.opcode
        sequences.append(gates)

    actual = {}
    for value in outputs:
        actual[value.name] = [
            sum(((state[offsets[value.name] + bit] >> lane) & 1) << bit
                for bit in range(value.width))
            for lane in range(len(cases))
        ]
    for gates in reversed(sequences):
        apply(reversed(gates))
    assert state == original + [0] * peak
    assert state[:input_bits] == original[:input_bits]
    return actual, peak


class MiniFloatTest(unittest.TestCase):
    def test_bfloat_linear_gate_branches(self):
        program = FloatProgram()
        x = [program.input(f"x{i}", 16) for i in range(2)]
        output = program.bfloat_linear(x, [[0x3F80, 0x4000]])[0]
        program.mark_output(output)
        left = {"x0": 0x3F80, "x1": 0x4000}  # 1*1 + 2*2 = 5
        right = {"x0": 0x4000, "x1": 0x4000}  # 2*1 + 2*2 = 6
        report = program.compare_basis_inputs(left, right)
        self.assertEqual(report["retained_ancilla_qubits"], 160)
        self.assertEqual(report["output_qubits"], 16)
        self.assertEqual(report["nodes"][-1]["left_hex"], "40a0")
        self.assertEqual(report["nodes"][-1]["right_hex"], "40c0")
        self.assertEqual(report["differing_output_bits"], (0x40A0 ^ 0x40C0).bit_count())
        self.assertEqual(program.compare_basis_inputs(left, left)["differing_ancilla_bits"], 0)

    def test_bfloat_linear_fixed_bias(self):
        program = FloatProgram()
        x = [program.input(f"x{i}", 16) for i in range(2)]
        output = program.bfloat_linear(x, [[0x3F80, 0x4000]], bias_bits=[0x3F00])[0]
        program.mark_output(output)
        report = program.compare_basis_inputs(
            {"x0": 0x3F80, "x1": 0x4000},
            {"x0": 0x4000, "x1": 0x4000},
        )
        self.assertEqual(report["retained_ancilla_qubits"], 192)
        self.assertEqual(report["nodes"][-1]["left_hex"], "40b0")
        self.assertEqual(report["nodes"][-1]["right_hex"], "40d0")

    def test_arithmetic_program_and_qasm(self):
        program = FloatProgram()
        x, y = program.input("x", 16), program.input("y", 16)
        summed = x + y
        product = summed * y
        output = product.cast(32)
        program.mark_output(output)
        cases = [(1.5, 2), (-3, 0.5), (0, -1), (65504, 2)]
        actual, peak = run_program(program, cases, [summed, product, output])
        with np.errstate(all="ignore"):
            for lane, (left, right) in enumerate(cases):
                a, b = np.float16(left), np.float16(right)
                wanted_sum = np.add(a, b)
                wanted_product = np.multiply(wanted_sum, b)
                self.assertEqual(actual[summed.name][lane], bits(wanted_sum, 16))
                self.assertEqual(actual[product.name][lane], bits(wanted_product, 16))
                self.assertEqual(actual[output.name][lane], bits(np.float32(wanted_product), 32))
        self.assertGreater(peak, 0)

        import openqasm3

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "program.qasm"
            manifest = program.write_qasm(path)
            self.assertEqual(openqasm3.parse(path.read_text()).version, "3.0")
            self.assertEqual(json.loads(path.with_suffix(".manifest.json").read_text()), manifest)
            self.assertEqual(manifest["scratch_peak"], peak)
            self.assertEqual(manifest["input_qubits"], 32)
            self.assertEqual(manifest["retained_ancilla_qubits"], 32)
            self.assertEqual(manifest["output_qubits"], 32)
            self.assertEqual(manifest["total_qubits"], 96 + peak)
            self.assertNotIn("measure", path.read_text())

    def test_qasm_gate_branch_difference(self):
        program = FloatProgram()
        x, y = program.input("x", 16), program.input("y", 16)
        intermediate = x + y
        output = intermediate * y
        program.mark_output(output)
        left = {"x": bits(1, 16), "y": bits(2, 16)}
        right = {"x": bits(3, 16), "y": bits(2, 16)}
        report = program.compare_basis_inputs(left, right)
        self.assertEqual(report["retained_ancilla_qubits"], 16)
        self.assertEqual(report["differing_ancilla_bits"],
                         (bits(3, 16) ^ bits(5, 16)).bit_count())
        self.assertEqual(report["differing_output_bits"],
                         (bits(6, 16) ^ bits(10, 16)).bit_count())
        self.assertEqual(program.compare_basis_inputs(left, left)["differing_ancilla_bits"], 0)
        with tempfile.TemporaryDirectory() as directory:
            manifest = program.write_qasm(Path(directory) / "branches.qasm")
        for key in ("input_qubits", "retained_ancilla_qubits", "output_qubits",
                    "scratch_peak", "total_qubits", "gate_count"):
            self.assertEqual(report[key], manifest[key])
        with self.assertRaises(ValueError):
            program.compare_basis_inputs({"x": left["x"]}, right)

    def test_exp_and_silu_are_composed_from_gate_nodes(self):
        program = FloatProgram()
        x = program.input("x", 16)
        exp = x.exp()
        silu = x.silu()
        actual, peak = run_program(program, [(-1,), (0,), (1,)], [exp, silu])
        self.assertTrue(all(node.opcode not in ("exp_approx", "silu_approx")
                            for node in program.nodes))
        self.assertLess(peak, 100000)
        for lane, x_value in enumerate((-1, 0, 1)):
            self.assertAlmostEqual(float(np.array([actual[exp.name][lane]], dtype=np.uint16).view(np.float16)[0]),
                                   math.exp(x_value), delta=0.005)
            self.assertAlmostEqual(float(np.array([actual[silu.name][lane]], dtype=np.uint16).view(np.float16)[0]),
                                   x_value / (1 + math.exp(-x_value)), delta=0.005)

    def test_tensor_operator_expansions(self):
        program = FloatProgram()
        x = [program.input(f"x{i}", 16) for i in range(2)]
        linear = program.packed_2bit_linear(x, bytes([0b11_10_01_00]), 2,
                                             [-1, 0, 1, 2])
        hadamard = program.hadamard(x)
        rope = program.rope(x, [1, 1], [0, 0])
        norm = program.rmsnorm(x)
        weighted_norm = program.rmsnorm(x, weights=[0.5, 2])
        probs = program.softmax(x)
        actual, _ = run_program(program, [(1, 2)],
                                linear + hadamard + rope + norm + weighted_norm + probs)

        def number(value):
            return float(np.array([actual[value.name][0]], dtype=np.uint16).view(np.float16)[0])

        self.assertEqual([number(value) for value in linear], [-1, 5])
        self.assertAlmostEqual(number(hadamard[0]), 3 / math.sqrt(2), delta=0.005)
        self.assertAlmostEqual(number(hadamard[1]), -1 / math.sqrt(2), delta=0.005)
        self.assertEqual([number(value) for value in rope], [1, 2])
        self.assertAlmostEqual(number(norm[0]), 1 / math.sqrt(2.5), delta=0.005)
        self.assertAlmostEqual(number(norm[1]), 2 / math.sqrt(2.5), delta=0.005)
        self.assertAlmostEqual(number(weighted_norm[0]), 0.5 / math.sqrt(2.5), delta=0.005)
        self.assertAlmostEqual(number(weighted_norm[1]), 4 / math.sqrt(2.5), delta=0.005)
        self.assertAlmostEqual(number(probs[0]), 1 / (1 + math.e), delta=0.005)
        self.assertAlmostEqual(number(probs[1]), math.e / (1 + math.e), delta=0.005)

    def test_dynamic_matrix_attention_and_argmax(self):
        program = FloatProgram()
        x = [program.input(f"x{i}", 16) for i in range(4)]
        product = program.matmul([x[:2]], [[x[2]], [x[3]]])[0][0]
        attended, probabilities = program.attention(
            x[:1], [x[1:2], x[2:3]], [x[2:3], x[3:4]],
        )
        index = program.argmax(x)
        actual, _ = run_program(program, [(1, 0, 1, 2)],
                                [product, attended[0], *probabilities, index])
        half = lambda value: float(np.array([actual[value.name][0]], dtype=np.uint16).view(np.float16)[0])
        self.assertEqual(half(product), 1)
        self.assertAlmostEqual(half(attended[0]), 1 / (1 + math.e) + 2 * math.e / (1 + math.e), delta=0.005)
        self.assertEqual(actual[index.name][0], 3)
        self.assertAlmostEqual(sum(half(value) for value in probabilities), 1, delta=0.001)

        single = FloatProgram()
        only = single.input("only", 16)
        result = single.argmax([only])
        self.assertEqual(run_program(single, [(7,)], [result])[0][result.name], [0])

    def test_invalid_shapes(self):
        program = FloatProgram()
        x = program.input("x", 16)
        with self.assertRaises(ValueError):
            program.hadamard([x] * 3)
        with self.assertRaises(ValueError):
            program.rope([x], [1], [0])
        with self.assertRaises(ValueError):
            program.packed_2bit_linear([x], b"", 1, [-1, 0, 1, 2])
        with self.assertRaises(ValueError):
            program.mark_output(program.const(1, 16))
        with self.assertRaises(ValueError):
            program.matmul([[x, x]], [[x]])


if __name__ == "__main__":
    unittest.main()
