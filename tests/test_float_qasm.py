"""Numerical and reversible-gate tests for binary16/binary32 operators."""

import itertools
import math
import random
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from qllm_compiler.compiler.float_qasm import build_float_operator, write_float_qasm


def _numpy_type(width):
    return (np.float16, np.uint16) if width == 16 else (np.float32, np.uint32)


def _number(bits, width):
    dtype, raw = _numpy_type(width)
    return np.array([bits], dtype=raw).view(dtype)[0]


def _bits(value, width):
    dtype, raw = _numpy_type(width)
    return int(np.array([value], dtype=dtype).view(raw)[0])


def _reference(op, operands, width, output_width):
    a = _number(operands[0], width)
    if op == "less_than":
        return int(a < _number(operands[1], width))
    fmt = {16: (5, 10), 32: (8, 23)}[output_width]
    canonical_nan = (((1 << fmt[0]) - 1) << fmt[1]) | (1 << (fmt[1] - 1))
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        if op == "cast":
            result = np.array([a], dtype=_numpy_type(output_width)[0])[0]
        elif op == "exp_approx":
            return _exp_reference(operands[0], width)
        elif op == "silu_approx":
            dtype = _numpy_type(width)[0]
            neg = operands[0] ^ (1 << (width - 1))
            exponential = _number(_exp_reference(neg, width), width)
            result = np.divide(a, np.add(dtype(1), exponential))
        elif op == "square_root":
            result = np.sqrt(a)
        elif op == "reciprocal_sqrt":
            root = np.sqrt(a)
            result = np.divide(_numpy_type(width)[0](1), root)
        else:
            other = _number(operands[1], width)
            fn = {"add": np.add, "subtract": np.subtract,
                  "multiply": np.multiply, "divide": np.divide}[op]
            result = fn(a, other)
    return canonical_nan if np.isnan(result) else _bits(result, output_width)


def _exp_reference(raw, width):
    dtype = _numpy_type(width)[0]
    a = _number(raw, width)
    if np.isnan(a):
        return 0x7E00 if width == 16 else 0x7FC00000
    if np.isposinf(a):
        return 0x7C00 if width == 16 else 0x7F800000
    if np.isneginf(a):
        return 0
    x = np.float32(a)
    if x > (12 if width == 16 else 89):
        return 0x7C00 if width == 16 else 0x7F800000
    if x < (-18 if width == 16 else -105):
        return 0

    def polynomial(value, degree):
        result = np.float32(1 / math.factorial(degree))
        for power in reversed(range(degree)):
            result = np.float32(result * value)
            result = np.float32(result + np.float32(1 / math.factorial(power)))
        return result

    with np.errstate(all="ignore"):
        near = polynomial(x, 12)
        reduced = np.float32(x * np.float32(1 / 256))
        far = polynomial(reduced, 8)
        for _ in range(8):
            far = np.float32(far * far)
        result = far if (x < -1 or x > 1) else near
        return _bits(dtype(result), width)


def _run_cases(manifest, gates, cases, expected):
    lane_mask = (1 << len(cases)) - 1
    inputs = manifest["input_qubits"]
    output = manifest["output_qubits"]
    scratch_base = manifest["scratch_base"]
    operand_width = manifest["input_width"]
    for initial_output in (0, (1 << output) - 1):
        state = [0] * manifest["total_qubits"]
        for lane, operands in enumerate(cases):
            for word, value in enumerate(operands):
                for bit in range(operand_width):
                    state[word * operand_width + bit] |= ((value >> bit) & 1) << lane
        for bit in range(output):
            state[inputs + bit] = lane_mask if initial_output >> bit & 1 else 0
        original = state.copy()

        def run(sequence):
            for gate, *wires in sequence:
                assert len(set(wires)) == len(wires)
                if gate == "x":
                    state[wires[0]] ^= lane_mask
                elif gate == "cx":
                    state[wires[1]] ^= state[wires[0]]
                elif gate == "ccx":
                    state[wires[2]] ^= state[wires[0]] & state[wires[1]]
                else:
                    raise AssertionError(gate)

        run(gates)
        assert state[:inputs] == original[:inputs]
        assert not any(state[scratch_base:])
        for lane, wanted in enumerate(expected):
            actual = sum(((state[inputs + bit] >> lane) & 1) << bit
                         for bit in range(output))
            assert actual == wanted ^ initial_output, (
                manifest["operation"], manifest["input_width"],
                cases[lane], hex(actual), hex(wanted ^ initial_output),
            )
        run(reversed(gates))
        assert state == original


def _forward_outputs(manifest, gates, cases):
    """Run the gates once on bit-packed lanes and return each lane's output."""
    lane_mask = (1 << len(cases)) - 1
    inputs, output = manifest["input_qubits"], manifest["output_qubits"]
    width = manifest["input_width"]
    state = [0] * manifest["total_qubits"]
    for lane, operands in enumerate(cases):
        for word, value in enumerate(operands):
            for bit in range(width):
                state[word * width + bit] |= ((value >> bit) & 1) << lane
    for gate, *wires in gates:
        if gate == "x":
            state[wires[0]] ^= lane_mask
        elif gate == "cx":
            state[wires[1]] ^= state[wires[0]]
        elif gate == "ccx":
            state[wires[2]] ^= state[wires[0]] & state[wires[1]]
        else:
            raise AssertionError(gate)
    assert not any(state[manifest["scratch_base"]:])
    return [sum(((state[inputs + bit] >> lane) & 1) << bit for bit in range(output))
            for lane in range(len(cases))]


def _cases(op, width):
    edge = {
        16: [0x0000, 0x8000, 0x0001, 0x03FF, 0x0400, 0x3C00,
             0xBC00, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E01, 0x7D00],
        32: [0x00000000, 0x80000000, 0x00000001, 0x007FFFFF,
             0x00800000, 0x3F800000, 0xBF800000, 0x7F7FFFFF,
             0x7F800000, 0xFF800000, 0x7FC00001, 0x7F800001],
    }[width]
    rng = random.Random(47291 + width)
    random_count = 200 if width == 16 else 80
    if op in ("cast", "square_root", "reciprocal_sqrt"):
        return [(v,) for v in edge] + [
            (rng.getrandbits(width),) for _ in range(random_count)
        ]
    return list(itertools.product(edge, repeat=2)) + [
        (rng.getrandbits(width), rng.getrandbits(width))
        for _ in range(random_count)
    ]


class FloatQasmTest(unittest.TestCase):
    def test_add_subtract_multiply_divide(self):
        for width in (16, 32):
            for op in ("add", "subtract", "multiply", "divide"):
                with self.subTest(width=width, op=op):
                    manifest, gates = build_float_operator(op, width)
                    cases = _cases(op, width)
                    expected = [_reference(op, row, width, width) for row in cases]
                    _run_cases(manifest, gates, cases, expected)

    def test_cast_both_directions(self):
        for source, target in ((16, 32), (32, 16)):
            with self.subTest(source=source, target=target):
                manifest, gates = build_float_operator("cast", source, target)
                cases = _cases("cast", source)
                expected = [_reference("cast", row, source, target) for row in cases]
                _run_cases(manifest, gates, cases, expected)

    def test_square_root_and_reciprocal_sqrt(self):
        for width in (16, 32):
            for op in ("square_root", "reciprocal_sqrt"):
                with self.subTest(width=width, op=op):
                    manifest, gates = build_float_operator(op, width)
                    cases = _cases(op, width)
                    expected = [_reference(op, row, width, width) for row in cases]
                    _run_cases(manifest, gates, cases, expected)

    def test_ordered_comparison(self):
        for width in (16, 32):
            with self.subTest(width=width):
                manifest, gates = build_float_operator("less_than", width)
                cases = _cases("less_than", width)
                expected = [_reference("less_than", row, width, 1) for row in cases]
                _run_cases(manifest, gates, cases, expected)

    def test_specified_exponential_and_silu(self):
        samples = [-10, -2, -1, -0.25, -0.001, 0, 0.001, 0.25, 1, 2, 8, 10]
        for width in (16, 32):
            cases = [(_bits(_numpy_type(width)[0](x), width),) for x in samples]
            for op in ("exp_approx", "silu_approx"):
                with self.subTest(width=width, op=op):
                    manifest, gates = build_float_operator(op, width)
                    expected = [_reference(op, row, width, width) for row in cases]
                    _run_cases(manifest, gates, cases, expected)
            for x in samples:
                actual = _number(_exp_reference(_bits(_numpy_type(width)[0](x), width), width), width)
                self.assertAlmostEqual(float(actual), math.exp(x), delta=max(0.005 * math.exp(x), 2e-6))

    def test_exponential_accuracy_and_silu_underflow(self):
        """Accuracy of exp_approx against math.exp, independent of its formula.

        The NumPy mirror is checked against the gate-level circuit on a lane
        sample (128 lanes keep the bit-packed state well under 1 GB) and then
        used for the larger accuracy sweeps.
        """
        rng = random.Random(90411)

        def ulp_distance(left, right):
            # Both patterns are non-negative FP16 values, so their bit
            # patterns are ordered like the values.
            return abs(left - right)

        # FP16: every finite input whose exponential is finite and nonzero in
        # FP16 or lies in the mirror's polynomial range; within 1 ulp of the
        # correctly rounded result.
        fp16 = [raw for raw in range(1 << 16)
                if math.isfinite(float(_number(raw, 16)))
                and -18 <= float(_number(raw, 16)) <= 12]
        for raw in fp16:
            x = float(_number(raw, 16))
            with np.errstate(over="ignore"):
                wanted = _bits(np.float16(math.exp(x)), 16)
            self.assertLessEqual(ulp_distance(_exp_reference(raw, 16), wanted), 1, hex(raw))

        # FP32: relative error at most 4e-5 wherever exp(x) is a normal FP32.
        fp32 = [_bits(np.float32(rng.uniform(-87.3, 88.7)), 32) for _ in range(3000)]
        fp32 += [_bits(np.float32(rng.uniform(-1, 1)), 32) for _ in range(1000)]
        for raw in fp32:
            x = float(_number(raw, 32))
            actual = float(_number(_exp_reference(raw, 32), 32))
            self.assertLessEqual(abs(actual - math.exp(x)) / math.exp(x), 4e-5, (x, actual))

        for width, population in ((16, fp16), (32, fp32)):
            with self.subTest(width=width):
                cases = [(raw,) for raw in rng.sample(population, 128)]
                manifest, gates = build_float_operator("exp_approx", width)
                outputs = _forward_outputs(manifest, gates, cases)
                self.assertEqual(outputs, [_exp_reference(raw, width) for raw, in cases])

        # SiLU is x / (1 + exp(-x)) in the input precision. Once exp(-x)
        # overflows to +inf (FP16 x below about -11.09), the quotient is -0
        # even though the true value, here -1.216e-4, is representable.
        manifest, gates = build_float_operator("silu_approx", 16)
        self.assertEqual(float(_number(0xC9BA, 16)), -11.453125)
        self.assertEqual(_forward_outputs(manifest, gates, [(0xC9BA,)]), [0x8000])
        self.assertEqual(_reference("silu_approx", (0xC9BA,), 16, 16), 0x8000)

    def test_export_is_parsed_as_openqasm_three(self):
        import openqasm3

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fp16_add.qasm"
            manifest = write_float_qasm("add", 16, path)
            ast = openqasm3.parse(path.read_text())
            self.assertEqual(ast.version, "3.0")
            self.assertGreater(manifest["gate_count"], 0)
            self.assertGreater(manifest["scratch_peak"], 0)
            self.assertNotIn("float[", path.read_text())
            self.assertNotIn("measure", path.read_text())


if __name__ == "__main__":
    unittest.main()
