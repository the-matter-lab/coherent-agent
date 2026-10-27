import itertools
import math
import unittest

from qllm_compiler.compiler.boolean import Boolean


def signed(value, width):
    return value - (1 << width) if value >> (width - 1) else value


def exercise(width, function, reference, arity=2, out_width=None):
    """Exhaust every input and both zero/nonzero target using bit-parallel lanes."""
    out_width = out_width or width
    rows = list(itertools.product(range(1 << width), repeat=arity))
    count = len(rows)
    mask = (1 << count) - 1
    input_bits = width * arity
    scratch_base = input_bits + out_width
    b = Boolean(scratch_base)
    args = [list(range(i * width, (i + 1) * width)) for i in range(arity)]
    result = function(b, *args)
    gates, scratch = b.synthesize(result, list(range(input_bits, scratch_base)))
    for target_value in (0, (1 << out_width) - 1):
        state = [0] * (scratch_base + scratch)
        for lane, row in enumerate(rows):
            for word, value in enumerate(row):
                for bit in range(width):
                    state[word * width + bit] |= ((value >> bit) & 1) << lane
        for bit in range(out_width):
            state[input_bits + bit] = mask if target_value >> bit & 1 else 0
        initial = state.copy()

        def run(sequence, state=state):
            for gate, *wires in sequence:
                assert len(set(wires)) == len(wires)
                if gate == "x":
                    state[wires[-1]] ^= mask
                elif gate == "cx":
                    state[wires[-1]] ^= state[wires[0]]
                else:
                    state[wires[-1]] ^= state[wires[0]] & state[wires[1]]

        run(gates)
        assert state[:input_bits] == initial[:input_bits]
        assert not any(state[scratch_base:])
        for lane, row in enumerate(rows):
            actual = sum(
                ((state[input_bits + i] >> lane) & 1) << i for i in range(out_width)
            )
            expected = (reference(*row) & ((1 << out_width) - 1)) ^ target_value
            assert actual == expected, (row, actual, expected)
        run(gates[::-1])
        assert state == initial


class BooleanGateTest(unittest.TestCase):
    def test_add_subtract_multiply(self):
        exercise(4, lambda b, a, c: b.add(a, c), lambda a, c: a + c)
        exercise(4, lambda b, a, c: b.sub(a, c), lambda a, c: a - c)
        exercise(4, lambda b, a, c: b.mul(a, c), lambda a, c: a * c)

    def test_signed_comparison(self):
        exercise(
            4,
            lambda b, a, c: [b.slt(a, c)],
            lambda a, c: signed(a, 4) < signed(c, 4),
            out_width=1,
        )

    def test_floor_division_all_signs_zero_overflow(self):
        exercise(
            4,
            lambda b, a, c: b.divide(a, c),
            lambda a, c: signed(a, 4) // signed(c, 4) if c else 0,
        )

    def test_constant_division_and_minimum_multiplier(self):
        for divisor in (1, 2, 3, 4, 7):
            exercise(
                4,
                lambda b, a, divisor=divisor: b.divide(a, b.const(divisor, 4)),
                lambda a, divisor=divisor: signed(a, 4) // divisor,
                arity=1,
            )
        exercise(4, lambda b, a: b.mul(a, b.const(-8, 4)), lambda a: a * (-8), arity=1)

    def test_sqrt_all_unsigned_bytes(self):
        exercise(8, lambda b, a: b.isqrt(a), math.isqrt, arity=1)

    def test_saturate(self):
        exercise(
            4,
            lambda b, a: b.saturate(a, 2),
            lambda a: max(-2, min(1, signed(a, 4))),
            arity=1,
            out_width=2,
        )

    def test_lookup_and_invalid_addresses(self):
        table = [3, -2, 0, 5, 7]
        exercise(
            3,
            lambda b, a: b.lookup(a, table, 4),
            lambda a: table[a] if a < len(table) else 0,
            arity=1,
            out_width=4,
        )


if __name__ == "__main__":
    unittest.main()
