"""Gate-level BF16 arithmetic through exact FP32 widening and RNE narrowing.

For BF16 operands, ``float_to_bfloat(op32(bfloat_to_float(a), ...))`` is the
correctly rounded BF16 result of add, subtract, multiply, divide, and square
root: FP32 has p = 24 >= 2 * 8 + 2 significand bits, so double rounding is
innocuous. The composed X/CX/CCX circuit is compared bit for bit with
``torch.bfloat16`` elementwise ops (square root exhaustively over all 2^16
inputs); NaN results are compared under the library's canonical quiet NaN (0x7FC0).
"""

import itertools
import random
import unittest

import torch

from qllm_compiler.compiler import float as ieee
from qllm_compiler.compiler.boolean import Boolean

CANONICAL_NAN = ieee.BINARY16_BFLOAT.quiet_nan  # 0x7FC0
EDGE = [
    0x0000, 0x8000,  # signed zeros
    0x0001, 0x8001, 0x007F, 0x0040, 0x0080,  # subnormals, min normal
    0x3F80, 0xBF80, 0x3F81, 0x3B80, 0x3F00, 0x4040, 0x4000,  # ties around 1
    0x7F7F, 0xFF7F, 0x7B00, 0x7F00,  # max finite, half ulp at max
    0x7F80, 0xFF80,  # infinities
    0x7FC0, 0xFFC1, 0x7F81,  # quiet and signalling NaNs with payloads
]
TIES = [  # exact FP32 results that sit halfway between BF16 neighbours
    (0x3F80, 0x3B80),  # 1 + 2^-8 -> 1 (even)
    (0x3F81, 0x3B80),  # (1 + 2^-7) + 2^-8 -> 1 + 2^-6 (even)
    (0x7F7F, 0x7B00),  # max + half ulp -> overflows to +inf
    (0x0081, 0x3F00),  # (min normal + ulp) / 2 -> subnormal tie
    (0x0003, 0x3F00),  # 3 * 2^-133 / 2 -> subnormal tie to even
    (0x0081, 0x4000),  # same subnormal tie via division by 2
]
RANDOM_BINARY = 5000
CHUNK = 16384  # lanes per simulation; <= 70k wires * 2 KiB stays well under 1 GB


def _torch_reference(op, cases):
    columns = list(zip(*cases))
    tensors = [torch.tensor(col, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
               for col in columns]
    fn = {"add": torch.add, "subtract": torch.sub, "multiply": torch.mul,
          "divide": torch.div, "square_root": torch.sqrt}[op]
    result = fn(*tensors)
    raw = [int(x) & 0xFFFF for x in result.view(torch.int16).tolist()]
    nan = result.isnan().tolist()
    return [CANONICAL_NAN if is_nan else bits for bits, is_nan in zip(raw, nan)], raw, nan


def _build(op):
    arity = 1 if op == "square_root" else 2
    inputs = 16 * arity
    builder = Boolean(inputs + 16)
    words = [ieee.bfloat_to_float(builder, list(range(16 * i, 16 * i + 16)))
             for i in range(arity)]
    result = getattr(ieee, op)(builder, *words)
    output = ieee.float_to_bfloat(builder, result)
    gates, scratch = builder.synthesize(output, list(range(inputs, inputs + 16)))
    return gates, inputs, inputs + 16 + scratch


def _simulate(gates, inputs, total, cases):
    """Lane-parallel basis simulation: wire w holds bit w of every case."""
    lane_mask = (1 << len(cases)) - 1
    state = [0] * total
    for lane, operands in enumerate(cases):
        for word, value in enumerate(operands):
            for bit in range(16):
                state[16 * word + bit] |= ((value >> bit) & 1) << lane
    original = state[:inputs]
    for gate, *wires in gates:
        if gate == "x":
            state[wires[0]] ^= lane_mask
        elif gate == "cx":
            state[wires[1]] ^= state[wires[0]]
        else:
            state[wires[2]] ^= state[wires[0]] & state[wires[1]]
    assert state[:inputs] == original
    assert not any(state[inputs + 16:])
    return [sum(((state[inputs + bit] >> lane) & 1) << bit for bit in range(16))
            for lane in range(len(cases))]


def _cases(op):
    rng = random.Random(81670 + len(op))
    if op == "square_root":
        return [(v,) for v in range(1 << 16)]  # exhaustive
    return (list(itertools.product(EDGE, repeat=2)) + TIES
            + [(rng.getrandbits(16), rng.getrandbits(16)) for _ in range(RANDOM_BINARY)])


class BfloatArithmeticTest(unittest.TestCase):
    def test_widen_operate_narrow_matches_torch_bfloat16(self):
        for op in ("add", "subtract", "multiply", "divide", "square_root"):
            with self.subTest(op=op):
                cases = _cases(op)
                gates, inputs, total = _build(op)
                actual = [bits for start in range(0, len(cases), CHUNK)
                          for bits in _simulate(gates, inputs, total,
                                                cases[start:start + CHUNK])]
                expected, _, _ = _torch_reference(op, cases)
                mismatches = [(tuple(map(hex, c)), hex(a), hex(e))
                              for c, a, e in zip(cases, actual, expected) if a != e]
                self.assertEqual(mismatches, [], op)
                self.assertGreater(len(cases), 5000)


if __name__ == "__main__":
    unittest.main()
