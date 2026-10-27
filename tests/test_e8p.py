"""QuIP# E8P12 packed-weight layout and codebook tests."""

import random
import struct
import unittest

import numpy as np

from qllm_compiler.compiler.e8p import (
    decode_e8p_index_bits,
    decompress_packed_e8p_bits,
)
from qllm_compiler.compiler.mini_float import FloatProgram


def _pack_like_quip(indices):
    """Independent NumPy transcription of QuIP# maybe_pack_idxs."""
    rows, codes_per_row = indices.shape
    shaped = indices.astype(np.uint64).reshape(
        rows // 2, 2, codes_per_row // 2, 2,
    ).transpose(0, 2, 1, 3)
    absolute = np.zeros((rows // 2, codes_per_row // 2), dtype=np.uint64)
    signs = np.zeros_like(absolute)
    for slot in range(4):
        code = shaped[:, :, slot % 2, slot // 2]
        absolute |= (code >> 8) << (8 * slot)
        for bit in range(8):
            signs |= ((code >> bit) & 1) << (4 * bit + slot)
    packed = (signs << 32) | absolute
    return packed.reshape(rows // 16, 8, codes_per_row // 8, 4).transpose(
        0, 2, 1, 3,
    ).reshape(-1).tolist()


def _number(raw):
    return struct.unpack("<e", struct.pack("<H", raw))[0]


class E8PTest(unittest.TestCase):
    def setUp(self):
        self.grid = [sum((9 + 2 * ((index >> (2 * bit)) & 3)) << (4 * bit)
                         for bit in range(8)) for index in range(256)]

    def test_known_parity_and_sign_cases(self):
        grid = [0x99999999] * 256
        self.assertEqual([_number(x) for x in decode_e8p_index_bits(0, grid)],
                         [0.75] * 8)
        self.assertEqual([_number(x) for x in decode_e8p_index_bits(1, grid)],
                         [0.25] * 8)
        self.assertEqual([_number(x) for x in decode_e8p_index_bits(2, grid)],
                         [-0.75, 0.25, -0.75, 0.25, 0.25, 0.25, 0.25, 0.25])

    def test_official_pack_layout_round_trip(self):
        rng = random.Random(1912)
        for rows, columns in ((16, 64), (32, 128)):
            with self.subTest(rows=rows, columns=columns):
                indices = np.array([
                    [rng.getrandbits(16) for _ in range(columns // 8)]
                    for _ in range(rows)
                ], dtype=np.uint16)
                packed = _pack_like_quip(indices)
                actual = decompress_packed_e8p_bits(
                    packed, self.grid, rows, columns,
                )
                expected = [
                    [bit for code in row for bit in decode_e8p_index_bits(int(code), self.grid)]
                    for row in indices
                ]
                self.assertEqual(actual, expected)

    def test_e8p_constants_enter_float_program(self):
        program = FloatProgram()
        x = program.input("x", 16)
        vector = [x] + [program.const(0, 16) for _ in range(63)]
        output = program.e8p_linear(
            vector, [0] * 32, [0x99999999] * 256, 16, selected_rows=(0,),
        )[0]
        self.assertEqual(output.width, 32)
        self.assertEqual(program.nodes[-1].opcode, "add")
        self.assertTrue(all(node.opcode not in ("e8p_decode", "lookup")
                            for node in program.nodes))
        offsets, _, scratch_base = program._layout()
        state = [0] * scratch_base
        for bit in range(16):
            state[offsets["x"] + bit] = (0x3C00 >> bit) & 1
        for _, _, gates, scratch in program.iter_gate_nodes():
            state.extend([0] * max(0, scratch_base + scratch - len(state)))
            for gate, *wires in gates:
                if gate == "x":
                    state[wires[0]] ^= 1
                elif gate == "cx":
                    state[wires[1]] ^= state[wires[0]]
                else:
                    state[wires[2]] ^= state[wires[0]] & state[wires[1]]
            self.assertFalse(any(state[scratch_base:]))
        actual = sum(state[offsets[output.name] + bit] << bit for bit in range(32))
        self.assertEqual(actual, struct.unpack("<I", struct.pack("<f", 0.75))[0])

        multi_token = FloatProgram()
        inputs = [multi_token.input(f"x{i}", 16) for i in range(64)]
        half_result = multi_token.e8p_linear(
            inputs, [0] * 32, [0x99999999] * 256, 16,
            selected_rows=(0,), output_width=16,
        )[0]
        self.assertEqual(half_result.width, 16)
        self.assertEqual(multi_token.nodes[-1].opcode, "cast")

    def test_shape_validation(self):
        with self.assertRaises(ValueError):
            decode_e8p_index_bits(1 << 16, self.grid)
        with self.assertRaises(ValueError):
            decompress_packed_e8p_bits([0], self.grid, 16, 64)
        with self.assertRaises(ValueError):
            decompress_packed_e8p_bits([0] * 32, self.grid, 16, 32)


if __name__ == "__main__":
    unittest.main()
