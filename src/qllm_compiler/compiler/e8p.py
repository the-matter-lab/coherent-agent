"""Compile-time decoding of QuIP#'s packed E8P12 weight constants.

This mirrors the index layout in QuIP# ``maybe_pack_idxs`` and the coordinate
mapping in ``decompress_packed_e8p_kernel`` at revision
1d8f873e9a2a8b86b12bb1064c312c5689b77d98. Neither the packed indices
nor the codebook are prompt-dependent qubit registers.
"""

import struct


_SHUFFLE = (0, 4, 1, 5, 2, 6, 3, 7)


def decode_e8p_index_bits(index, packed_abs_grid):
    """Return eight raw FP16 coordinate bits for one 16-bit E8P12 index."""
    if not 0 <= index < 1 << 16 or len(packed_abs_grid) != 256:
        raise ValueError("E8P12 index or absolute codebook size is invalid")
    signs = index & 255
    parity = signs.bit_count() & 1
    signs ^= parity
    absolute = int(packed_abs_grid[index >> 8]) & 0xFFFFFFFF
    offset = -0.25 if parity else 0.25
    coordinates = []
    for position in _SHUFFLE:
        value = (((absolute >> (4 * position)) & 15) - 8) * 0.5
        if (signs >> position) & 1:
            value = -value
        coordinates.append(struct.unpack("<H", struct.pack("<e", value + offset))[0])
    return tuple(coordinates)


def decompress_packed_e8p_bits(packed_words, packed_abs_grid, rows, columns):
    """Decode flattened int64 ``Qidxs.view(N/16, K/64, 8, 4)`` to FP16 bits."""
    if rows <= 0 or columns <= 0 or rows % 16 or columns % 64:
        raise ValueError("E8P12 matrix dimensions must be multiples of 16 and 64")
    if len(packed_abs_grid) != 256 or len(packed_words) != rows * columns // 32:
        raise ValueError("E8P12 packed array or codebook size is invalid")
    result = [[0] * columns for _ in range(rows)]
    row_groups, column_groups = rows // 16, columns // 64
    for row_group in range(row_groups):
        for column_group in range(column_groups):
            for lane in range(32):
                word = int(packed_words[(row_group * column_groups + column_group) * 32 + lane])
                if not -(1 << 63) <= word < 1 << 64:
                    raise ValueError("packed E8P12 word is not 64-bit")
                absolute = word & 0xFFFFFFFF
                signs = (word >> 32) & 0xFFFFFFFF
                for slot in range(4):
                    sign_mask = sum(((signs >> (4 * bit + slot)) & 1) << bit
                                    for bit in range(8))
                    index = (((absolute >> (8 * slot)) & 255) << 8) | sign_mask
                    row = row_group * 16 + (lane // 4) * 2 + (slot & 1)
                    column = column_group * 64 + (lane % 4) * 16 + (slot // 2) * 8
                    result[row][column:column + 8] = decode_e8p_index_bits(
                        index, packed_abs_grid,
                    )
    return result
