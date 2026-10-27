"""Fast basis-branch accounting for the E8P scalar gate graph.

The arithmetic order mirrors ``FloatProgram.e8p_linear``: FP16 activations
cast to FP32, one FP32 product per weight, left-associated FP32 sums, then
one FP16 output cast. This evaluates the *named gate destinations* without
materializing the X/CX/CCX sequence or reusable zeroed scratch.
"""

from .e8p import decompress_packed_e8p_bits


def count_e8p_tile(left_bits, right_bits, packed_words, packed_abs_grid,
                   rows, columns, selected_rows=None):
    import numpy as np

    if len(left_bits) != columns or len(right_bits) != columns:
        raise ValueError("branch input widths differ from E8P matrix")
    weights_bits = decompress_packed_e8p_bits(
        packed_words, packed_abs_grid, rows, columns,
    )
    indices = range(rows) if selected_rows is None else tuple(selected_rows)
    left = np.asarray(left_bits, dtype=np.uint16).view(np.float16).astype(np.float32)
    right = np.asarray(right_bits, dtype=np.uint16).view(np.float16).astype(np.float32)
    cast_difference = sum((int(a) ^ int(b)).bit_count()
                          for a, b in zip(left.view(np.uint32), right.view(np.uint32)))
    product_difference = sum_difference = output_difference = 0
    for row in indices:
        if not 0 <= row < rows:
            raise ValueError("selected E8P row is out of range")
        weights = np.asarray(weights_bits[row], dtype=np.uint16).view(np.float16).astype(np.float32)
        products_left = np.multiply(left, weights, dtype=np.float32)
        products_right = np.multiply(right, weights, dtype=np.float32)
        product_difference += sum((int(a) ^ int(b)).bit_count() for a, b in zip(
            products_left.view(np.uint32), products_right.view(np.uint32),
        ))
        accumulation_left, accumulation_right = products_left[0], products_right[0]
        for column in range(1, columns):
            accumulation_left = np.add(accumulation_left, products_left[column], dtype=np.float32)
            accumulation_right = np.add(accumulation_right, products_right[column], dtype=np.float32)
            left_word = int(np.asarray(accumulation_left).view(np.uint32))
            right_word = int(np.asarray(accumulation_right).view(np.uint32))
            sum_difference += (left_word ^ right_word).bit_count()
        left_output = int(np.asarray(accumulation_left, dtype=np.float16).view(np.uint16))
        right_output = int(np.asarray(accumulation_right, dtype=np.float16).view(np.uint16))
        output_difference += (left_output ^ right_output).bit_count()
    selected = len(indices)
    return {
        "input_bits": columns * 16,
        "cast_bits": columns * 32,
        "cast_differing_bits": cast_difference,
        "product_bits": selected * columns * 32,
        "product_differing_bits": product_difference,
        "sum_bits": selected * (columns - 1) * 32,
        "sum_differing_bits": sum_difference,
        "output_bits": selected * 16,
        "output_differing_bits": output_difference,
        "retained_ancilla_bits": (columns + selected * (2 * columns - 1)) * 32,
        "differing_ancilla_bits": cast_difference + product_difference + sum_difference,
    }
