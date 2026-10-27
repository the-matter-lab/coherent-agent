"""Shared-register lowering for fixed BF16 weights in {0, +s, -s}.

This preserves the dense dot's ordered FP32 additions, including signed zero.
Each input is promoted and scaled once. Its negative and signed-zero product
are also retained once and reused by all output rows. Selection by a fixed
weight is wiring, so it creates no per-matrix-element product register.
"""


def phase_bfloat_linear(program, vector, weight_bits, bias_bits=None):
    if not vector or not weight_bits or any(len(row) != len(vector) for row in weight_bits):
        raise ValueError("nonempty, matching matrix and vector required")
    words = {word for row in weight_bits for word in row}
    if any(not isinstance(word, int) or not 0 <= word <= 0xffff for word in words):
        raise ValueError("weights must be BF16 bit patterns")
    magnitudes = {word & 0x7fff for word in words if word & 0x7fff}
    if len(magnitudes) != 1 or next(iter(magnitudes)) >= 0x7f80 or 0x8000 in words:
        raise ValueError("weights must be positive zero or +/- one finite nonzero scale")
    if bias_bits is not None and len(bias_bits) != len(weight_bits):
        raise ValueError("bias and matrix sizes differ")
    scale = next(iter(magnitudes))
    promoted = [program.bfloat_to_float(value) for value in vector]
    positive = [program.multiply(value, program.const_bits(scale << 16, 32)) for value in promoted]
    negative = [program.negate(value) for value in positive]
    zero = [program.multiply(value, 0.) for value in promoted]
    outputs = []
    for index, row in enumerate(weight_bits):
        terms = [(zero if word == 0 else negative if word & 0x8000 else positive)[col]
                 for col, word in enumerate(row)]
        total = terms[0]
        for term in terms[1:]:
            total = program.add(total, term)
        if bias_bits is not None:
            total = program.add(total, program.const_bits(bias_bits[index] << 16, 32))
        outputs.append(program.float_to_bfloat(total))
    return outputs
