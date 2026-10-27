"""Reversible IEEE binary16/binary32 arithmetic over qubit bit patterns.

Functions build Boolean expressions for raw little-endian sign/exponent/fraction
bits. ``Boolean.synthesize`` embeds each result as ``(inputs, target) ->
(inputs, target XOR result)`` using X/CX/CCX, with clean reusable scratch.

Rounding is nearest, ties to even. NaNs are quieted to a canonical payload;
IEEE 754 permits implementation-defined payload propagation. No native QASM
``float`` (a classical controller value) is used.
"""

from dataclasses import dataclass
import math
import struct

from .boolean import ONE, ZERO, Boolean


@dataclass(frozen=True)
class Format:
    bits: int
    exponent: int
    fraction: int
    bias: int

    @property
    def max_exp(self):
        return (1 << self.exponent) - 1

    @property
    def infinity(self):
        return self.max_exp << self.fraction

    @property
    def quiet_nan(self):
        return self.infinity | (1 << (self.fraction - 1))


BINARY16 = Format(16, 5, 10, 15)
BINARY16_BFLOAT = Format(16, 8, 7, 127)
BINARY32 = Format(32, 8, 23, 127)
FORMATS = {16: BINARY16, 32: BINARY32}
EXP_WORK_BITS = 12


def _format(width):
    if width not in FORMATS:
        raise ValueError("supported IEEE formats are binary16 and binary32")
    return FORMATS[width]


def _all(b, bits):
    return b.inv(b.nonzero([b.inv(bit) for bit in bits]))


def _zero(b, bits):
    return b.inv(b.nonzero(bits))


def _select_bit(b, flag, yes, no):
    return b.select_bit(flag, yes, no)


def _decode(b, word, fmt):
    if len(word) != fmt.bits:
        raise ValueError("operand width does not match IEEE format")
    frac = word[:fmt.fraction]
    exponent = word[fmt.fraction : fmt.fraction + fmt.exponent]
    sign = word[-1]
    exp_zero = _zero(b, exponent)
    exp_max = _all(b, exponent)
    frac_nonzero = b.nonzero(frac)
    return {
        "sign": sign,
        "significand": frac + [b.inv(exp_zero)],
        "effective_exponent": b.select(exp_zero, b.const(1, fmt.exponent), exponent),
        "nan": b.and_(exp_max, frac_nonzero),
        "infinity": b.and_(exp_max, b.inv(frac_nonzero)),
        "zero": b.and_(exp_zero, b.inv(frac_nonzero)),
    }


def _left_shift(b, word, amount):
    result = word
    for bit, power in enumerate(amount):
        distance = 1 << bit
        shifted = [ZERO] * distance + result[: len(result) - distance]
        result = b.select(power, shifted, result)
    return result


def _right_shift(b, word, amount):
    result = word
    low_bits = len(word).bit_length()
    for bit, power in enumerate(amount[:low_bits]):
        distance = 1 << bit
        shifted = result[distance:] + [ZERO] * min(distance, len(word))
        result = b.select(power, shifted, result)
    if len(amount) > low_bits:
        result = b.select(b.nonzero(amount[low_bits:]), [ZERO] * len(word), result)
    return result


def _leading_position(b, word):
    width = len(word).bit_length()
    position = [ZERO] * width
    found = ZERO
    for i in reversed(range(len(word))):
        first = b.and_(word[i], b.inv(found))
        for j in range(width):
            if i & (1 << j):
                position[j] = b.or_(position[j], first)
        found = b.or_(found, word[i])
    return b.resize(position, EXP_WORK_BITS, signed=False)


def _round_to_format(b, magnitude, scale, sign, fmt, extra_sticky=ZERO):
    """Round exact ``magnitude * 2**scale`` to one IEEE destination format."""
    if len(scale) != EXP_WORK_BITS:
        raise ValueError("unexpected exponent work width")
    fraction = fmt.fraction
    position = _leading_position(b, magnitude)
    exponent = b.add(position, scale)
    emin = b.const(1 - fmt.bias, EXP_WORK_BITS)
    subnormal = b.slt(exponent, emin)
    target_exp = b.select(subnormal, emin, exponent)
    shift = b.sub(b.sub(target_exp, b.const(fraction, EXP_WORK_BITS)), scale)
    truncated = _right_shift(b, magnitude, shift)[: fraction + 2]

    # The bit immediately below the retained LSB is the guard bit. Every
    # lower bit contributes to sticky; this also handles gradual underflow.
    guard = ZERO
    sticky = ZERO
    lower_nonzero = ZERO
    for distance in range(1, len(magnitude) + 1):
        equal = _zero(b, [b.xor(bit, constant)
                          for bit, constant in zip(shift, b.const(distance, EXP_WORK_BITS))])
        guard = b.or_(guard, b.and_(equal, magnitude[distance - 1]))
        sticky = b.or_(sticky, b.and_(equal, lower_nonzero))
        lower_nonzero = b.or_(lower_nonzero, magnitude[distance - 1])
    sticky = b.or_(sticky, extra_sticky)
    round_up = b.and_(guard, b.or_(sticky, truncated[0]))
    rounded = b.add(truncated, [round_up] + [ZERO] * (fraction + 1))

    carry = rounded[fraction + 1]
    biased = b.add(target_exp, b.const(fmt.bias, EXP_WORK_BITS))
    biased = b.add(biased, [carry] + [ZERO] * (EXP_WORK_BITS - 1))
    overflow = b.inv(b.slt(biased, b.const(fmt.max_exp, EXP_WORK_BITS)))
    underflow = b.and_(subnormal, b.inv(rounded[fraction]))
    exp_field = b.select(underflow, [ZERO] * fmt.exponent, biased[: fmt.exponent])
    frac_field = b.select(carry, rounded[1 : fraction + 1], rounded[:fraction])
    finite = frac_field + exp_field + [sign]
    finite = b.select(overflow, b.const(fmt.infinity, fmt.bits)[:-1] + [sign], finite)
    return b.select(_zero(b, magnitude), [ZERO] * (fmt.bits - 1) + [sign], finite)


def _special(b, finite, sign, fmt, nan, infinity):
    infinite = b.const(fmt.infinity, fmt.bits)[:-1] + [sign]
    return b.select(nan, b.const(fmt.quiet_nan, fmt.bits), b.select(infinity, infinite, finite))


def add(b: Boolean, a, c):
    """Bit-exact binary16/binary32 add, including subnormals and signed zero."""
    fmt = _format(len(a))
    if len(c) != fmt.bits:
        raise ValueError("floating-point operand widths differ")
    left, right = _decode(b, a, fmt), _decode(b, c, fmt)
    ea, ec = left["effective_exponent"], right["effective_exponent"]
    smaller = b.select(b.ult(ea, ec), ea, ec)
    da, dc = b.sub(ea, smaller), b.sub(ec, smaller)
    width = 2 * fmt.fraction + fmt.max_exp
    sa = [ZERO] * fmt.fraction + left["significand"]
    sc = [ZERO] * fmt.fraction + right["significand"]
    ma = _left_shift(b, b.resize(sa, width, signed=False), da)
    mc = _left_shift(b, b.resize(sc, width, signed=False), dc)
    same_sign = b.inv(b.xor(left["sign"], right["sign"]))
    less = b.ult(ma, mc)
    larger = b.select(less, mc, ma)
    lesser = b.select(less, ma, mc)
    magnitude = b.select(same_sign, b.add(ma, mc), b.sub(larger, lesser))
    sign = _select_bit(b, same_sign, left["sign"],
                       _select_bit(b, less, right["sign"], left["sign"]))
    sign = b.and_(sign, b.or_(same_sign, b.nonzero(magnitude)))
    scale = b.sub(
        b.resize(smaller, EXP_WORK_BITS, signed=False),
        b.const(fmt.bias + 2 * fmt.fraction, EXP_WORK_BITS),
    )
    finite = _round_to_format(b, magnitude, scale, sign, fmt)
    invalid = b.and_(b.and_(left["infinity"], right["infinity"]),
                     b.xor(left["sign"], right["sign"]))
    nan = b.or_(b.or_(left["nan"], right["nan"]), invalid)
    inf = b.or_(left["infinity"], right["infinity"])
    inf_sign = _select_bit(b, left["infinity"], left["sign"], right["sign"])
    return _special(b, finite, inf_sign, fmt, nan, inf)


def subtract(b: Boolean, a, c):
    """Bit-exact subtraction with the sign of the second operand reversed."""
    if len(a) != len(c):
        raise ValueError("floating-point operand widths differ")
    return add(b, a, c[:-1] + [b.inv(c[-1])])


def multiply(b: Boolean, a, c):
    """Bit-exact binary16/binary32 multiply with nearest-even rounding."""
    fmt = _format(len(a))
    if len(c) != fmt.bits:
        raise ValueError("floating-point operand widths differ")
    left, right = _decode(b, a, fmt), _decode(b, c, fmt)
    sign = b.xor(left["sign"], right["sign"])
    width = 2 * (fmt.fraction + 1)
    sa = b.resize(left["significand"], width, signed=False)
    sc = b.resize(right["significand"], width, signed=False)
    magnitude = [ZERO] * fmt.fraction + b.mul(sa, sc)
    exponents = b.add(
        b.resize(left["effective_exponent"], EXP_WORK_BITS, signed=False),
        b.resize(right["effective_exponent"], EXP_WORK_BITS, signed=False),
    )
    scale = b.sub(exponents, b.const(2 * fmt.bias + 3 * fmt.fraction, EXP_WORK_BITS))
    finite = _round_to_format(b, magnitude, scale, sign, fmt)
    invalid = b.or_(b.and_(left["infinity"], right["zero"]),
                    b.and_(right["infinity"], left["zero"]))
    nan = b.or_(b.or_(left["nan"], right["nan"]), invalid)
    inf = b.or_(left["infinity"], right["infinity"])
    return _special(b, finite, sign, fmt, nan, inf)


def divide(b: Boolean, a, c):
    """Bit-exact binary16/binary32 division with nearest-even rounding."""
    fmt = _format(len(a))
    if len(c) != fmt.bits:
        raise ValueError("floating-point operand widths differ")
    left, right = _decode(b, a, fmt), _decode(b, c, fmt)
    sign = b.xor(left["sign"], right["sign"])
    precision = 2 * fmt.fraction + 4
    width = 3 * fmt.fraction + 5
    numerator = [ZERO] * precision + left["significand"]
    numerator = b.resize(numerator, width, signed=False)
    denominator = b.resize(right["significand"], width, signed=False)
    quotient, remainder = b.udiv(numerator, denominator)
    magnitude = [ZERO] * fmt.fraction + quotient
    ea = b.resize(left["effective_exponent"], EXP_WORK_BITS, signed=False)
    ec = b.resize(right["effective_exponent"], EXP_WORK_BITS, signed=False)
    scale = b.sub(b.sub(ea, ec),
                  b.const(precision + fmt.fraction, EXP_WORK_BITS))
    finite = _round_to_format(b, magnitude, scale, sign, fmt,
                              extra_sticky=b.nonzero(remainder))
    signed_zero = [ZERO] * (fmt.bits - 1) + [sign]
    finite = b.select(b.or_(left["zero"], right["infinity"]), signed_zero, finite)
    invalid = b.or_(b.and_(left["zero"], right["zero"]),
                    b.and_(left["infinity"], right["infinity"]))
    nan = b.or_(b.or_(left["nan"], right["nan"]), invalid)
    inf = b.or_(left["infinity"], right["zero"])
    return _special(b, finite, sign, fmt, nan, inf)


def square_root(b: Boolean, word):
    """Correctly rounded IEEE square root, including subnormal inputs."""
    fmt = _format(len(word))
    decoded = _decode(b, word, fmt)
    exponent = b.resize(decoded["effective_exponent"], EXP_WORK_BITS, signed=False)
    power = b.sub(exponent, b.const(fmt.bias + fmt.fraction, EXP_WORK_BITS))
    precision = fmt.fraction + 4
    wide = [ZERO] * (2 * precision) + decoded["significand"] + [ZERO]
    radicand = b.select(power[0], [ZERO] + wide[:-1], wide)
    root, remainder = b.isqrt_with_remainder(radicand)
    # Arithmetic division by two rounds the signed power toward -infinity.
    half_power = power[1:] + [power[-1]]
    scale = b.sub(half_power, b.const(precision + fmt.fraction, EXP_WORK_BITS))
    finite = _round_to_format(
        b, [ZERO] * fmt.fraction + root, scale, decoded["sign"], fmt,
        extra_sticky=b.nonzero(remainder),
    )
    negative_nonzero = b.and_(decoded["sign"], b.inv(decoded["zero"]))
    nan = b.or_(decoded["nan"], negative_nonzero)
    return _special(b, finite, decoded["sign"], fmt, nan, decoded["infinity"])


def reciprocal_sqrt(b: Boolean, word):
    """Deterministic ``1 / round(sqrt(x))``; not a CUDA rsqrt intrinsic."""
    fmt = _format(len(word))
    one = b.const(fmt.bias << fmt.fraction, fmt.bits)
    return divide(b, one, square_root(b, word))


def less_than(b: Boolean, a, c):
    """IEEE ordered less-than; NaNs and either ordering of signed zero are false."""
    fmt = _format(len(a))
    if len(c) != fmt.bits:
        raise ValueError("floating-point operand widths differ")
    left, right = _decode(b, a, fmt), _decode(b, c, fmt)
    negative = left["sign"]
    same_sign = b.inv(b.xor(negative, right["sign"]))
    ordered = _select_bit(
        b, same_sign,
        _select_bit(b, negative, b.ult(c, a), b.ult(a, c)),
        negative,
    )
    either_nan = b.or_(left["nan"], right["nan"])
    both_zero = b.and_(left["zero"], right["zero"])
    return b.and_(ordered, b.inv(b.or_(either_nan, both_zero)))


def _constant(value, fmt):
    code = "<e" if fmt.bits == 16 else "<f"
    raw = struct.unpack("<H" if fmt.bits == 16 else "<I", struct.pack(code, value))[0]
    return Boolean.const(raw, fmt.bits)


def _exp_polynomial(b, x, degree):
    result = _constant(1 / math.factorial(degree), BINARY32)
    for power in reversed(range(degree)):
        result = add(b, multiply(b, result, x),
                     _constant(1 / math.factorial(power), BINARY32))
    return result


def exp_approx(b: Boolean, word):
    """Specified FP32 polynomial exp, rounded to the input format.

    The near path uses degree-12 Taylor on [-1,1]. Outside that interval a
    degree-8 Taylor on x/256 is squared eight times. This is deliberately an
    approximation, not a claim to match a CUDA libdevice exponential.
    """
    fmt = _format(len(word))
    x = cast(b, word, 32) if fmt.bits == 16 else word
    near = _exp_polynomial(b, x, 12)
    reduced = multiply(b, x, _constant(1 / 256, BINARY32))
    far = _exp_polynomial(b, reduced, 8)
    for _ in range(8):
        far = multiply(b, far, far)
    outside = b.or_(less_than(b, x, _constant(-1, BINARY32)),
                    less_than(b, _constant(1, BINARY32), x))
    result = b.select(outside, far, near)
    upper = 12 if fmt.bits == 16 else 89
    lower = -18 if fmt.bits == 16 else -105
    result = b.select(less_than(b, _constant(upper, BINARY32), x),
                      b.const(BINARY32.infinity, 32), result)
    result = b.select(less_than(b, x, _constant(lower, BINARY32)),
                      b.const(0, 32), result)
    decoded = _decode(b, word, fmt)
    result = b.select(decoded["infinity"],
                      b.select(decoded["sign"], b.const(0, 32),
                               b.const(BINARY32.infinity, 32)), result)
    result = b.select(decoded["nan"], b.const(BINARY32.quiet_nan, 32), result)
    return cast(b, result, 16) if fmt.bits == 16 else result


def silu_approx(b: Boolean, word):
    """SiLU as x / (1 + exp_approx(-x)), in the input precision."""
    fmt = _format(len(word))
    negative = word[:-1] + [b.inv(word[-1])]
    one = b.const(fmt.bias << fmt.fraction, fmt.bits)
    return divide(b, word, add(b, one, exp_approx(b, negative)))


def cast(b: Boolean, word, target_width: int):
    """Correctly rounded binary16 <-> binary32 conversion."""
    source = _format(len(word))
    target = _format(target_width)
    return _cast_format(b, word, source, target)


def _cast_format(b: Boolean, word, source: Format, target: Format):
    if len(word) != source.bits:
        raise ValueError("operand width does not match source format")
    if source == target:
        return list(word)
    decoded = _decode(b, word, source)
    magnitude = [ZERO] * target.fraction + decoded["significand"]
    scale = b.sub(
        b.resize(decoded["effective_exponent"], EXP_WORK_BITS, signed=False),
        b.const(source.bias + source.fraction + target.fraction, EXP_WORK_BITS),
    )
    finite = _round_to_format(b, magnitude, scale, decoded["sign"], target)
    return _special(b, finite, decoded["sign"], target,
                    decoded["nan"], decoded["infinity"])


def bfloat_to_float(b: Boolean, word):
    """Exact BF16-to-FP32 conversion of raw qubit registers."""
    return _cast_format(b, word, BINARY16_BFLOAT, BINARY32)


def float_to_bfloat(b: Boolean, word):
    """Round FP32 to BF16 using round-to-nearest, ties-to-even."""
    return _cast_format(b, word, BINARY32, BINARY16_BFLOAT)
