"""Check the scientific-notation formatter used for generated paper values."""

from scripts.paper.build_cached_result_table import scientific


def test_plain_values():
    assert scientific(3.4325688294912e13) == r"3.43\times10^{13}"
    assert scientific(1e12) == r"1.00\times10^{12}"
    assert scientific(9.994e12) == r"9.99\times10^{12}"


def test_mantissa_carry_bumps_exponent():
    assert scientific(9.996e12) == r"1.00\times10^{13}"
    assert scientific(99_960) == r"1.00\times10^{5}"
    assert scientific(9.9996e3, decimals=3) == r"1.000\times10^{4}"
