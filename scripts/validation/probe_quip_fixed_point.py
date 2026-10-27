"""Probe exact E8P fixed-point accumulation on a captured 16x64 model tile.

This is a feasibility experiment, not a new full-model inference count.
One complete row is executed and inverted as X/CX/CCX gates, including the
FP16-to-fixed conversion, integer updates, FP16 rounding and FP32 recast.
"""

import argparse
import gzip
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[2]
from qllm_compiler.compiler.boolean import Boolean, ZERO
from qllm_compiler.compiler import float as ieee
from qllm_compiler.compiler.e8p import decode_e8p_index_bits, decompress_packed_e8p_bits
from qllm_compiler.compiler.e8p_branch import count_e8p_tile


def half(word):
    return struct.unpack("<e", struct.pack("<H", word))[0]


def fixed(word):
    exponent, fraction = (word >> 10) & 31, word & 1023
    if exponent == 31:
        raise ValueError("the fixed-point contract requires finite FP16 inputs")
    magnitude = fraction if exponent == 0 else (1024 + fraction) << (exponent - 1)
    return -magnitude if word >> 15 else magnitude


def output_half(integer):
    # For a finite FP16 result, |integer| < 2^43, so conversion to binary64
    # is exact. Larger integers necessarily overflow FP16 after 2^-26 scaling.
    try:
        return struct.unpack("<H", struct.pack("<e", integer * 2.**-26))[0]
    except OverflowError:
        return 0xfc00 if integer < 0 else 0x7c00


def recast(word):
    return struct.unpack("<I", struct.pack("<f", half(word)))[0]


def conversion_gates(source, target, base):
    builder = Boolean(base)
    decoded = ieee._decode(builder, source, ieee.BINARY16)
    shift = builder.sub(decoded["effective_exponent"], builder.const(1, 5))
    magnitude = ieee._left_shift(builder, builder.resize(decoded["significand"], 41, False), shift)
    signed = builder.select(source[-1], builder.neg(magnitude), magnitude)
    return builder.synthesize(signed, target)


def update_gates(source, accumulator, base, shift, negative):
    operand = [ZERO] * shift + source
    operand = Boolean.resize(operand, 64, True)
    temporary = list(range(base, base + 64))
    first = Boolean(base + 64)
    result = first.sub(accumulator, operand) if negative else first.add(accumulator, operand)
    forward, a = first.synthesize(result, temporary)
    swaps = []
    for x, y in zip(accumulator, temporary):
        swaps.extend((("cx", x, y), ("cx", y, x), ("cx", x, y)))
    second = Boolean(base + 64)
    old = second.add(accumulator, operand) if negative else second.sub(accumulator, operand)
    backward, b = second.synthesize(old, temporary)
    return forward + swaps + backward, 64 + max(a, b)


def rounding_gates(source, target, base):
    builder = Boolean(base)
    magnitude = builder.select(source[-1], builder.neg(source), source)
    result = ieee._round_to_format(builder, magnitude,
                                  builder.const(-26, ieee.EXP_WORK_BITS), source[-1], ieee.BINARY16)
    return builder.synthesize(result, target)


def recast_gates(source, target, base):
    builder = Boolean(base)
    return builder.synthesize(ieee.cast(builder, source, 32), target)


def gate_row(branches, coefficients):
    k = len(coefficients)
    inputs = [list(range(16 * i, 16 * (i + 1))) for i in range(k)]
    fixed_words = [list(range(16 * k + 41 * i, 16 * k + 41 * (i + 1))) for i in range(k)]
    accumulator = list(range(57 * k, 57 * k + 64))
    destination = list(range(57 * k + 64, 57 * k + 80))
    recast_word = list(range(57 * k + 80, 57 * k + 112))
    base = 57 * k + 112
    operations = [(conversion_gates, (x, y, base)) for x, y in zip(inputs, fixed_words)]
    for source, coefficient in zip(fixed_words, coefficients):
        for shift in range(abs(coefficient).bit_length()):
            if (abs(coefficient) >> shift) & 1:
                operations.append((update_gates, (source, accumulator, base, shift, coefficient < 0)))
    operations += [(rounding_gates, (accumulator, destination, base)),
                   (recast_gates, (destination, recast_word, base))]
    state = bytearray(base)
    for lane, branch in enumerate(branches):
        for source, word in zip(inputs, branch):
            for bit, wire in enumerate(source):
                state[wire] |= ((word >> bit) & 1) << lane
    initial = state.copy()
    peak = count = 0

    def apply(gates):
        for opcode, *wires in gates:
            if opcode == "x":
                state[wires[0]] ^= 3
            elif opcode == "cx":
                state[wires[1]] ^= state[wires[0]]
            elif opcode == "ccx":
                state[wires[2]] ^= state[wires[0]] & state[wires[1]]
            else:
                raise AssertionError(opcode)

    def read(wires, lane):
        return sum(((state[wire] >> lane) & 1) << bit for bit, wire in enumerate(wires))

    for function, args in operations:
        gates, scratch = function(*args)
        if scratch > peak:
            state.extend(bytes(scratch - peak))
            peak = scratch
        apply(gates)
        count += len(gates)
        assert not any(state[base:])
    for lane, branch in enumerate(branches):
        integers = [fixed(word) for word in branch]
        assert [read(word, lane) for word in fixed_words] == [x & ((1 << 41) - 1) for x in integers]
        total = sum(x * w for x, w in zip(integers, coefficients))
        assert read(accumulator, lane) == total & ((1 << 64) - 1)
        assert read(destination, lane) == output_half(total)
        assert read(recast_word, lane) == recast(output_half(total))
    differing = sum(word in (1, 2) for word in state[16 * k:base])
    for function, args in reversed(operations):
        apply(reversed(function(*args)[0]))
    assert state == initial + bytes(peak)
    return {"retained_bits": 41 * k + 112, "differing_bits": differing,
            "gate_count": count, "clean_scratch_peak": peak, "inverse_restores_inputs": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    capture = json.loads((ROOT / "results/quip/quip_e8p_model_tile_T5.json").read_text())
    grid = capture["grid_packed_abs"]
    alphabet = {half(word) for index in range(65536) for word in decode_e8p_index_bits(index, grid)}
    assert all(value * 4 == int(value * 4) for value in alphabet)
    with gzip.open(ROOT / "results/runs/cached-scalar-20260925-quip-storage/quip_cached_scalar.json.gz", "rt") as stream:
        report = json.load(stream)
    dimensions = sorted({row["columns"] for step in report["steps"] for row in step["records"]
                         if row["operator"].endswith("/E8P")})
    worst = int(65504 * 2**24) * int(4 * max(map(abs, alphabet))) * max(dimensions)
    assert worst < 2**63
    weights = decompress_packed_e8p_bits(capture["packed_words"], grid, 16, 64)
    coefficients = [[int(4 * half(word)) for word in row] for row in weights]
    branches = capture["input_fp16_bits"]
    integers = [[fixed(word) for word in branch] for branch in branches]
    sums = [[sum(x * w for x, w in zip(branch, row)) for row in coefficients] for branch in integers]
    halves = [[output_half(value) for value in branch] for branch in sums]
    casts = [[recast(word) for word in branch] for branch in halves]
    difference = lambda values, width: sum(((a ^ b) & ((1 << width) - 1)).bit_count() for a, b in zip(*values))
    new_total = 64 * 41 + 16 * (64 + 16 + 32)
    new_diff = difference(integers, 41) + difference(sums, 64) + difference(halves, 16) + difference(casts, 32)
    old = count_e8p_tile(*branches, capture["packed_words"], grid, 16, 64)
    # This probe includes both FP16 output and FP32 recast, as the cached ledger does.
    old_total = old["retained_ancilla_bits"] + 16 * 48
    import numpy as np
    dense_halves = []
    for branch in branches:
        outputs = []
        for row in weights:
            products = np.asarray(branch, dtype=np.uint16).view(np.float16).astype(np.float32) * np.asarray(row, dtype=np.uint16).view(np.float16).astype(np.float32)
            total = products[0]
            for value in products[1:]:
                total = np.float32(total + value)
            outputs.append(int(np.asarray(total, dtype=np.float16).view(np.uint16)))
        dense_halves.append(outputs)
    dense_casts = [[recast(word) for word in branch] for branch in dense_halves]
    old_diff = old["differing_ancilla_bits"] + old["output_differing_bits"] + difference(dense_casts, 32)
    assert all(np.isfinite(half(word)) for branch in halves for word in branch)
    gate = gate_row(branches, coefficients[0])
    first_diff = difference(integers, 41) + difference([[branch[0]] for branch in sums], 64)
    first_diff += difference([[branch[0]] for branch in halves], 16) + difference([[branch[0]] for branch in casts], 32)
    assert gate["differing_bits"] == first_diff
    result = {"scope": "captured 16x64 E8P tile only; not a full-model count",
              "model": capture["model"], "source_revision": capture["source_revision"],
              "capture_prompts": capture["prompts"], "module": capture["module"],
              "coefficient_alphabet": sorted(alphabet), "quarter_integer_codebook_verified": True,
              "model_inner_dimensions": dimensions, "worst_case_accumulator_magnitude": worst,
              "minimum_signed_bits_for_bound": worst.bit_length() + 1,
              "implementation_accumulator_bits": 64, "input_conversion_bits": 41,
              "fp16_outputs_matching_dense": sum(a == b for a, b in zip(sum(halves, []), sum(dense_halves, []))),
              "fp16_output_comparisons": 32, "dense_retained_bits": old_total, "fixed_retained_bits": new_total,
              "dense_differing_bits": old_diff, "fixed_differing_bits": new_diff,
              "first_row_gate_audit": gate,
              "limitations": "Hadamard, scales, other layers and full generated trajectories have not been converted or recounted. Different accumulation order may change full-model outputs."}
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
