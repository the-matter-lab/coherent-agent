"""Emit a coherent, gate-level OpenQASM 3 circuit for one IEEE scalar op."""

import hashlib
import json
from pathlib import Path

from .boolean import Boolean
from . import float as ieee


OPERATIONS = {
    "add": ieee.add,
    "subtract": ieee.subtract,
    "multiply": ieee.multiply,
    "divide": ieee.divide,
    "square_root": ieee.square_root,
    "reciprocal_sqrt": ieee.reciprocal_sqrt,
    "less_than": ieee.less_than,
    "exp_approx": ieee.exp_approx,
    "silu_approx": ieee.silu_approx,
    "cast": ieee.cast,
}


def build_float_operator(op, input_width, output_width=None):
    """Return an input-independent X/CX/CCX compute-copy-uncompute circuit."""
    if op not in OPERATIONS:
        raise ValueError(f"unsupported floating-point operation: {op}")
    ieee._format(input_width)
    output_width = (1 if op == "less_than" else input_width) if output_width is None else output_width
    if op != "less_than":
        ieee._format(output_width)
    elif output_width != 1:
        raise ValueError("ordered comparison has one output bit")
    if op not in ("cast", "less_than") and output_width != input_width:
        raise ValueError("binary floating-point arithmetic keeps its input width")
    unary = op in ("cast", "square_root", "reciprocal_sqrt", "exp_approx", "silu_approx")
    input_bits = input_width if unary else 2 * input_width
    scratch_base = input_bits + output_width
    builder = Boolean(scratch_base)
    a = list(range(input_width))
    if op == "cast":
        result = ieee.cast(builder, a, output_width)
    elif unary:
        result = OPERATIONS[op](builder, a)
    else:
        other = list(range(input_width, input_bits))
        result = OPERATIONS[op](builder, a, other)
    if op == "less_than":
        result = [result]
    gates, scratch = builder.synthesize(
        result, list(range(input_bits, scratch_base))
    )
    return {
        "operation": op,
        "input_width": input_width,
        "output_width": output_width,
        "input_qubits": input_bits,
        "output_qubits": output_width,
        "scratch_base": scratch_base,
        "scratch_peak": scratch,
        "total_qubits": scratch_base + scratch,
        "gate_count": len(gates),
    }, gates


def write_float_qasm(op, input_width, path, output_width=None):
    """Write the full unitary QASM and a resource manifest beside it."""
    manifest, gates = build_float_operator(op, input_width, output_width)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with path.open("wb") as stream:
        def write(line):
            payload = line.encode("ascii")
            stream.write(payload)
            digest.update(payload)

        write('OPENQASM 3.0;\ninclude "stdgates.inc";\n')
        write(f"qubit[{manifest['total_qubits']}] q;\n")
        write("// Inputs are unchanged; output is XOR-written; scratch ends at zero.\n")
        for gate, *wires in gates:
            if len(set(wires)) != len(wires):
                raise AssertionError(f"aliased gate operands: {gate} {wires}")
            write(f"{gate} " + ", ".join(f"q[{wire}]" for wire in wires) + ";\n")
    manifest["qasm_sha256"] = digest.hexdigest()
    manifest["semantics"] = (
        "IEEE binary16/binary32 roundTiesToEven; canonical quiet NaN; "
        "phase-free coherent XOR embedding"
    )
    path.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
