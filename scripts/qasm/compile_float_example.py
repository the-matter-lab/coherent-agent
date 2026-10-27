"""Compile a small coherent floating-point expression to OpenQASM 3."""

import argparse

from qllm_compiler.compiler.mini_float import FloatProgram


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", help="output .qasm path")
    args = parser.parse_args()

    program = FloatProgram()
    x = program.input("x", 16)
    y = program.input("y", 16)
    score = (x + y) * y
    program.mark_output(score)
    manifest = program.write_qasm(args.output)
    for key in ("input_qubits", "retained_ancilla_qubits", "output_qubits",
                "scratch_peak", "total_qubits", "gate_count"):
        print(f"{key}: {manifest[key]}")


if __name__ == "__main__":
    main()
