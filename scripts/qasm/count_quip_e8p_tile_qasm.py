"""Stream compiled gates for one checkpoint-derived 16x64 E8P12 tile.

The gate sequence is not written to disk. This is not the full 4096-column
projection or complete 7B forward pass.
"""

import argparse
import json
from pathlib import Path

from qllm_compiler.compiler.e8p_branch import count_e8p_tile
from qllm_compiler.compiler.mini_float import FloatProgram


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tile", default="results/quip/quip_e8p_model_tile_T5.json")
    parser.add_argument("--output", default="results/quip/quip_e8p_tile_qasm_branch_diff.json")
    parser.add_argument("--first-row-only", action="store_true")
    parser.add_argument("--fast", action="store_true",
                        help="evaluate the same named float nodes numerically")
    args = parser.parse_args()

    capture = json.loads(Path(args.tile).read_text())
    if len(capture["input_fp16_bits"]) != 2 or any(len(row) != 64 for row in capture["input_fp16_bits"]):
        raise ValueError("expected two 64-element FP16 tile inputs")
    selected = (0,) if args.first_row_only else range(16)
    if args.fast:
        summary = count_e8p_tile(
            *capture["input_fp16_bits"], capture["packed_words"],
            capture["grid_packed_abs"], 16, 64, selected_rows=selected,
        )
        report = {
            "input_qubits": summary["input_bits"],
            "retained_ancilla_qubits": summary["retained_ancilla_bits"],
            "differing_ancilla_bits": summary["differing_ancilla_bits"],
            "output_qubits": summary["output_bits"],
            "differing_output_bits": summary["output_differing_bits"],
            "by_opcode": summary,
        }
    else:
        program = FloatProgram()
        inputs = [program.input(f"x{index}", 16) for index in range(64)]
        outputs = program.e8p_linear(
            inputs, capture["packed_words"], capture["grid_packed_abs"],
            rows=16, selected_rows=selected, output_width=16,
        )
        for output in outputs:
            program.mark_output(output)
        cases = [
            {value.name: raw for value, raw in zip(inputs, branch)}
            for branch in capture["input_fp16_bits"]
        ]
        report = program.compare_basis_inputs(*cases)
    report.update({
        "model": capture["model"],
        "source_revision": capture["source_revision"],
        "prompts": capture["prompts"],
        "token_ids": capture["token_ids"],
        "scope": ("first output row" if args.first_row_only else "all 16 output rows")
                 + " of first layer QKV E8P12, first 64 input columns, differing token",
        "tile": capture["tile"],
        "arithmetic_specification": "sequential FP32 dot, then FP16 cast",
        "execution": ("sequential float32 semantic evaluation of named gate nodes"
                      if args.fast else "streamed the same X/CX/CCX gate generator used by the QASM exporter"),
        "not_full_model": True,
    })
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n")
    keys = ("scope", "input_qubits", "retained_ancilla_qubits",
            "differing_ancilla_bits", "output_qubits", "differing_output_bits",
            "scratch_peak", "total_qubits", "gate_count", "not_full_model")
    print(json.dumps({key: report[key] for key in keys if key in report}, indent=2))
    print(target)


if __name__ == "__main__":
    main()
