import itertools
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from scripts.qasm.compile_nanogpt_qasm import tiny_model, verifier_executable, verify_qasm

from qllm_compiler.compiler.count_pass import count_forward
from qllm_compiler.compiler.qasm import compile_qasm


class QasmPipelineTest(unittest.TestCase):
    def test_complete_two_layer_two_head_transformer(self):
        model = tiny_model()
        model.cfg.L, model.cfg.n_head = 2, 2
        for key, value in list(model.p.items()):
            if key.startswith("transformer.h.0."):
                model.p[key.replace("transformer.h.0.", "transformer.h.1.")] = (
                    value.copy()
                )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "full.qasm"
            manifest = compile_qasm(
                model.cfg, model.p, model.luts, 2, output, workers=2
            )
            self.assertEqual(
                manifest["retained_ancillas"],
                count_forward(model.cfg, 2).totals()["retained_register_bits"],
            )
            report = verify_qasm(
                model,
                output,
                manifest,
                [list(x) for x in itertools.product(range(4), repeat=2)],
            )
            self.assertTrue(report["all_intermediates_match"])
            self.assertTrue(report["inverse_verified"])

    def test_tiny_transformer_width_matches_reported_counts(self):
        # The appendix and output/qasm/tiny_T2.manifest.json report these.
        model = tiny_model()
        with tempfile.TemporaryDirectory() as directory:
            manifest = compile_qasm(
                model.cfg, model.p, model.luts, 2, Path(directory) / "tiny.qasm"
            )
        self.assertEqual(manifest["retained_ancillas"], 23_451)
        self.assertEqual(manifest["total_qubits"], 72_986)
        self.assertEqual(
            manifest["retained_ancillas"],
            count_forward(model.cfg, 2).totals()["retained_register_bits"],
        )

    def test_reference_openqasm_parser_on_exported_embedding(self):
        import openqasm3

        model = tiny_model()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "embedding.qasm"
            manifest = compile_qasm(
                model.cfg, model.p, model.luts, 2, output, through="embed/token"
            )
            ast = openqasm3.parse(output.read_text())
            self.assertEqual(ast.version, "3.0")
            report = verify_qasm(model, output, manifest, [[0, 1], [2, 3]])
            self.assertEqual(report["gate_count"], manifest["gate_count"])

    def test_independent_verifier_rejects_wrong_and_malformed_gates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            initial, expected, qasm = root / "in.bin", root / "out.bin", root / "c.qasm"
            np.array([2], dtype="<u8").tofile(initial)
            np.array([2, 2], dtype="<u8").tofile(expected)
            header = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[3] q;\n'
            ending = "// checkpoint 0 1 1\n"
            good = "cx q[0], q[1];\n"
            cases = {
                "correct": (good, True),
                "wrong_output": (good + "x q[1];\n", False),
                "dirty_scratch": (good + "x q[2];\n", False),
                "dirty_after_checkpoint": (good + ending + "x q[2];\n", False),
                "out_of_range": ("x q[3];\n", False),
                "index_truncation": ("x q[4294967297];\n", False),
                "index_overflow": ("x q[18446744073709551617];\n", False),
                "negative_index": ("x q[-1];\n", False),
                "incomplete_operand": ("x q[\n", False),
                "alias": ("cx q[0], q[0];\n", False),
                "relative_phase": (good + "z q[1];\n", False),
                "measurement": (good + "measure q[0];\n", False),
                "missing_semicolon": ("cx q[0], q[1]\n", False),
                "extra_content": (good.rstrip() + " x q[1];\n", False),
            }
            for name, (body, passed) in cases.items():
                with self.subTest(name=name):
                    qasm.write_text(
                        header
                        + body
                        + ("" if name == "dirty_after_checkpoint" else ending)
                    )
                    result = subprocess.run(
                        [
                            str(verifier_executable()),
                            str(qasm),
                            str(initial),
                            str(expected),
                            "2",
                        ],
                        check=False,
                        text=True,
                        capture_output=True,
                    )
                    self.assertEqual(
                        result.returncode == 0, passed, result.stdout + result.stderr
                    )


if __name__ == "__main__":
    unittest.main()
