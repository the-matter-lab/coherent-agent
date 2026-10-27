"""Export and independently verify actual OpenQASM without statevector simulation.

uv run --locked python scripts/qasm/compile_nanogpt_qasm.py

The model is a deterministic untrained fixed-point test fixture. Omit
--through to lower complete inference; progress reports emitted gate counts.
"""

import argparse
import hashlib
import itertools
import json
import subprocess
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
from qllm_compiler.compiler.qasm import compile_qasm, file_sha256
from qllm_compiler.config import QuantConfig
from qllm_compiler.quant_forward import QuantGPT, forward_program


def tiny_model():
    """Deterministic fixture covering a full block, all nonlinearities and argmax.

    Small activation/LUT widths, but the same 64-bit intermediate arithmetic
    and exactly the same forward_program as the trained nanoGPT.
    """
    c = QuantConfig(
        L=1,
        h=2,
        n_head=1,
        ffn=4,
        vocab=4,
        ctx=2,
        b_w=4,
        b_a=4,
        b_logits=8,
        frac_w=1,
        frac_a=1,
        b_prob=6,
        frac_prob=3,
        frac_lut=4,
        lut_in_bits=4,
    )
    m = QuantGPT(c)
    rng = np.random.default_rng(731)
    m.p = {
        "transformer.wte.weight": np.array(
            [[-3, 2], [2, -1], [1, 3], [-2, -3]], dtype=np.int64
        ),
        "transformer.wpe.weight": np.array([[1, -1], [-1, 1]], dtype=np.int64),
    }
    for name in ["transformer.ln_f", "transformer.h.0.ln_1", "transformer.h.0.ln_2"]:
        m.p[name + ".weight"] = np.array([2, 3], dtype=np.int64)
        m.p[name + ".bias"] = np.array([0, 1], dtype=np.int64)
    for name, shape in [
        ("attn.c_attn", (2, 6)),
        ("attn.c_proj", (2, 2)),
        ("mlp.c_fc", (2, 4)),
        ("mlp.c_proj", (4, 2)),
    ]:
        m.p["transformer.h.0." + name + ".weight"] = rng.integers(
            -3, 4, shape, dtype=np.int64
        )
        m.p["transformer.h.0." + name + ".bias"] = rng.integers(
            -1, 2, shape[1], dtype=np.int64
        )
    m.build_luts()
    return m


def model_fingerprint(model):
    h = hashlib.sha256(json.dumps(asdict(model.cfg), sort_keys=True).encode())
    for group in (model.p, model.luts):
        for name in sorted(group):
            value = np.asarray(group[name], dtype="<i8")
            h.update(name.encode())
            h.update(str(value.shape).encode())
            h.update(value.tobytes())
    return h.hexdigest()


def verifier_executable():
    source = ROOT / "scripts/qasm/qasm_bit_verify.cpp"
    output = ROOT / "tmp/qasm/qasm_bit_verify"
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists() or output.stat().st_mtime < source.stat().st_mtime:
        subprocess.run(
            ["c++", "-std=c++17", "-O3", str(source), "-lz", "-o", str(output)],
            check=True,
        )
    return output


def verify_qasm(model, qasm, manifest, prompts):
    """All golden values come from the preexisting NumPy execution path."""
    if not 1 <= len(prompts) <= 64:
        raise ValueError("Each verification batch must contain 1..64 prompts")
    if file_sha256(qasm) != manifest["qasm_sha256"]:
        raise ValueError("QASM hash does not match manifest")
    inputs = np.zeros(manifest["input_qubits"], dtype="<u8")
    expected = np.zeros(manifest["scratch_base"], dtype="<u8")
    node_count = len(manifest["nodes"])
    for lane, prompt in enumerate(prompts):
        _, _, reference = forward_program(
            model.cfg,
            np.array(prompt),
            params=model.p,
            tables=model.luts,
            retain_values=True,
        )
        if len(prompt) != manifest["length"]:
            raise ValueError("Wrong prompt length")
        for i, value in enumerate(prompt):
            for bit in range(manifest["input_token_bits"]):
                inputs[i * manifest["input_token_bits"] + bit] |= np.uint64(
                    ((int(value) >> bit) & 1) << lane
                )
        for row, actual_row in zip(manifest["nodes"], reference.records[:node_count]):
            for key in ("name", "shape", "bits", "allocated_bits", "kind"):
                if row[key] != actual_row[key]:
                    raise AssertionError(f"Ledger mismatch: {row['name']} {key}")
            value = reference.values[row["name"]].reshape(-1).astype(np.uint64)
            planes = (
                (value[:, None] >> np.arange(row["bits"], dtype=np.uint64))
                & np.uint64(1)
            ).reshape(-1)
            expected[row["base"] : row["base"] + row["allocated_bits"]] |= (
                planes << np.uint64(lane)
            )
    expected[: len(inputs)] = inputs
    with tempfile.TemporaryDirectory(prefix="qasm-verify-") as directory:
        initial_path, expected_path = (
            Path(directory) / "initial.bin",
            Path(directory) / "expected.bin",
        )
        inputs.tofile(initial_path)
        expected.tofile(expected_path)
        start = time.monotonic()
        result = subprocess.run(
            [
                str(verifier_executable()),
                str(qasm),
                str(initial_path),
                str(expected_path),
                str(len(prompts)),
            ],
            check=True,
            text=True,
            capture_output=True,
        )
        report = json.loads(result.stdout)
        if (
            report["gate_count"] != manifest["gate_count"]
            or report["checkpoints"] != node_count
        ):
            raise AssertionError(
                "Serialized gate/checkpoint count differs from manifest"
            )
        report.update(seconds=time.monotonic() - start, prompts=prompts)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["tiny"], default="tiny")
    parser.add_argument("--length", type=int)
    parser.add_argument(
        "--through", help="Optional named register endpoint for a prefix export"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument(
        "--workers",
        type=int,
        help="Compilation processes (default 1)",
    )
    parser.add_argument(
        "--gzip",
        action="store_true",
        help="Store standard QASM text with gzip compression",
    )
    args = parser.parse_args()
    model = tiny_model()
    length = args.length or 2
    suffix = "_" + args.through.replace("/", "_") if args.through else ""
    output = (
        args.output
        or ROOT
        / f"output/qasm/{args.model}_T{length}{suffix}.qasm{'.gz' if args.gzip else ''}"
    )
    last_update = [0.0]

    def progress(i, n, name, gates):
        if time.monotonic() - last_update[0] > 15 or i == n:
            print(f"{i}/{n} {name}: {gates:,} gates", flush=True)
            last_update[0] = time.monotonic()

    if args.verify_only:
        manifest = json.loads(output.with_suffix(".manifest.json").read_text())
        if manifest.get("model_sha256") != model_fingerprint(model):
            raise ValueError("Manifest belongs to a different model")
    else:
        manifest = compile_qasm(
            model.cfg,
            model.p,
            model.luts,
            length,
            output,
            through=args.through,
            progress=progress,
            workers=args.workers or 1,
        )
        manifest["model_sha256"] = model_fingerprint(model)
        manifest["model_source"] = "deterministic untrained test fixture"
        manifest["compiler_sources"] = {
            str(p.relative_to(ROOT)): file_sha256(p)
            for p in [
                ROOT / "src/qllm_compiler/quant_forward.py",
                ROOT / "src/qllm_compiler/compiler/boolean.py",
                ROOT / "src/qllm_compiler/compiler/qasm.py",
            ]
        }
        output.with_suffix(".manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
    total = model.cfg.vocab**length
    if total <= 256:
        prompts = [
            list(x) for x in itertools.product(range(model.cfg.vocab), repeat=length)
        ]
        coverage = "exhaustive over all valid token sequences"
    else:
        rng = np.random.default_rng(9107)
        prompts = rng.integers(0, model.cfg.vocab, (32, length)).tolist()
        coverage = "32 seeded token sequences; not exhaustive"
    batches = []
    for offset in range(0, len(prompts), 64):
        batches.append(
            verify_qasm(model, output, manifest, prompts[offset : offset + 64])
        )
    report = {
        "qasm": str(
            output.relative_to(ROOT) if output.is_relative_to(ROOT) else output
        ),
        "qasm_sha256": file_sha256(output),
        "model_sha256": model_fingerprint(model),
        "scope": manifest["scope"],
        "through": manifest["through"],
        "coverage": coverage,
        "total_valid_inputs": total,
        "tested_inputs": len(prompts),
        "batches": batches,
        "verifier_source_sha256": file_sha256(ROOT / "scripts/qasm/qasm_bit_verify.cpp"),
        "quantum_statevector_simulation": False,
    }
    output.with_suffix(".verification.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                k: manifest[k]
                for k in [
                    "scope",
                    "retained_ancillas",
                    "scratch_peak",
                    "total_qubits",
                    "gate_count",
                ]
            },
            indent=2,
        )
    )
    print(f"Verified {len(prompts)} inputs: {coverage}. Output: {output}", flush=True)


if __name__ == "__main__":
    main()
