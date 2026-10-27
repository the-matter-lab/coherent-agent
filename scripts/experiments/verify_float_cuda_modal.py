"""Compare scalar float gates with CUDA outputs on finite FP32 samples.

Run with ``PYTHONPATH=src uv run --with modal modal run
scripts/experiments/verify_float_cuda_modal.py``.
"""

import json
from pathlib import Path

import modal


app = modal.App("quip-float-cuda-verification")
SOURCE_REV = "1d8f873e9a2a8b86b12bb1064c312c5689b77d98"
image = (
    modal.Image.from_registry("nvidia/cuda:12.1.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "g++", "ninja-build")
    .pip_install("torch==2.4.0", "numpy==1.26.4", "ninja", "wheel")
    .pip_install(
        "transformers==4.40.1", "accelerate==0.33.0",
        "huggingface_hub==0.24.0", "glog==0.3.1", "primefac==2.0.12",
    )
    .env({"TORCH_CUDA_ARCH_LIST": "8.0", "MAX_JOBS": "4", "CXX": "g++", "CC": "gcc"})
    .run_commands(
        "git clone --depth 1 --branch v1.0.4.post1 https://github.com/Dao-AILab/fast-hadamard-transform.git /opt/fast-hadamard-transform",
        "cd /opt/fast-hadamard-transform && python -m pip install -v . --no-build-isolation",
        "git clone https://github.com/Cornell-RelaxML/quip-sharp.git /opt/quip-sharp",
        f"cd /opt/quip-sharp && git checkout {SOURCE_REV}",
        "cd /opt/quip-sharp/quiptools && python setup.py install",
    )
    .pip_install("datasets==2.20.0", "lm_eval==0.3.0", "scipy==1.14.1")
    .env({"PYTHONPATH": "/opt/quip-sharp"})
)


@app.function(image=image, gpu="A100-40GB", timeout=300)
def cuda_samples():
    import torch
    import torch.nn.functional as functional

    raw = [0.015625, 0.1, 0.5, 0.7, 1, 1.5, 2, 3, 7, 10, 20, 100]
    unary = [v for v in raw] + [-v for v in raw]
    positive = torch.tensor(raw, dtype=torch.float32, device="cuda")
    signed = torch.tensor(unary, dtype=torch.float32, device="cuda")
    other = torch.tensor(list(reversed(raw)), dtype=torch.float32, device="cuda")

    def bits(value):
        return [int(word) & 0xFFFFFFFF for word in value.view(torch.int32).cpu().tolist()]

    return {
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "cases": {
            "add": {"inputs": [bits(positive), bits(other)],
                    "cuda_output": bits(positive + other)},
            "multiply": {"inputs": [bits(positive), bits(other)],
                         "cuda_output": bits(positive * other)},
            "divide": {"inputs": [bits(positive), bits(other)],
                       "cuda_output": bits(positive / other)},
            "square_root": {"inputs": [bits(positive)],
                            "cuda_output": bits(torch.sqrt(positive))},
            "reciprocal_sqrt": {"inputs": [bits(positive)],
                                "cuda_output": bits(torch.rsqrt(positive))},
            "exp_approx": {"inputs": [bits(signed)],
                           "cuda_output": bits(torch.exp(signed))},
            "silu_approx": {"inputs": [bits(signed)],
                            "cuda_output": bits(functional.silu(signed))},
        },
    }


def evaluate_gates(operation, inputs):
    from qllm_compiler.compiler.float_qasm import build_float_operator

    manifest, gates = build_float_operator(operation, 32)
    lanes = len(inputs[0])
    mask = (1 << lanes) - 1
    state = [0] * manifest["total_qubits"]
    for operand, numbers in enumerate(inputs):
        for lane, number in enumerate(numbers):
            for bit in range(32):
                state[operand * 32 + bit] |= ((number >> bit) & 1) << lane
    for gate, *wires in gates:
        if gate == "x":
            state[wires[0]] ^= mask
        elif gate == "cx":
            state[wires[1]] ^= state[wires[0]]
        else:
            state[wires[2]] ^= state[wires[0]] & state[wires[1]]
    if any(state[manifest["scratch_base"]:]):
        raise AssertionError("floating-point circuit left dirty scratch")
    base = manifest["input_qubits"]
    return [sum(((state[base + bit] >> lane) & 1) << bit for bit in range(32))
            for lane in range(lanes)]


@app.local_entrypoint()
def main():
    remote = cuda_samples.remote()
    results = {}
    for operation, case in remote["cases"].items():
        actual = evaluate_gates(operation, case["inputs"])
        mismatches = [
            {"lane": lane, "input_hex": [f"{words[lane]:08x}" for words in case["inputs"]],
             "gate_hex": f"{got:08x}", "cuda_hex": f"{wanted:08x}"}
            for lane, (got, wanted) in enumerate(zip(actual, case["cuda_output"]))
            if got != wanted
        ]
        results[operation] = {
            "samples": len(actual), "mismatched": len(mismatches),
            "examples": mismatches[:3],
        }
    report = {"torch_version": remote["torch_version"],
              "cuda_version": remote["cuda_version"], "operations": results}
    target = Path(__file__).resolve().parents[2] / "results/quip/quip_float_cuda_validation.json"
    target.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
