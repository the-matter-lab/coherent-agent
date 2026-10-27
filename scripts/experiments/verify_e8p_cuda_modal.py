"""Bit-compare the compile-time E8P12 decoder with QuIP#'s CUDA kernel.

Run with ``uv run --with modal modal run scripts/experiments/verify_e8p_cuda_modal.py``.
"""

import hashlib
import json
from pathlib import Path

import modal

SOURCE_REV = "1d8f873e9a2a8b86b12bb1064c312c5689b77d98"
app = modal.App("quip-e8p-cuda-verification")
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
hf_volume = modal.Volume.from_name("hf-cache", create_if_missing=True)


@app.function(image=image, gpu="A100-40GB", timeout=900)
def cuda_samples():
    import sys

    import torch

    sys.path.insert(0, "/opt/quip-sharp")
    import quiptools_cuda
    from lib.codebook.latticee8_padded12 import E8P12_codebook

    torch.manual_seed(60217)
    codebook = E8P12_codebook(inference=True).cuda()
    grid = codebook.grid_packed_abs.cpu().tolist()
    cases = []
    for row_groups, column_groups in ((1, 1), (2, 2), (1, 2)):
        shape = (row_groups, column_groups, 8, 4)
        low = torch.randint(0, 1 << 32, shape, dtype=torch.int64, device="cuda")
        high = torch.randint(0, 1 << 32, shape, dtype=torch.int64, device="cuda")
        packed = low | (high << 32)
        output = quiptools_cuda.decompress_packed_e8p(
            packed, codebook.grid_packed_abs,
        )
        torch.cuda.synchronize()
        cases.append({
            "rows": row_groups * 16,
            "columns": column_groups * 64,
            "packed_words": packed.cpu().reshape(-1).tolist(),
            "cuda_fp16_bits": output.view(torch.int16).cpu().tolist(),
        })
    return {"grid_packed_abs": grid, "cases": cases,
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda)}


@app.function(
    image=image, gpu="A100-40GB", timeout=3600,
    volumes={"/root/.cache/huggingface": hf_volume},
)
def checkpoint_tile():
    import sys

    import torch
    from transformers import AutoTokenizer

    sys.path.insert(0, "/opt/quip-sharp")
    from lib.utils.matmul_had import matmul_hadU_cuda
    from model.llama import LlamaForCausalLM

    model_id = "relaxml/Llama-2-7b-E8P-2Bit"
    model = LlamaForCausalLM.from_pretrained(
        model_id, torch_dtype="auto", low_cpu_mem_usage=True,
        attn_implementation="eager", device_map="cuda:0",
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    prompts = ["the spin up state.", "the spin down state."]
    token_ids = [tokenizer.encode(prompt, add_special_tokens=False)
                 for prompt in prompts]
    changed_positions = [position for position, (left, right) in
                         enumerate(zip(*token_ids)) if left != right]
    if len(token_ids[0]) != len(token_ids[1]) or len(changed_positions) != 1:
        raise AssertionError("expected one differing prompt token")
    changed_position = changed_positions[0]
    target = model.model.layers[0].self_attn.qkv_proj
    captured = []

    # The first pass initializes QuIP#'s lazy packed-weight buffers.
    with torch.inference_mode():
        model(torch.tensor([token_ids[0]], device="cuda"), use_cache=False)

    def capture(module, inputs):
        x = inputs[0].view(-1, len(module.SU)).to(torch.float32)
        if module.rescale_WH:
            x = x / module.scaleWH
        x = x * module.SU
        x = matmul_hadU_cuda(x, module.had_left_T, module.K_left)
        x = (x / module.codebook_class.scale).to(torch.float16)
        captured.append([int(word) & 0xFFFF
                         for word in x[changed_position, :64].view(torch.int16).cpu().tolist()])

    hook = target.register_forward_pre_hook(capture)
    with torch.inference_mode():
        for ids in token_ids:
            model(torch.tensor([ids], device="cuda"), use_cache=False)
    hook.remove()
    if len(captured) != 2:
        raise AssertionError("expected one first-layer tile input per prompt")
    rows, columns = len(target.SV), len(target.SU)
    packed = target.Qidxs_list[0].view(rows // 16, columns // 64, 8, 4)
    return {
        "model": model_id, "source_revision": SOURCE_REV,
        "prompts": prompts, "token_ids": token_ids,
        "module": "h0/self_attn/qkv_proj",
        "tile": {"token_position": changed_position,
                 "output_rows": list(range(16)), "input_columns": list(range(64))},
        "packed_words": packed[0, 0].reshape(-1).cpu().tolist(),
        "grid_packed_abs": target.codebook_class.codebook.grid_packed_abs.cpu().tolist(),
        "input_fp16_bits": captured,
    }


@app.local_entrypoint()
def main(mode: str = "kernel"):
    from qllm_compiler.compiler.e8p import decompress_packed_e8p_bits

    if mode == "model_tile":
        report = checkpoint_tile.remote()
        target = Path(__file__).resolve().parents[2] / "results/quip/quip_e8p_model_tile_T5.json"
        target.write_text(json.dumps(report, indent=2) + "\n")
        print(f"captured {report['module']} first 16x64 tile for two prompts: {target}")
        return
    if mode != "kernel":
        raise ValueError("mode must be kernel or model_tile")
    result = cuda_samples.remote()
    grid = result["grid_packed_abs"]
    compared = 0
    for case in result["cases"]:
        decoded = decompress_packed_e8p_bits(
            case["packed_words"], grid, case["rows"], case["columns"],
        )
        for row, expected_row in zip(decoded, case["cuda_fp16_bits"]):
            for actual, expected in zip(row, expected_row):
                if actual != expected & 0xFFFF:
                    raise AssertionError(
                        f"E8P12 bit mismatch at element {compared}: "
                        f"local={actual:04x} cuda={expected & 0xFFFF:04x}"
                    )
                compared += 1
    digest = hashlib.sha256(json.dumps(result["cases"], sort_keys=True).encode()).hexdigest()
    report = {
        "source_revision": SOURCE_REV,
        "torch_version": result["torch_version"],
        "cuda_version": result["cuda_version"],
        "case_shapes": [[case["rows"], case["columns"]] for case in result["cases"]],
        "fp16_values_compared": compared,
        "bitwise_equal": True,
        "sample_sha256": digest,
    }
    target = Path(__file__).resolve().parents[2] / "results/quip/quip_e8p_cuda_validation.json"
    target.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
