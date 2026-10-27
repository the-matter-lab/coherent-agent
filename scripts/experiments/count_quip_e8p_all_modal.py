"""Count named ancilla bits of compiled QuIP# E8P operators on Modal.

The full model runs twice to cache each quantized projection's FP16 input.
One CUDA thread then evaluates a token/output-row tile in the arithmetic
order of FloatProgram.e8p_linear. No QASM text or gate array is materialized.
"""

import json
from pathlib import Path

import modal


SOURCE_REV = "1d8f873e9a2a8b86b12bb1064c312c5689b77d98"
MODEL_ID = "relaxml/Llama-2-7b-E8P-2Bit"
PROMPTS = ["the spin up state.", "the spin down state."]
app = modal.App("quip-e8p-compiled-ancilla-count")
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


CPP_SOURCE = """
#include <torch/extension.h>
torch::Tensor count_e8p(torch::Tensor left, torch::Tensor right, torch::Tensor weights);
std::vector<torch::Tensor> eval_e8p(torch::Tensor input, torch::Tensor weights);
"""

CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

__global__ void count_kernel(const __half* left, const __half* right,
                             const __half* weights, int64_t* result,
                             int tokens, int rows, int columns) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int token = blockIdx.y;
    if (row >= rows || token >= tokens) return;
    const __half* l = left + token * columns;
    const __half* r = right + token * columns;
    const __half* w = weights + row * columns;
    unsigned long long cast_diff = 0, product_diff = 0, sum_diff = 0;
    float acc_l = 0.0f, acc_r = 0.0f;
    for (int col = 0; col < columns; ++col) {
        float a = __half2float(l[col]);
        float b = __half2float(r[col]);
        if (row == 0) cast_diff += __popc(__float_as_uint(a) ^ __float_as_uint(b));
        float weight = __half2float(w[col]);
        float prod_l = __fmul_rn(a, weight);
        float prod_r = __fmul_rn(b, weight);
        product_diff += __popc(__float_as_uint(prod_l) ^ __float_as_uint(prod_r));
        if (col == 0) {
            acc_l = prod_l;
            acc_r = prod_r;
        } else {
            acc_l = __fadd_rn(acc_l, prod_l);
            acc_r = __fadd_rn(acc_r, prod_r);
            sum_diff += __popc(__float_as_uint(acc_l) ^ __float_as_uint(acc_r));
        }
    }
    __half out_l = __float2half_rn(acc_l);
    __half out_r = __float2half_rn(acc_r);
    unsigned short bits_l = *reinterpret_cast<unsigned short*>(&out_l);
    unsigned short bits_r = *reinterpret_cast<unsigned short*>(&out_r);
    float recast_l = __half2float(out_l);
    float recast_r = __half2float(out_r);
    int64_t* dst = result + (token * rows + row) * 5;
    dst[0] = cast_diff;
    dst[1] = product_diff;
    dst[2] = sum_diff;
    dst[3] = __popc((unsigned int)(bits_l ^ bits_r));
    dst[4] = __popc(__float_as_uint(recast_l) ^ __float_as_uint(recast_r));
}

torch::Tensor count_e8p(torch::Tensor left, torch::Tensor right, torch::Tensor weights) {
    TORCH_CHECK(left.is_cuda() && right.is_cuda() && weights.is_cuda());
    TORCH_CHECK(left.scalar_type() == torch::kFloat16 &&
                right.scalar_type() == torch::kFloat16 &&
                weights.scalar_type() == torch::kFloat16);
    TORCH_CHECK(left.is_contiguous() && right.is_contiguous() && weights.is_contiguous());
    TORCH_CHECK(left.dim() == 2 && right.sizes() == left.sizes() && weights.dim() == 2);
    TORCH_CHECK(left.size(1) == weights.size(1));
    const int tokens = left.size(0), rows = weights.size(0), columns = left.size(1);
    auto output = torch::zeros({tokens, rows, 5}, left.options().dtype(torch::kInt64));
    count_kernel<<<dim3((rows + 127) / 128, tokens), 128, 0,
                   at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __half*>(left.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(right.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(weights.data_ptr<at::Half>()),
        output.data_ptr<int64_t>(), tokens, rows, columns);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

__global__ void eval_kernel(const __half* input, const __half* weights,
                            float* accumulator,
                            int tokens, int rows, int columns) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int token = blockIdx.y;
    if (row >= rows || token >= tokens) return;
    const __half* x = input + token * columns;
    const __half* w = weights + row * columns;
    float sum = 0.0f;
    for (int col = 0; col < columns; ++col) {
        float product = __fmul_rn(__half2float(x[col]), __half2float(w[col]));
        sum = col == 0 ? product : __fadd_rn(sum, product);
    }
    accumulator[token * rows + row] = sum;
}

std::vector<torch::Tensor> eval_e8p(torch::Tensor input, torch::Tensor weights) {
    TORCH_CHECK(input.is_cuda() && weights.is_cuda());
    TORCH_CHECK(input.scalar_type() == torch::kFloat16 &&
                weights.scalar_type() == torch::kFloat16);
    TORCH_CHECK(input.is_contiguous() && weights.is_contiguous());
    TORCH_CHECK(input.dim() == 2 && weights.dim() == 2 && input.size(1) == weights.size(1));
    const int tokens = input.size(0), rows = weights.size(0), columns = input.size(1);
    auto accumulator = torch::empty({tokens, rows}, input.options().dtype(torch::kFloat32));
    eval_kernel<<<dim3((rows + 127) / 128, tokens), 128, 0,
                  at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __half*>(input.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(weights.data_ptr<at::Half>()),
        accumulator.data_ptr<float>(), tokens, rows, columns);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {accumulator.to(torch::kFloat16), accumulator};
}
"""


def _compile_counter():
    from torch.utils.cpp_extension import load_inline

    return load_inline(
        name="quip_e8p_branch_count_v2", cpp_sources=CPP_SOURCE,
        cuda_sources=CUDA_SOURCE, functions=["count_e8p", "eval_e8p"],
        with_cuda=True, extra_cuda_cflags=["--fmad=false"], verbose=False,
    )


def _summarize(raw, tokens, rows, columns):
    # The cast register is shared by output rows, so only row zero contributes.
    cast_diff = int(raw[:, 0, 0].sum().item())
    product_diff, sum_diff, output_diff, recast_diff = (
        int(raw[:, :, index].sum().item()) for index in range(1, 5)
    )
    cast_bits = tokens * columns * 32
    product_bits = tokens * rows * columns * 32
    sum_bits = tokens * rows * (columns - 1) * 32
    output_bits = tokens * rows * 16
    recast_bits = tokens * rows * 32
    return {
        "tokens": tokens, "rows": rows, "columns": columns,
        "input_fp16_bits": tokens * columns * 16,
        "cast_bits": cast_bits, "cast_differing_bits": cast_diff,
        "product_bits": product_bits, "product_differing_bits": product_diff,
        "sum_bits": sum_bits, "sum_differing_bits": sum_diff,
        "output_fp16_bits": output_bits, "output_differing_bits": output_diff,
        "recast_fp32_bits": recast_bits, "recast_differing_bits": recast_diff,
        "retained_ancilla_bits": cast_bits + product_bits + sum_bits,
        "differing_ancilla_bits": cast_diff + product_diff + sum_diff,
    }


@app.function(image=image, gpu="A100-40GB", timeout=1200)
def validate_tile(capture):
    import sys
    import torch

    sys.path.insert(0, "/opt/quip-sharp")
    import quiptools_cuda

    count = _compile_counter().count_e8p
    packed = torch.tensor(capture["packed_words"], dtype=torch.int64, device="cuda").view(1, 1, 8, 4)
    grid = torch.tensor(capture["grid_packed_abs"], dtype=torch.int32, device="cuda")
    weights = quiptools_cuda.decompress_packed_e8p(packed, grid).contiguous()
    inputs = [torch.tensor(bits, dtype=torch.int32).to(torch.int16).view(torch.float16).to("cuda").view(1, 64)
              for bits in capture["input_fp16_bits"]]
    full = _summarize(count(*inputs, weights), 1, 16, 64)
    first = _summarize(count(*inputs, weights[:1].contiguous()), 1, 1, 64)
    evaluate = _compile_counter().eval_e8p
    evaluations = [evaluate(value, weights) for value in inputs]
    outputs = [[word & 0xFFFF for word in result[0].view(torch.int16).cpu().tolist()[0]]
               for result in evaluations]
    return {"full_tile": full, "first_row": first, "output_fp16_bits": outputs}


@app.function(
    image=image, gpu="A100-40GB", timeout=7200,
    volumes={"/root/.cache/huggingface": hf_volume},
)
def count_model():
    import sys
    import time

    import torch
    import quiptools_cuda
    from transformers import AutoTokenizer

    sys.path.insert(0, "/opt/quip-sharp")
    from lib.linear.quantized_linear import QuantizedLinear
    from lib.utils.matmul_had import matmul_hadU_cuda
    from model.llama import LlamaForCausalLM

    started = time.monotonic()
    count = _compile_counter().count_e8p
    model = LlamaForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype="auto", low_cpu_mem_usage=True,
        attn_implementation="eager", device_map="cuda:0",
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    token_ids = [tokenizer.encode(prompt, add_special_tokens=False) for prompt in PROMPTS]
    if len(token_ids[0]) != len(token_ids[1]):
        raise AssertionError("the prompts must have equal token count")
    modules = [(name, module) for name, module in model.named_modules()
               if isinstance(module, QuantizedLinear)]
    with torch.inference_mode():
        model(torch.tensor([token_ids[0]], device="cuda"), use_cache=False)
    captures = {name: [] for name, _ in modules}
    handles = []

    def make_hook(name):
        def capture(module, inputs):
            x = inputs[0].view(-1, len(module.SU)).to(torch.float32)
            if module.rescale_WH:
                x = x / module.scaleWH
            x = x * module.SU
            x = matmul_hadU_cuda(x, module.had_left_T, module.K_left)
            x = (x / module.codebook_class.scale).to(torch.float16)
            captures[name].append(x.contiguous())
        return capture

    for name, module in modules:
        handles.append(module.register_forward_pre_hook(make_hook(name)))
    with torch.inference_mode():
        for ids in token_ids:
            model(torch.tensor([ids], device="cuda"), use_cache=False)
    for handle in handles:
        handle.remove()
    elapsed_capture = time.monotonic() - started
    results = []
    for index, (name, module) in enumerate(modules):
        left, right = captures[name]
        rows, columns = len(module.SV), len(module.SU)
        assert left.shape == right.shape == (len(token_ids[0]), columns)
        packed = module.Qidxs_list[0].view(rows // 16, columns // 64, 8, 4)
        weights = quiptools_cuda.decompress_packed_e8p(
            packed, module.codebook_class.codebook.grid_packed_abs,
        ).contiguous()
        result = _summarize(count(left, right, weights), left.shape[0], rows, columns)
        result["module"] = name
        results.append(result)
        if (index + 1) % 16 == 0:
            print(f"counted {index + 1}/{len(modules)} projections; {time.monotonic() - started:.1f}s", flush=True)
    fields = [key for key in results[0] if key.endswith("_bits")]
    totals = {key: sum(row[key] for row in results) for key in fields}
    return {
        "model": MODEL_ID, "source_revision": SOURCE_REV,
        "prompts": PROMPTS, "token_ids": token_ids,
        "arithmetic_specification": "FloatProgram.e8p_linear: FP16-to-FP32 input cast, FP32 rounded product and left-associated sum, FP16 output cast",
        "scope": "all E8P12 projection operators, cached inputs from two observed QuIP# CUDA forwards",
        "projection_count": len(results), "capture_seconds": elapsed_capture,
        "total_seconds": time.monotonic() - started,
        "totals": totals, "projections": results,
    }


@app.function(
    image=image, gpu="A100-40GB", timeout=7200,
    volumes={"/root/.cache/huggingface": hf_volume},
)
def audit_precision():
    import sys

    import torch
    import quiptools_cuda
    from transformers import AutoTokenizer

    sys.path.insert(0, "/opt/quip-sharp")
    from lib.linear.quantized_linear import QuantizedLinear
    from model.llama import LlamaForCausalLM

    compiled_ops = _compile_counter()
    evaluate = compiled_ops.eval_e8p
    model = LlamaForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype="auto", low_cpu_mem_usage=True,
        attn_implementation="eager", device_map="cuda:0",
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    token_ids = [tokenizer.encode(prompt, add_special_tokens=False) for prompt in PROMPTS]
    modules = [(name, module) for name, module in model.named_modules()
               if isinstance(module, QuantizedLinear)]
    with torch.inference_mode():
        model(torch.tensor([token_ids[0]], device="cuda"), use_cache=False)
        baseline = [model(torch.tensor([ids], device="cuda"), use_cache=False).logits.detach()
                    for ids in token_ids]

    original_matmul = torch.Tensor.__matmul__
    measurements = []
    captured_inputs = {name: [] for name, _ in modules}
    unit32 = 2.0 ** -24
    unit16 = 2.0 ** -11

    def compiled_projection(left, right):
        if not (left.ndim == right.ndim == 2 and
                left.dtype == right.dtype == torch.float16 and
                left.shape[0] == len(token_ids[0]) and
                left.shape[1] in (4096, 11008) and
                right.shape[1] in (4096, 11008, 12288, 22016)):
            return original_matmul(left, right)
        index = len(measurements)
        module_name, module = modules[index % len(modules)]
        if (left.shape[1], right.shape[1]) != (len(module.SU), len(module.SV)):
            raise AssertionError(f"unexpected E8P projection order at {index}")
        captured_inputs[module_name].append(left.contiguous())
        native = original_matmul(left, right)
        compiled, accumulator = evaluate(left.contiguous(), right.T.contiguous())
        x64, w64 = left.double(), right.double()
        reference = original_matmul(x64, w64)
        absolute_terms = original_matmul(x64.abs(), w64.abs())
        gamma = (left.shape[1] - 1) * unit32 / (1 - (left.shape[1] - 1) * unit32)
        bound = gamma * absolute_terms + unit16 * accumulator.double().abs() + 2.0 ** -25
        error = (compiled.double() - reference).abs()
        reference_norm = max(float(torch.linalg.vector_norm(reference).item()), 1e-30)
        native_error = (native.double() - reference).abs()
        measurements.append({
            "prompt_index": index // len(modules), "module": module_name,
            "rows": right.shape[1], "columns": left.shape[1],
            "output_values": compiled.numel(),
            "compiled_relative_l2_to_fp64": float(torch.linalg.vector_norm(error).item()) / reference_norm,
            "native_relative_l2_to_fp64": float(torch.linalg.vector_norm(native_error).item()) / reference_norm,
            "compiled_relative_l2_to_native": (
                float(torch.linalg.vector_norm(compiled.float() - native.float()).item()) /
                max(float(torch.linalg.vector_norm(native.float()).item()), 1e-30)
            ),
            "max_absolute_error_to_fp64": float(error.max().item()),
            "max_error_to_bound_ratio": float((error / bound).max().item()),
            "fp16_outputs_equal_fraction": float((compiled == native).float().mean().item()),
            "all_finite": bool(torch.isfinite(compiled).all().item() and
                               torch.isfinite(native).all().item() and
                               torch.isfinite(reference).all().item()),
        })
        return compiled

    torch.Tensor.__matmul__ = compiled_projection
    try:
        with torch.inference_mode():
            altered = [model(torch.tensor([ids], device="cuda"), use_cache=False).logits.detach()
                       for ids in token_ids]
    finally:
        torch.Tensor.__matmul__ = original_matmul
    if len(measurements) != len(modules) * len(PROMPTS):
        raise AssertionError(f"replaced {len(measurements)} matmuls, expected {len(modules) * len(PROMPTS)}")

    compiled_records = []
    for name, module in modules:
        left, right = captured_inputs[name]
        rows, columns = len(module.SV), len(module.SU)
        packed = module.Qidxs_list[0].view(rows // 16, columns // 64, 8, 4)
        weights = quiptools_cuda.decompress_packed_e8p(
            packed, module.codebook_class.codebook.grid_packed_abs,
        ).contiguous()
        record = _summarize(compiled_ops.count_e8p(left, right, weights),
                            left.shape[0], rows, columns)
        record["module"] = name
        compiled_records.append(record)
    record_fields = [key for key in compiled_records[0] if key.endswith("_bits")]
    compiled_record_totals = {
        key: sum(row[key] for row in compiled_records) for key in record_fields
    }

    final = []
    for prompt, original, replacement in zip(PROMPTS, baseline, altered):
        original, replacement = original[0, -1].float(), replacement[0, -1].float()
        final.append({
            "prompt": prompt,
            "baseline_next_token": int(original.argmax().item()),
            "compiled_next_token": int(replacement.argmax().item()),
            "logit_relative_l2": float((replacement - original).norm().item() / original.norm().item()),
            "logit_max_absolute_difference": float((replacement - original).abs().max().item()),
        })
    contract = {
        "max_per_projection_relative_l2_to_fp64": 0.01,
        "max_final_logit_relative_l2_to_native": 0.05,
        "preserve_next_token_for_both_prompts": True,
        "all_outputs_finite": True,
        "all_errors_within_rounding_bound": True,
    }
    passed = (
        all(row["all_finite"] and row["compiled_relative_l2_to_fp64"] <= 0.01 and
            row["max_error_to_bound_ratio"] <= 1.00001 for row in measurements) and
        all(row["logit_relative_l2"] <= 0.05 and
            row["baseline_next_token"] == row["compiled_next_token"] for row in final)
    )
    return {
        "model": MODEL_ID, "source_revision": SOURCE_REV,
        "prompts": PROMPTS, "token_ids": token_ids,
        "scope": "FP16 E8P projection replacement in the complete five-token model forward",
        "fp32_unit_roundoff": unit32, "fp16_unit_roundoff": unit16,
        "pointwise_bound": "|compiled_half - exact_dot| <= gamma_(K-1) * sum(abs(x_i*w_i)) + 2^-11 * abs(sequential_fp32_sum) + 2^-25; gamma_n = n*2^-24/(1-n*2^-24)",
        "contract": contract, "contract_passed": passed,
        "projection_calls": len(measurements),
        "worst_projection_relative_l2_to_fp64": max(row["compiled_relative_l2_to_fp64"] for row in measurements),
        "worst_projection_relative_l2_to_native": max(row["compiled_relative_l2_to_native"] for row in measurements),
        "worst_native_relative_l2_to_fp64": max(row["native_relative_l2_to_fp64"] for row in measurements),
        "worst_error_to_bound_ratio": max(row["max_error_to_bound_ratio"] for row in measurements),
        "final_logits": final,
        "compiled_forward_e8p_ancillas": compiled_record_totals,
        "projections": measurements, "compiled_records": compiled_records,
    }


@app.local_entrypoint()
def main(mode: str = "validate"):
    target = Path(__file__).resolve().parents[2] / "results/quip"
    if mode == "validate":
        capture = json.loads((target / "quip_e8p_model_tile_T5.json").read_text())
        report = validate_tile.remote(capture)
        full = report["full_tile"]
        if (full["retained_ancilla_bits"], full["differing_ancilla_bits"],
                full["output_differing_bits"]) != (67072, 19216, 106):
            raise AssertionError(f"CUDA tile does not match streamed QASM gates: {report}")
        gates = json.loads((target / "quip_e8p_tile_qasm_branch_diff.json").read_text())
        gate_outputs = [node for node in gates["nodes"] if node["kind"] == "output"]
        for branch, key in enumerate(("left_hex", "right_hex")):
            expected = [int(node[key], 16) for node in gate_outputs]
            actual = report["output_fp16_bits"][branch]
            if actual != expected:
                differences = [(index, hex(left), hex(right))
                               for index, (left, right) in enumerate(zip(actual, expected))
                               if left != right]
                raise AssertionError(f"CUDA evaluation differs from gate output for branch {branch}: {differences[:16]}")
        print(json.dumps(report, indent=2))
    elif mode == "full":
        report = count_model.remote()
        output = target / "quip_e8p_compiled_branch_diff_T5.json"
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({key: value for key, value in report.items()
                          if key not in ("projections", "compiled_records")}, indent=2))
        print(output)
    elif mode == "precision":
        report = audit_precision.remote()
        output = target / "quip_e8p_precision_audit_T5.json"
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({key: value for key, value in report.items()
                          if key not in ("projections", "compiled_records")}, indent=2))
        print(output)
        if not report["contract_passed"]:
            raise AssertionError("E8P precision contract failed; inspect the saved report")
    else:
        raise ValueError("mode must be validate, full, or precision")
