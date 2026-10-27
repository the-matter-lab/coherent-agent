"""Count compiled BF16 linear-operator ancillas in a Qwen2.5-7B forward.

Each static BF16 weight is read as an FP32 constant. An activation is cast to
FP32 once per projection; every product and left-associated sum writes a fresh
FP32 register, as does an optional bias addition. The BF16 destination is not
counted as ancillary. Other model operators remain native PyTorch operations.
"""

import json
from pathlib import Path

import modal


MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
MODEL_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
PROMPTS = ["the result is spin up", "the result is spin down"]
app = modal.App("qwen-bfloat-compiled-ancillas")
image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("g++", "ninja-build")
    .pip_install("torch==2.5.1", "transformers==4.56.2", "accelerate", "numpy", "ninja")
    .env({"TORCH_CUDA_ARCH_LIST": "8.0", "MAX_JOBS": "4", "CXX": "g++", "CC": "gcc"})
)
hf_volume = modal.Volume.from_name("hf-cache", create_if_missing=True)

CPP_SOURCE = """
#include <torch/extension.h>
torch::Tensor count_linear(torch::Tensor left, torch::Tensor right,
                           torch::Tensor weights, torch::Tensor bias);
std::vector<torch::Tensor> eval_linear(torch::Tensor input,
                                       torch::Tensor weights, torch::Tensor bias);
"""

CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>

__global__ void count_kernel(const __nv_bfloat16* left, const __nv_bfloat16* right,
                             const __nv_bfloat16* weights, const __nv_bfloat16* bias,
                             int64_t* result, int tokens, int rows, int columns,
                             bool has_bias) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int token = blockIdx.y;
    if (row >= rows || token >= tokens) return;
    const __nv_bfloat16* l = left + token * columns;
    const __nv_bfloat16* r = right + token * columns;
    const __nv_bfloat16* w = weights + row * columns;
    unsigned long long cast_diff = 0, product_diff = 0, sum_diff = 0;
    float acc_l = 0.0f, acc_r = 0.0f;
    for (int col = 0; col < columns; ++col) {
        float a = __bfloat162float(l[col]);
        float b = __bfloat162float(r[col]);
        if (row == 0) cast_diff += __popc(__float_as_uint(a) ^ __float_as_uint(b));
        float weight = __bfloat162float(w[col]);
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
    unsigned int bias_diff = 0;
    if (has_bias) {
        float b = __bfloat162float(bias[row]);
        acc_l = __fadd_rn(acc_l, b);
        acc_r = __fadd_rn(acc_r, b);
        bias_diff = __popc(__float_as_uint(acc_l) ^ __float_as_uint(acc_r));
    }
    int64_t* dst = result + (token * rows + row) * 4;
    dst[0] = cast_diff;
    dst[1] = product_diff;
    dst[2] = sum_diff;
    dst[3] = bias_diff;
}

torch::Tensor count_linear(torch::Tensor left, torch::Tensor right,
                           torch::Tensor weights, torch::Tensor bias) {
    TORCH_CHECK(left.is_cuda() && right.is_cuda() && weights.is_cuda() && bias.is_cuda());
    TORCH_CHECK(left.scalar_type() == torch::kBFloat16 &&
                right.scalar_type() == torch::kBFloat16 &&
                weights.scalar_type() == torch::kBFloat16 &&
                bias.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(left.is_contiguous() && right.is_contiguous() && weights.is_contiguous());
    TORCH_CHECK(left.dim() == 2 && right.sizes() == left.sizes() && weights.dim() == 2);
    TORCH_CHECK(left.size(1) == weights.size(1) &&
                (bias.numel() == 0 || bias.numel() == weights.size(0)));
    int tokens = left.size(0), rows = weights.size(0), columns = left.size(1);
    auto output = torch::zeros({tokens, rows, 4}, left.options().dtype(torch::kInt64));
    count_kernel<<<dim3((rows + 127) / 128, tokens), 128, 0,
                   at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(left.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(right.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(weights.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr<at::BFloat16>()),
        output.data_ptr<int64_t>(), tokens, rows, columns, bias.numel() != 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

__global__ void eval_kernel(const __nv_bfloat16* input, const __nv_bfloat16* weights,
                            const __nv_bfloat16* bias, float* output,
                            int tokens, int rows, int columns, bool has_bias) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int token = blockIdx.y;
    if (row >= rows || token >= tokens) return;
    const __nv_bfloat16* x = input + token * columns;
    const __nv_bfloat16* w = weights + row * columns;
    float sum = 0.0f;
    for (int col = 0; col < columns; ++col) {
        float product = __fmul_rn(__bfloat162float(x[col]), __bfloat162float(w[col]));
        sum = col == 0 ? product : __fadd_rn(sum, product);
    }
    if (has_bias) sum = __fadd_rn(sum, __bfloat162float(bias[row]));
    output[token * rows + row] = sum;
}

std::vector<torch::Tensor> eval_linear(torch::Tensor input,
                                       torch::Tensor weights, torch::Tensor bias) {
    TORCH_CHECK(input.is_cuda() && weights.is_cuda() && bias.is_cuda());
    TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                weights.scalar_type() == torch::kBFloat16 &&
                bias.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(input.is_contiguous() && weights.is_contiguous());
    TORCH_CHECK(input.dim() == 2 && weights.dim() == 2 &&
                input.size(1) == weights.size(1) &&
                (bias.numel() == 0 || bias.numel() == weights.size(0)));
    int tokens = input.size(0), rows = weights.size(0), columns = input.size(1);
    auto accumulator = torch::empty({tokens, rows}, input.options().dtype(torch::kFloat32));
    eval_kernel<<<dim3((rows + 127) / 128, tokens), 128, 0,
                  at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(weights.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr<at::BFloat16>()),
        accumulator.data_ptr<float>(), tokens, rows, columns, bias.numel() != 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {accumulator.to(torch::kBFloat16), accumulator};
}
"""


def _compile():
    from torch.utils.cpp_extension import load_inline

    return load_inline(
        name="qwen_bfloat_linear_v1", cpp_sources=CPP_SOURCE,
        cuda_sources=CUDA_SOURCE, functions=["count_linear", "eval_linear"],
        with_cuda=True, extra_cuda_cflags=["--fmad=false"], verbose=False,
    )


def _summarize(raw, tokens, rows, columns, has_bias):
    differing = [int(raw[:, 0, 0].sum().item())]
    differing.extend(int(raw[:, :, index].sum().item()) for index in range(1, 4))
    allocated = [tokens * columns * 32, tokens * rows * columns * 32,
                 tokens * rows * (columns - 1) * 32,
                 tokens * rows * int(has_bias) * 32]
    fields = ["cast", "product", "sum", "bias"]
    result = {"tokens": tokens, "rows": rows, "columns": columns,
              "has_bias": has_bias}
    for kind, bits, delta in zip(fields, allocated, differing):
        result[f"{kind}_bits"] = bits
        result[f"{kind}_differing_bits"] = delta
    result["retained_ancilla_bits"] = sum(allocated)
    result["differing_ancilla_bits"] = sum(differing)
    return result


def _bits_bfloat(tensor):
    import torch

    return [int(word) & 0xFFFF for word in tensor.view(-1).view(torch.int16).cpu().tolist()]


@app.function(image=image, gpu="A100-40GB", timeout=7200,
              volumes={"/root/.cache/huggingface": hf_volume})
def count_model():
    import time
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = time.monotonic()
    operators = _compile()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    token_ids = [tokenizer.encode(prompt, add_special_tokens=False) for prompt in PROMPTS]
    assert len(token_ids[0]) == len(token_ids[1]) == 5
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=torch.bfloat16,
        attn_implementation="eager",
    ).eval().cuda()
    modules = [(name, module) for name, module in model.named_modules()
               if isinstance(module, torch.nn.Linear) and name.startswith("model.layers.")]
    assert len(modules) == model.config.num_hidden_layers * 7
    empty_bias = torch.empty(0, dtype=torch.bfloat16, device="cuda")
    with torch.inference_mode():
        baseline = [model(torch.tensor([ids], device="cuda"), use_cache=False).logits.detach()
                    for ids in token_ids]
    captures = {name: [] for name, _ in modules}
    measurements = []
    handles = []

    def hook_for(name):
        def hook(module, inputs, native):
            flat = inputs[0].reshape(-1, module.in_features).contiguous()
            weight = module.weight.contiguous()
            bias = module.bias.contiguous() if module.bias is not None else empty_bias
            captures[name].append(flat)
            compiled, accumulator = operators.eval_linear(flat, weight, bias)
            compiled = compiled.reshape(native.shape)
            reference = flat.double() @ weight.double().T
            if module.bias is not None:
                reference = reference + module.bias.double()
            reference = reference.reshape(native.shape)
            denominator = max(float(reference.norm().item()), 1e-30)
            measurements.append({
                "module": name, "branch": len(captures[name]) - 1,
                "relative_l2_to_fp64": float((compiled.double() - reference).norm().item()) / denominator,
                "native_relative_l2_to_fp64": float((native.double() - reference).norm().item()) / denominator,
                "relative_l2_to_native": float((compiled.float() - native.float()).norm().item()) /
                                         max(float(native.float().norm().item()), 1e-30),
                "equal_fraction_to_native": float((compiled == native).float().mean().item()),
                "all_finite": bool(torch.isfinite(compiled).all().item() and
                                   torch.isfinite(accumulator).all().item() and
                                   torch.isfinite(reference).all().item()),
            })
            return compiled
        return hook

    for name, module in modules:
        handles.append(module.register_forward_hook(hook_for(name)))
    try:
        with torch.inference_mode():
            replacement = [model(torch.tensor([ids], device="cuda"), use_cache=False).logits.detach()
                           for ids in token_ids]
    finally:
        for handle in handles:
            handle.remove()
    assert len(measurements) == len(modules) * 2
    capture_seconds = time.monotonic() - started

    records = []
    tile = None
    for index, (name, module) in enumerate(modules):
        left, right = captures.pop(name)
        weight = module.weight.contiguous()
        bias = module.bias.contiguous() if module.bias is not None else empty_bias
        rows, columns, tokens = module.out_features, module.in_features, left.size(0)
        assert left.shape == right.shape == (5, columns)
        record = _summarize(operators.count_linear(left, right, weight, bias),
                            tokens, rows, columns, bias.numel() != 0)
        record["module"] = name
        records.append(record)
        if index == 0:
            # Real model tile; local X/CX/CCX replay checks these branch values.
            tile_left = left[4:5, :4].contiguous()
            tile_right = right[4:5, :4].contiguous()
            tile_weight = weight[:1, :4].contiguous()
            tile_bias = bias[:1].contiguous() if bias.numel() else empty_bias
            tile_count = _summarize(operators.count_linear(tile_left, tile_right,
                                                            tile_weight, tile_bias),
                                    1, 1, 4, tile_bias.numel() != 0)
            tile_outputs = [operators.eval_linear(value, tile_weight, tile_bias)[0]
                            for value in (tile_left, tile_right)]
            tile = {"module": name, "left_bits": _bits_bfloat(tile_left),
                    "right_bits": _bits_bfloat(tile_right),
                    "weight_bits": _bits_bfloat(tile_weight),
                    "bias_bits": _bits_bfloat(tile_bias),
                    "output_bits": [_bits_bfloat(value)[0] for value in tile_outputs],
                    "counts": tile_count}
        if (index + 1) % 14 == 0:
            print(f"counted {index + 1}/{len(modules)} projections, "
                  f"{time.monotonic()-started:.1f}s", flush=True)

    fields = [key for key in records[0] if key.endswith("_bits")]
    totals = {field: sum(record[field] for record in records) for field in fields}
    finals = []
    for ids, native, compiled in zip(token_ids, baseline, replacement):
        native, compiled = native[0, -1].float(), compiled[0, -1].float()
        finals.append({
            "prompt_ids": ids, "native_next_token": int(native.argmax().item()),
            "compiled_next_token": int(compiled.argmax().item()),
            "relative_l2_to_native": float((compiled - native).norm().item() / native.norm().item()),
            "max_absolute_difference": float((compiled - native).abs().max().item()),
        })
    contract = {"max_projection_relative_l2_to_fp64": 0.01,
                "max_final_logit_relative_l2_to_native": 0.05,
                "preserve_next_token": True, "all_finite": True}
    projection_passed = all(row["all_finite"] and row["relative_l2_to_fp64"] <= 0.01
                            for row in measurements)
    final_passed = all(row["relative_l2_to_native"] <= 0.05 and
                       row["native_next_token"] == row["compiled_next_token"]
                       for row in finals)
    return {"model": MODEL_ID, "model_revision": MODEL_REVISION,
            "prompts": PROMPTS, "token_ids": token_ids,
            "scope": "all 196 internal BF16 linear projections in a self-consistent five-token forward; other operators native",
            "arithmetic": "BF16 inputs/weights; FP32 round-to-nearest product, left-associated sum and optional bias; BF16 output",
            "ancilla_definition": "fresh intermediate result registers, excluding inputs, static parameters, destinations and reusable gate scratch",
            "projection_count": len(records), "projection_calls": len(measurements),
            "capture_seconds": capture_seconds, "total_seconds": time.monotonic() - started,
            "contract": contract, "projection_contract_passed": projection_passed,
            "final_logit_contract_passed": final_passed,
            "contract_passed": projection_passed and final_passed,
            "worst_projection_relative_l2_to_fp64": max(row["relative_l2_to_fp64"] for row in measurements),
            "worst_native_relative_l2_to_fp64": max(row["native_relative_l2_to_fp64"] for row in measurements),
            "final_logits": finals, "totals": totals, "tile": tile,
            "projections": records, "precision_measurements": measurements}


def validate_tile(report):
    from qllm_compiler.compiler.mini_float import FloatProgram

    tile = report["tile"]
    program = FloatProgram()
    inputs = [program.input(f"x{i}", 16) for i in range(len(tile["left_bits"]))]
    outputs = program.bfloat_linear(inputs, [tile["weight_bits"]],
                                    bias_bits=tile["bias_bits"] or None)
    program.mark_output(outputs[0])
    left = {f"x{i}": bits for i, bits in enumerate(tile["left_bits"])}
    right = {f"x{i}": bits for i, bits in enumerate(tile["right_bits"])}
    gates = program.compare_basis_inputs(left, right)
    for field in ("retained_ancilla_bits", "differing_ancilla_bits"):
        expected = gates["retained_ancilla_qubits"] if field == "retained_ancilla_bits" else gates[field]
        if tile["counts"][field] != expected:
            raise AssertionError(f"tile {field}: CUDA {tile['counts'][field]}, gates {expected}")
    gate_outputs = [int(gates["nodes"][-1][key], 16) for key in ("left_hex", "right_hex")]
    if gate_outputs != tile["output_bits"]:
        raise AssertionError(f"tile outputs: CUDA {tile['output_bits']}, gates {gate_outputs}")
    return {"module": tile["module"], "gate_count": gates["gate_count"],
            "retained_ancilla_bits": gates["retained_ancilla_qubits"],
            "differing_ancilla_bits": gates["differing_ancilla_bits"],
            "output_bits": gate_outputs}


@app.local_entrypoint()
def main():
    report = count_model.remote()
    report["gate_tile_validation"] = validate_tile(report)
    output = Path(__file__).resolve().parents[2] / "results/qwen/qwen_bfloat_compiled_branch_diff_T5.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("projections", "precision_measurements")}, indent=2))
    print(output)
    if not report["contract_passed"]:
        raise AssertionError("Qwen BF16 precision contract failed; inspect the saved report")
