"""Count BF16 linear and depthwise-convolution history for Qwen3.8-27B.

The linear CUDA operator is shared with count_qwen_bfloat_modal.py. This run
replaces all text-stack linear projections and causal depthwise convolutions
with explicitly ordered FP32 arithmetic, then counts their named intermediate
bits on two self-consistent branches. DeltaNet recurrence and other operations
remain native and are excluded from the reported compiled-operator subtotal.
"""

import json
from pathlib import Path

import modal


MODEL_ID = "Qwen/Qwen3.8-27B"
MODEL_REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
TRANSFORMERS_REVISION = "98d39824ed30e684e5122d04a2d9564efffc4965"
PROMPTS = ["the result is spin up", "the result is spin down"]
app = modal.App("qwen38-compiled-ancilla-count")
image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "g++", "ninja-build")
    .pip_install("torch==2.5.1", "numpy", "ninja", "accelerate")
    .pip_install(f"git+https://github.com/huggingface/transformers.git@{TRANSFORMERS_REVISION}")
    .env({"TORCH_CUDA_ARCH_LIST": "9.0", "MAX_JOBS": "4", "CXX": "g++", "CC": "gcc"})
)
hf_volume = modal.Volume.from_name("hf-cache", create_if_missing=True)

CPP_CONV = """
torch::Tensor count_conv(torch::Tensor left, torch::Tensor right,
                         torch::Tensor weights);
std::vector<torch::Tensor> eval_conv(torch::Tensor input, torch::Tensor weights);
"""

CUDA_CONV = r"""
__global__ void count_conv_kernel(const __nv_bfloat16* left,
                                  const __nv_bfloat16* right,
                                  const __nv_bfloat16* weight,
                                  int64_t* result, int channels, int tokens,
                                  int kernel_width) {
    int channel = blockIdx.x * blockDim.x + threadIdx.x;
    int token = blockIdx.y;
    if (channel >= channels || token >= tokens) return;
    int input_base = channel * tokens;
    int weight_base = channel * kernel_width;
    unsigned long long cast_diff = 0, product_diff = 0, sum_diff = 0;
    float accum_l = 0.0f, accum_r = 0.0f;
    for (int tap = 0; tap < kernel_width; ++tap) {
        int input_index = token + tap - kernel_width + 1;
        float a = input_index < 0 ? 0.0f : __bfloat162float(left[input_base + input_index]);
        float b = input_index < 0 ? 0.0f : __bfloat162float(right[input_base + input_index]);
        if (tap == kernel_width - 1)
            cast_diff = __popc(__float_as_uint(a) ^ __float_as_uint(b));
        float w = __bfloat162float(weight[weight_base + tap]);
        float prod_l = __fmul_rn(a, w);
        float prod_r = __fmul_rn(b, w);
        product_diff += __popc(__float_as_uint(prod_l) ^ __float_as_uint(prod_r));
        if (tap == 0) {
            accum_l = prod_l;
            accum_r = prod_r;
        } else {
            accum_l = __fadd_rn(accum_l, prod_l);
            accum_r = __fadd_rn(accum_r, prod_r);
            sum_diff += __popc(__float_as_uint(accum_l) ^ __float_as_uint(accum_r));
        }
    }
    __nv_bfloat16 rounded_l = __float2bfloat16_rn(accum_l);
    __nv_bfloat16 rounded_r = __float2bfloat16_rn(accum_r);
    unsigned short out_l = *reinterpret_cast<unsigned short*>(&rounded_l);
    unsigned short out_r = *reinterpret_cast<unsigned short*>(&rounded_r);
    int64_t* dst = result + (token * channels + channel) * 4;
    dst[0] = cast_diff;
    dst[1] = product_diff;
    dst[2] = sum_diff;
    dst[3] = __popc((unsigned int)(out_l ^ out_r));
}

torch::Tensor count_conv(torch::Tensor left, torch::Tensor right,
                         torch::Tensor weights) {
    TORCH_CHECK(left.is_cuda() && right.is_cuda() && weights.is_cuda());
    TORCH_CHECK(left.scalar_type() == torch::kBFloat16 &&
                right.scalar_type() == torch::kBFloat16 &&
                weights.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(left.is_contiguous() && right.is_contiguous() && weights.is_contiguous());
    TORCH_CHECK(left.dim() == 3 && left.size(0) == 1 && right.sizes() == left.sizes());
    TORCH_CHECK(weights.dim() == 2 && weights.size(0) == left.size(1));
    int channels = left.size(1), tokens = left.size(2), width = weights.size(1);
    auto output = torch::zeros({tokens, channels, 4}, left.options().dtype(torch::kInt64));
    count_conv_kernel<<<dim3((channels + 127) / 128, tokens), 128, 0,
                        at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(left.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(right.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(weights.data_ptr<at::BFloat16>()),
        output.data_ptr<int64_t>(), channels, tokens, width);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

__global__ void eval_conv_kernel(const __nv_bfloat16* input,
                                 const __nv_bfloat16* weight, float* result,
                                 int channels, int tokens, int kernel_width) {
    int channel = blockIdx.x * blockDim.x + threadIdx.x;
    int token = blockIdx.y;
    if (channel >= channels || token >= tokens) return;
    float sum = 0.0f;
    for (int tap = 0; tap < kernel_width; ++tap) {
        int input_index = token + tap - kernel_width + 1;
        float x = input_index < 0 ? 0.0f : __bfloat162float(input[channel * tokens + input_index]);
        float w = __bfloat162float(weight[channel * kernel_width + tap]);
        float product = __fmul_rn(x, w);
        sum = tap == 0 ? product : __fadd_rn(sum, product);
    }
    result[channel * tokens + token] = sum;
}

std::vector<torch::Tensor> eval_conv(torch::Tensor input, torch::Tensor weights) {
    TORCH_CHECK(input.is_cuda() && weights.is_cuda());
    TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                weights.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(input.is_contiguous() && weights.is_contiguous());
    TORCH_CHECK(input.dim() == 3 && input.size(0) == 1 && weights.dim() == 2 &&
                weights.size(0) == input.size(1));
    int channels = input.size(1), tokens = input.size(2), width = weights.size(1);
    auto accumulator = torch::empty({1, channels, tokens}, input.options().dtype(torch::kFloat32));
    eval_conv_kernel<<<dim3((channels + 127) / 128, tokens), 128, 0,
                       at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(weights.data_ptr<at::BFloat16>()),
        accumulator.data_ptr<float>(), channels, tokens, width);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {accumulator.to(torch::kBFloat16), accumulator};
}
"""


def _compile(cpp_source, cuda_source, *, name="qwen38_bfloat_ops_v1",
             extra_functions=(), zero_reference=False):
    from torch.utils.cpp_extension import load_inline

    source = cuda_source + CUDA_CONV
    if zero_reference:
        if __package__:
            from .generation_protocol import zero_reference_cuda
        else:  # Flat modules mounted in Modal workers.
            from generation_protocol import zero_reference_cuda
        source = zero_reference_cuda(source)

    return load_inline(
        name=name, cpp_sources=cpp_source + CPP_CONV,
        cuda_sources=source,
        functions=["count_linear", "eval_linear", "count_conv", "eval_conv",
                   *extra_functions],
        with_cuda=True, extra_cuda_cflags=["--fmad=false"], verbose=False,
    )


def _summarize_linear(raw, tokens, rows, columns, has_bias):
    diff = [int(raw[:, 0, 0].sum().item())]
    diff.extend(int(raw[:, :, index].sum().item()) for index in range(1, 4))
    bits = [tokens * columns * 32, tokens * rows * columns * 32,
            tokens * rows * (columns - 1) * 32, tokens * rows * int(has_bias) * 32]
    result = {"tokens": tokens, "rows": rows, "columns": columns, "has_bias": has_bias}
    for kind, size, distance in zip(("cast", "product", "sum", "bias"), bits, diff):
        result[kind + "_bits"] = size
        result[kind + "_differing_bits"] = distance
    result["retained_ancilla_bits"] = sum(bits)
    result["differing_ancilla_bits"] = sum(diff)
    return result


def _summarize_conv(raw, tokens, channels, width):
    diff = [int(raw[:, :, index].sum().item()) for index in range(4)]
    bits = [tokens * channels * 32, tokens * channels * width * 32,
            tokens * channels * (width - 1) * 32, tokens * channels * 16]
    result = {"tokens": tokens, "channels": channels, "kernel_width": width}
    for kind, size, distance in zip(("cast", "product", "sum", "preactivation"), bits, diff):
        result[kind + "_bits"] = size
        result[kind + "_differing_bits"] = distance
    result["retained_ancilla_bits"] = sum(bits)
    result["differing_ancilla_bits"] = sum(diff)
    return result


def _bf16_bits(tensor):
    import torch

    return [int(word) & 0xFFFF for word in tensor.reshape(-1).view(torch.int16).cpu().tolist()]


@app.function(image=image, gpu="H100", timeout=7200,
              volumes={"/root/.cache/huggingface": hf_volume})
def count_model(cpp_source, cuda_source):
    import time
    import torch
    import torch.nn.functional as functional
    import transformers
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    import transformers.models.qwen3_5.modeling_qwen3_5 as qwen_impl

    started = time.monotonic()
    operators = _compile(cpp_source, cuda_source)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    token_ids = [tokenizer.encode(prompt, add_special_tokens=False) for prompt in PROMPTS]
    assert len(token_ids[0]) == len(token_ids[1])
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=torch.bfloat16,
        attn_implementation="eager", low_cpu_mem_usage=True,
    ).eval().cuda()
    prefix = "model.language_model.layers."
    linear_modules = [(name, module) for name, module in model.named_modules()
                      if name.startswith(prefix) and isinstance(module, torch.nn.Linear)]
    conv_modules = [(name, module) for name, module in model.named_modules()
                    if name.startswith(prefix) and isinstance(module, torch.nn.Conv1d)]
    layer_types = model.config.text_config.layer_types
    assert len(layer_types) == 64 and layer_types.count("linear_attention") == 48
    assert len(linear_modules) == 48 * 5 + 16 * 4 + 64 * 3, len(linear_modules)
    assert len(conv_modules) == 48, len(conv_modules)
    assert all(module.weight.dtype == torch.bfloat16 for _, module in linear_modules + conv_modules)
    empty_bias = torch.empty(0, dtype=torch.bfloat16, device="cuda")
    with torch.inference_mode():
        native_logits = [model(torch.tensor([ids], device="cuda"), use_cache=False,
                               logits_to_keep=1).logits.detach()
                         for ids in token_ids]

    inputs_linear = {name: [] for name, _ in linear_modules}
    inputs_conv = {name: [] for name, _ in conv_modules}
    measurements = []
    handles = []
    conv_position = [0]
    native_conv = qwen_impl.causal_conv1d_fn

    def linear_hook(name):
        def hook(module, inputs, native):
            values = inputs[0].reshape(-1, module.in_features).contiguous()
            weight = module.weight.contiguous()
            bias = module.bias.contiguous() if module.bias is not None else empty_bias
            inputs_linear[name].append(values)
            compiled, accumulator = operators.eval_linear(values, weight, bias)
            compiled = compiled.reshape(native.shape)
            reference = values.double() @ weight.double().T
            if module.bias is not None:
                reference = reference + module.bias.double()
            reference = reference.reshape(native.shape)
            denominator = max(float(reference.norm().item()), 1e-30)
            measurements.append({"operator": "linear", "module": name,
                "branch": len(inputs_linear[name]) - 1,
                "relative_l2_to_fp64": float((compiled.double() - reference).norm().item()) / denominator,
                "relative_l2_to_native": float((compiled.float() - native.float()).norm().item()) /
                    max(float(native.float().norm().item()), 1e-30),
                "all_finite": bool(torch.isfinite(compiled).all().item() and
                                   torch.isfinite(accumulator).all().item() and
                                   torch.isfinite(reference).all().item())})
            return compiled
        return hook

    def compiled_conv(values, weight, bias=None, activation=None, **kwargs):
        index = conv_position[0] % len(conv_modules)
        name, module = conv_modules[index]
        assert weight.data_ptr() == module.weight.squeeze(1).data_ptr()
        assert bias is None and activation == "silu"
        conv_position[0] += 1
        values = values.contiguous()
        weights = weight.contiguous()
        inputs_conv[name].append(values)
        preactivation, accumulator = operators.eval_conv(values, weights)
        native = native_conv(values, weight, bias, activation=activation, **kwargs)
        compiled = functional.silu(preactivation)
        reference = functional.conv1d(values.double(), weight.double().unsqueeze(1),
                                      padding=weight.size(1) - 1, groups=weight.size(0))
        reference = reference[:, :, :values.size(2)]
        measurements.append({"operator": "conv", "module": name,
            "branch": len(inputs_conv[name]) - 1,
            "preactivation_relative_l2_to_fp64": float((preactivation.double() - reference).norm().item()) /
                max(float(reference.norm().item()), 1e-30),
            "relative_l2_to_native": float((compiled.float() - native.float()).norm().item()) /
                max(float(native.float().norm().item()), 1e-30),
            "all_finite": bool(torch.isfinite(compiled).all().item() and
                               torch.isfinite(accumulator).all().item() and
                               torch.isfinite(reference).all().item())})
        return compiled

    for name, module in linear_modules:
        handles.append(module.register_forward_hook(linear_hook(name)))
    qwen_impl.causal_conv1d_fn = compiled_conv
    try:
        with torch.inference_mode():
            compiled_logits = [model(torch.tensor([ids], device="cuda"), use_cache=False,
                                     logits_to_keep=1).logits.detach()
                               for ids in token_ids]
    finally:
        qwen_impl.causal_conv1d_fn = native_conv
        for handle in handles:
            handle.remove()
    assert conv_position[0] == 2 * len(conv_modules), conv_position[0]
    assert len(measurements) == 2 * (len(linear_modules) + len(conv_modules))
    capture_seconds = time.monotonic() - started

    linear_records = []
    linear_tile = None
    for index, (name, module) in enumerate(linear_modules):
        left, right = inputs_linear.pop(name)
        weight = module.weight.contiguous()
        bias = module.bias.contiguous() if module.bias is not None else empty_bias
        tokens, columns, rows = left.size(0), module.in_features, module.out_features
        assert left.shape == right.shape == (len(token_ids[0]), columns)
        row = _summarize_linear(operators.count_linear(left, right, weight, bias),
                                tokens, rows, columns, bias.numel() != 0)
        row["module"] = name
        linear_records.append(row)
        if index == 0:
            a, b, w = left[-1:, :4].contiguous(), right[-1:, :4].contiguous(), weight[:1, :4].contiguous()
            tile_bias = bias[:1].contiguous() if bias.numel() else empty_bias
            linear_tile = {"module": name, "left_bits": _bf16_bits(a), "right_bits": _bf16_bits(b),
                "weight_bits": _bf16_bits(w), "bias_bits": _bf16_bits(tile_bias),
                "output_bits": [_bf16_bits(operators.eval_linear(v, w, tile_bias)[0])[0] for v in (a, b)],
                "counts": _summarize_linear(operators.count_linear(a, b, w, tile_bias),
                                            1, 1, 4, tile_bias.numel() != 0)}
        if (index + 1) % 32 == 0:
            print(f"linear projections {index + 1}/{len(linear_modules)}", flush=True)

    conv_records = []
    conv_tile = None
    for index, (name, module) in enumerate(conv_modules):
        left, right = inputs_conv.pop(name)
        weight = module.weight.squeeze(1).contiguous()
        tokens, channels, width = left.size(2), left.size(1), weight.size(1)
        assert left.shape == right.shape == (1, channels, len(token_ids[0]))
        row = _summarize_conv(operators.count_conv(left, right, weight), tokens, channels, width)
        row["module"] = name
        conv_records.append(row)
        if index == 0:
            a, b, w = left[:, :1].contiguous(), right[:, :1].contiguous(), weight[:1].contiguous()
            outputs = [operators.eval_conv(v, w)[0] for v in (a, b)]
            conv_tile = {"module": name, "left_bits": _bf16_bits(a), "right_bits": _bf16_bits(b),
                "weight_bits": _bf16_bits(w), "preactivation_bits": [_bf16_bits(v) for v in outputs],
                "counts": _summarize_conv(operators.count_conv(a, b, w), tokens, 1, width)}

    def aggregate(records):
        fields = [field for field in records[0] if field.endswith("_bits")]
        return {field: sum(row[field] for row in records) for field in fields}

    linear_totals, conv_totals = aggregate(linear_records), aggregate(conv_records)
    finals = []
    for ids, native, compiled in zip(token_ids, native_logits, compiled_logits):
        native, compiled = native[0, -1].float(), compiled[0, -1].float()
        finals.append({"prompt_ids": ids, "native_next_token": int(native.argmax().item()),
            "compiled_next_token": int(compiled.argmax().item()),
            "relative_l2_to_native": float((compiled - native).norm().item() / native.norm().item())})
    return {"model": MODEL_ID, "model_revision": MODEL_REVISION,
        "transformers_revision": TRANSFORMERS_REVISION, "transformers_version": transformers.__version__,
        "prompts": PROMPTS, "token_ids": token_ids,
        "scope": "all text-stack BF16 linear projections and depthwise causal convolutions; other operations native",
        "arithmetic": "BF16 operands; FP32 round-to-nearest products and left-associated sums; BF16 destinations",
        "ancilla_definition": "fresh intermediate arithmetic registers; excludes inputs, fixed weights, final operator outputs and reusable gate scratch",
        "linear_count": len(linear_records), "conv_count": len(conv_records),
        "capture_seconds": capture_seconds, "total_seconds": time.monotonic() - started,
        "linear_totals": linear_totals, "conv_totals": conv_totals,
        "combined_retained_ancilla_bits": (linear_totals["retained_ancilla_bits"] + conv_totals["retained_ancilla_bits"]),
        "combined_differing_ancilla_bits": (linear_totals["differing_ancilla_bits"] + conv_totals["differing_ancilla_bits"]),
        "worst_linear_relative_l2_to_fp64": max(row["relative_l2_to_fp64"] for row in measurements
                                                if row["operator"] == "linear"),
        "worst_conv_preactivation_relative_l2_to_fp64": max(row["preactivation_relative_l2_to_fp64"]
                                                            for row in measurements if row["operator"] == "conv"),
        "final_logits": finals, "linear_tile": linear_tile, "conv_tile": conv_tile,
        "linear_records": linear_records, "conv_records": conv_records,
        "precision_measurements": measurements}


def validate_conv_tile(tile):
    from qllm_compiler.compiler.mini_float import FloatProgram

    width = len(tile["weight_bits"])
    tokens = len(tile["left_bits"])
    program = FloatProgram()
    inputs = [program.input(f"x{index}", 16) for index in range(tokens)]
    casts = [program.bfloat_to_float(value) for value in inputs]
    weights = [program.const_bits(bits << 16, 32) for bits in tile["weight_bits"]]
    zero = program.const_bits(0, 32)
    outputs = []
    for position in range(tokens):
        terms = [program.multiply(casts[position + tap - width + 1]
                                  if position + tap - width + 1 >= 0 else zero, weights[tap])
                 for tap in range(width)]
        total = terms[0]
        for term in terms[1:]:
            total = program.add(total, term)
        outputs.append(program.float_to_bfloat(total))
    for output in outputs:
        program.mark_output(program._node("copy", (output,), 16))
    branches = ({f"x{index}": bits for index, bits in enumerate(tile[key])}
                for key in ("left_bits", "right_bits"))
    report = program.compare_basis_inputs(*branches)
    expected_retained = tile["counts"]["retained_ancilla_bits"]
    if report["retained_ancilla_qubits"] != expected_retained:
        raise AssertionError((report["retained_ancilla_qubits"], expected_retained))
    if report["differing_ancilla_bits"] != tile["counts"]["differing_ancilla_bits"]:
        raise AssertionError((report["differing_ancilla_bits"], tile["counts"]["differing_ancilla_bits"]))
    node_values = {row["name"]: row for row in report["nodes"]}
    for output_index, output in enumerate(outputs):
        row = node_values[output.name]
        for branch_index, key in enumerate(("left_hex", "right_hex")):
            if int(row[key], 16) != tile["preactivation_bits"][branch_index][output_index]:
                raise AssertionError((output_index, key, row[key],
                                      tile["preactivation_bits"][branch_index][output_index]))
    return {"gate_count": report["gate_count"], "retained_ancilla_bits": expected_retained,
            "differing_ancilla_bits": report["differing_ancilla_bits"]}


@app.local_entrypoint()
def main():
    if __package__:
        from .count_qwen_bfloat_modal import CPP_SOURCE, CUDA_SOURCE, validate_tile
    else:  # Flat modules mounted in Modal workers.
        from count_qwen_bfloat_modal import CPP_SOURCE, CUDA_SOURCE, validate_tile

    report = count_model.remote(CPP_SOURCE, CUDA_SOURCE)
    report["linear_gate_validation"] = validate_tile({"tile": report["linear_tile"]})
    report["conv_gate_validation"] = validate_conv_tile(report["conv_tile"])
    output = Path(__file__).resolve().parents[2] / "results/qwen/qwen38_27b_compiled_branch_diff.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("linear_records", "conv_records", "precision_measurements")}, indent=2))
    print(output)
