"""Extend the Qwen3.8 paired-branch ledger beyond fixed-weight projections.

The static linear and causal-convolution totals remain in the original report.
This experiment executes the same compiled replacements, additionally lowers
dynamic batch matrix products to ordered FP32 dots, and records the output of
each other floating-point ATen arithmetic primitive. An ATen primitive is a
reversible compute-copy-uncompute macro here: its result register is retained,
while its implementation scratch is not. This distinction is explicit in the
report; nonlinear and reduction macro internals are not gate-expanded.
"""

import json
from collections import Counter
from pathlib import Path

import modal
if __package__:
    from .count_qwen38_compiled_modal import (
        MODEL_ID,
        MODEL_REVISION,
        PROMPTS,
        TRANSFORMERS_REVISION,
        _bf16_bits,
        _compile,
        _summarize_conv,
        _summarize_linear,
        hf_volume,
        image,
    )
else:  # Flat modules mounted in Modal workers.
    from count_qwen38_compiled_modal import (
        MODEL_ID,
        MODEL_REVISION,
        PROMPTS,
        TRANSFORMERS_REVISION,
        _bf16_bits,
        _compile,
        _summarize_conv,
        _summarize_linear,
        hf_volume,
        image,
    )

app = modal.App("qwen38-extended-ancilla-count")
image = image.add_local_file(
    str(Path(__file__).with_name("count_qwen38_compiled_modal.py")),
    "/root/count_qwen38_compiled_modal.py",
)


CPP_EXTRA = """
torch::Tensor eval_dynamic_bmm(torch::Tensor left, torch::Tensor right);
torch::Tensor count_dynamic_bmm(torch::Tensor left_a, torch::Tensor right_a,
                                torch::Tensor left_b, torch::Tensor right_b);
torch::Tensor count_tensor_difference(torch::Tensor left, torch::Tensor right);
"""

CUDA_EXTRA = r"""
template <typename T> __device__ float as_float(T value);
template <> __device__ float as_float<float>(float value) { return value; }
template <> __device__ float as_float<__nv_bfloat16>(__nv_bfloat16 value) {
    return __bfloat162float(value);
}
template <typename T> __device__ T from_float(float value);
template <> __device__ float from_float<float>(float value) { return value; }
template <> __device__ __nv_bfloat16 from_float<__nv_bfloat16>(float value) {
    return __float2bfloat16_rn(value);
}

template <typename T, bool paired>
__global__ void dynamic_bmm_kernel(const T* a, const T* b, const T* c,
                                   const T* d, T* output, int64_t* counts,
                                   int batches, int rows, int columns, int inner) {
    int column = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    int batch = blockIdx.z;
    if (column >= columns) return;
    float sum_a = 0.0f, sum_c = 0.0f;
    int64_t products = 0, sums = 0;
    for (int k = 0; k < inner; ++k) {
        float prod_a = __fmul_rn(as_float(a[(batch * rows + row) * inner + k]),
                                 as_float(b[(batch * inner + k) * columns + column]));
        if constexpr (paired) {
            float prod_c = __fmul_rn(as_float(c[(batch * rows + row) * inner + k]),
                                     as_float(d[(batch * inner + k) * columns + column]));
            products += __popc(__float_as_uint(prod_a) ^ __float_as_uint(prod_c));
            if (k == 0) sum_c = prod_c;
            else {
                sum_c = __fadd_rn(sum_c, prod_c);
                sums += __popc(__float_as_uint(__fadd_rn(sum_a, prod_a)) ^
                               __float_as_uint(sum_c));
            }
        }
        sum_a = k == 0 ? prod_a : __fadd_rn(sum_a, prod_a);
    }
    int index = (batch * rows + row) * columns + column;
    if constexpr (paired) {
        counts[index * 2] = products;
        counts[index * 2 + 1] = sums;
    } else output[index] = from_float<T>(sum_a);
}

template <typename T>
__global__ void tensor_difference_kernel(const T* left, const T* right,
                                         int32_t* output, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    if constexpr (sizeof(T) == 4) {
        output[index] = __popc(__float_as_uint(left[index]) ^ __float_as_uint(right[index]));
    } else {
        auto a = *reinterpret_cast<const unsigned short*>(&left[index]);
        auto b = *reinterpret_cast<const unsigned short*>(&right[index]);
        output[index] = __popc(static_cast<unsigned int>(a ^ b));
    }
}

torch::Tensor eval_dynamic_bmm(torch::Tensor left, torch::Tensor right) {
    TORCH_CHECK(left.is_cuda() && right.is_cuda() && left.is_contiguous() && right.is_contiguous());
    TORCH_CHECK(left.dim() == 3 && right.dim() == 3 && left.size(0) == right.size(0) &&
                left.size(2) == right.size(1) && left.scalar_type() == right.scalar_type());
    int batches = left.size(0), rows = left.size(1), inner = left.size(2), columns = right.size(2);
    auto out = torch::empty({batches, rows, columns}, left.options());
    dim3 grid((columns + 127) / 128, rows, batches);
    if (left.scalar_type() == torch::kBFloat16)
        dynamic_bmm_kernel<__nv_bfloat16, false><<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(left.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(right.data_ptr<at::BFloat16>()), nullptr, nullptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), nullptr,
            batches, rows, columns, inner);
    else if (left.scalar_type() == torch::kFloat32)
        dynamic_bmm_kernel<float, false><<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
            left.data_ptr<float>(), right.data_ptr<float>(), nullptr, nullptr, out.data_ptr<float>(),
            nullptr, batches, rows, columns, inner);
    else TORCH_CHECK(false, "dynamic BMM supports BF16 and FP32 only");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor count_dynamic_bmm(torch::Tensor left_a, torch::Tensor right_a,
                                torch::Tensor left_b, torch::Tensor right_b) {
    TORCH_CHECK(left_a.sizes() == left_b.sizes() && right_a.sizes() == right_b.sizes());
    TORCH_CHECK(left_a.is_contiguous() && right_a.is_contiguous() &&
                left_b.is_contiguous() && right_b.is_contiguous());
    TORCH_CHECK(left_a.scalar_type() == right_a.scalar_type() &&
                left_a.scalar_type() == left_b.scalar_type() &&
                left_a.scalar_type() == right_b.scalar_type());
    int batches = left_a.size(0), rows = left_a.size(1), inner = left_a.size(2);
    int columns = right_a.size(2);
    auto counts = torch::empty({batches, rows, columns, 2}, left_a.options().dtype(torch::kInt64));
    dim3 grid((columns + 127) / 128, rows, batches);
    if (left_a.scalar_type() == torch::kBFloat16)
        dynamic_bmm_kernel<__nv_bfloat16, true><<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(left_a.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(right_a.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(left_b.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(right_b.data_ptr<at::BFloat16>()), nullptr,
            counts.data_ptr<int64_t>(), batches, rows, columns, inner);
    else if (left_a.scalar_type() == torch::kFloat32)
        dynamic_bmm_kernel<float, true><<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
            left_a.data_ptr<float>(), right_a.data_ptr<float>(), left_b.data_ptr<float>(),
            right_b.data_ptr<float>(), nullptr, counts.data_ptr<int64_t>(),
            batches, rows, columns, inner);
    else TORCH_CHECK(false, "dynamic BMM supports BF16 and FP32 only");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return counts;
}

torch::Tensor count_tensor_difference(torch::Tensor left, torch::Tensor right) {
    TORCH_CHECK(left.is_cuda() && right.is_cuda() && left.is_contiguous() && right.is_contiguous());
    TORCH_CHECK(left.sizes() == right.sizes() && left.scalar_type() == right.scalar_type());
    auto out = torch::empty(left.sizes(), left.options().dtype(torch::kInt32));
    int count = left.numel();
    if (left.scalar_type() == torch::kBFloat16)
        tensor_difference_kernel<__nv_bfloat16><<<(count + 255) / 256, 256, 0,
            at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(left.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(right.data_ptr<at::BFloat16>()),
            out.data_ptr<int32_t>(), count);
    else if (left.scalar_type() == torch::kFloat32)
        tensor_difference_kernel<float><<<(count + 255) / 256, 256, 0,
            at::cuda::getCurrentCUDAStream()>>>(left.data_ptr<float>(), right.data_ptr<float>(),
                                                 out.data_ptr<int32_t>(), count);
    else TORCH_CHECK(false, "difference supports BF16 and FP32 only");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""


# The selected ATen results are fresh arithmetic records. View, transpose,
# split, broadcast, gather, allocation and copies are wire-routing here.
ARITHMETIC = {
    "aten::add", "aten::sub", "aten::mul", "aten::div", "aten::pow",
    "aten::neg", "aten::exp", "aten::log", "aten::log1p", "aten::sqrt",
    "aten::rsqrt", "aten::sigmoid", "aten::silu", "aten::softplus",
    "aten::tanh", "aten::mean", "aten::sum", "aten::cumsum",
    "aten::amax", "aten::_softmax", "aten::softmax", "aten::maximum", "aten::minimum",
    "aten::linalg_solve_triangular", "aten::addcmul", "aten::reciprocal",
    "aten::masked_fill",
}


def summarize_bmm(counts, left, right, difference):
    """Separate cast, product, sum and final-output records for one BMM."""
    batches, rows, inner = left.shape
    columns = right.shape[2]
    width = left.element_size() * 8
    cast_bits = (batches * rows * inner + batches * inner * columns) * 32 if width == 16 else 0
    result = {
        "batch": batches, "rows": rows, "columns": columns, "inner": inner,
        "dtype_bits": width, "cast_bits": cast_bits,
        "product_bits": batches * rows * columns * inner * 32,
        "sum_bits": batches * rows * columns * (inner - 1) * 32,
        # For FP32, the last partial sum is already the output register.
        "output_bits": batches * rows * columns * width if width == 16 else 0,
        "product_differing_bits": int(counts[..., 0].sum().item()),
        "sum_differing_bits": int(counts[..., 1].sum().item()),
        "output_differing_bits": difference if width == 16 else 0,
    }
    return result


def validate_dynamic_tile(tile):
    from qllm_compiler.compiler.mini_float import FloatProgram

    program = FloatProgram()
    left = [program.input(f"left{index}", 16) for index in range(2)]
    right = [program.input(f"right{index}", 16) for index in range(2)]
    products = [program.multiply(program.bfloat_to_float(a),
                                 program.bfloat_to_float(b))
                for a, b in zip(left, right)]
    program.float_to_bfloat(program.add(products[0], products[1]))
    branch_inputs = [dict(zip(("left0", "left1", "right0", "right1"),
                              tile[branch]["left_bits"] + tile[branch]["right_bits"]))
                     for branch in ("a", "b")]
    replay = program.compare_basis_inputs(*branch_inputs)
    row = tile["counts"]
    assert replay["retained_ancilla_qubits"] == sum(row[key] for key in
        ("cast_bits", "product_bits", "sum_bits", "output_bits"))
    assert replay["differing_ancilla_bits"] == sum(row[key] for key in
        ("cast_differing_bits", "product_differing_bits",
         "sum_differing_bits", "output_differing_bits"))
    assert replay["nodes"][-1]["left_hex"] == f"{tile['a']['output_bits']:x}"
    assert replay["nodes"][-1]["right_hex"] == f"{tile['b']['output_bits']:x}"
    return {"gate_count": replay["gate_count"],
            "retained_bits": replay["retained_ancilla_qubits"],
            "differing_bits": replay["differing_ancilla_bits"]}


def unit_lower_forward_substitution(matrix, rhs):
    import torch

    assert matrix.shape[-1] == matrix.shape[-2] == rhs.shape[-2]
    rows = []
    for index in range(matrix.shape[-1]):
        value = rhs[..., index, :]
        if index:
            products = matrix[..., index, :index].unsqueeze(-1) * torch.stack(rows, dim=-2)
            value = value - products.sum(dim=-2)
        rows.append(value)
    return torch.stack(rows, dim=-2)


def explicit_stable_softmax(values, dim, dtype=None):
    import torch

    values = values.to(dtype) if dtype is not None else values
    shifted = values - torch.amax(values, dim=dim, keepdim=True)
    exponentials = torch.exp(shifted)
    return exponentials / exponentials.sum(dim=dim, keepdim=True)


@app.function(image=image, gpu="H100", timeout=1200)
def smoke_kernel(cpp_source, cuda_source):
    import torch

    operators = _compile(cpp_source + CPP_EXTRA, cuda_source + CUDA_EXTRA,
                         name="qwen38_bfloat_ops_extended_v1",
                         extra_functions=("eval_dynamic_bmm", "count_dynamic_bmm",
                                          "count_tensor_difference"))
    left_a = torch.tensor([[[1.0, 2.0]]], dtype=torch.bfloat16, device="cuda")
    left_b = torch.tensor([[[1.0, 3.0]]], dtype=torch.bfloat16, device="cuda")
    right = torch.tensor([[[2.0], [4.0]]], dtype=torch.bfloat16, device="cuda")
    output_a = operators.eval_dynamic_bmm(left_a, right)
    output_b = operators.eval_dynamic_bmm(left_b, right)
    assert output_a.item() == 10 and output_b.item() == 14
    counts = operators.count_dynamic_bmm(left_a, right, left_b, right)
    # The first products agree; the second products (8 and 12) differ in one
    # FP32 bits. The final FP32 sums (10 and 14) differ in one bit.
    assert counts.shape == (1, 1, 1, 2)
    assert counts[0, 0, 0].tolist() == [1, 1]
    assert operators.count_tensor_difference(output_a, output_b).sum().item() == 1
    summary = summarize_bmm(counts, left_a, right, 1)
    summary["cast_differing_bits"] = int(
        operators.count_tensor_difference(left_a, left_b).sum().item())
    matrix = torch.tensor([[[1.0, 0.0, 0.0], [2.0, 1.0, 0.0],
                            [3.0, 4.0, 1.0]]], device="cuda")
    rhs = torch.tensor([[[1.0], [5.0], [20.0]]], device="cuda")
    solved = unit_lower_forward_substitution(matrix, rhs)
    assert torch.equal(solved.flatten(), torch.tensor([1.0, 3.0, 5.0], device="cuda"))
    assert torch.equal(solved, torch.linalg.solve_triangular(
        matrix, rhs, upper=False, unitriangular=True))
    logits = torch.tensor([[2.0, 3.0, 4.0]], device="cuda")
    assert torch.allclose(explicit_stable_softmax(logits, -1),
                          torch.nn.functional.softmax(logits, dim=-1), atol=1e-7)
    return {"a": {"left_bits": _bf16_bits(left_a), "right_bits": _bf16_bits(right),
                  "output_bits": _bf16_bits(output_a)[0]},
            "b": {"left_bits": _bf16_bits(left_b), "right_bits": _bf16_bits(right),
                  "output_bits": _bf16_bits(output_b)[0]},
            "counts": summary}


@app.function(image=image, gpu="H100", timeout=7200,
              volumes={"/root/.cache/huggingface": hf_volume})
def count_extended(cpp_source, cuda_source, expand_algorithms=False):
    import torch
    import transformers
    import transformers.models.qwen3_5.modeling_qwen3_5 as qwen_impl
    from torch.utils._python_dispatch import TorchDispatchMode
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    operators = _compile(cpp_source + CPP_EXTRA, cuda_source + CUDA_EXTRA,
                         name="qwen38_bfloat_ops_extended_v1",
                         extra_functions=("eval_dynamic_bmm", "count_dynamic_bmm",
                                          "count_tensor_difference"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    ids = [tokenizer.encode(prompt, add_special_tokens=False) for prompt in PROMPTS]
    assert len(ids[0]) == len(ids[1]) == 5
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=torch.bfloat16,
        attn_implementation="eager", low_cpu_mem_usage=True,
    ).eval().cuda()
    with torch.inference_mode():
        native_logits = [model(torch.tensor([branch], device="cuda"), use_cache=False,
                               logits_to_keep=1).logits.detach()
                         for branch in ids]
    linear = [(name, module) for name, module in model.named_modules()
              if (name.startswith("model.language_model.layers.") or name == "lm_head")
              and isinstance(module, torch.nn.Linear)]
    conv = [(name, module) for name, module in model.named_modules()
            if name.startswith("model.language_model.layers.") and isinstance(module, torch.nn.Conv1d)]
    assert len(linear) == 497 and len(conv) == 48
    empty_bias = torch.empty(0, dtype=torch.bfloat16, device="cuda")
    native_conv = qwen_impl.causal_conv1d_fn
    native_solve = torch.linalg.solve_triangular
    native_softmax = torch.nn.functional.softmax
    conv_index = [0]
    solve_count = [0]
    softmax_count = [0]
    linear_inputs = {name: [] for name, _ in linear}
    linear_outputs = {name: [] for name, _ in linear}
    conv_inputs = {name: [] for name, _ in conv}
    snapshots = []
    records = []
    phase = [0]
    observed_dispatch = Counter()

    def compare(a, b):
        with torch._C._DisableTorchDispatch():
            return int(operators.count_tensor_difference(a.contiguous(), b.contiguous()).sum().item())

    def flatten_matmul(left, right):
        assert left.ndim >= 2 and right.ndim >= 2
        assert left.shape[-1] == right.shape[-2]
        batch_shape = torch.broadcast_shapes(left.shape[:-2], right.shape[:-2])
        with torch._C._DisableTorchDispatch():
            lhs = left.expand(*batch_shape, *left.shape[-2:]).reshape(
                -1, left.shape[-2], left.shape[-1]).contiguous()
            rhs = right.expand(*batch_shape, *right.shape[-2:]).reshape(
                -1, right.shape[-2], right.shape[-1]).contiguous()
        return lhs, rhs, (*batch_shape, left.shape[-2], right.shape[-1])

    class ArithmeticMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            name = func._schema.name
            if phase[0] == 0:
                observed_dispatch[name] += 1
            if func in (torch.ops.aten.bmm.default, torch.ops.aten.matmul.default) and args[0].dtype in (torch.float32, torch.bfloat16):
                with torch._C._DisableTorchDispatch():
                    lhs, rhs, output_shape = flatten_matmul(args[0], args[1])
                    output = operators.eval_dynamic_bmm(lhs, rhs).reshape(output_shape)
                if phase[0] == 0:
                    snapshots.append((name, tuple(output.shape), output.dtype,
                                      output.detach().cpu(), lhs.detach().cpu(), rhs.detach().cpu()))
                else:
                    old_name, shape, dtype, old, old_lhs, old_rhs = snapshots[len(records)]
                    assert (name, tuple(output.shape), output.dtype) == (old_name, shape, dtype)
                    with torch._C._DisableTorchDispatch():
                        counted = operators.count_dynamic_bmm(
                            old_lhs.cuda(), old_rhs.cuda(), lhs, rhs)
                        cast_difference = 0
                        if dtype == torch.bfloat16:
                            cast_difference = compare(old_lhs.cuda(), lhs) + compare(old_rhs.cuda(), rhs)
                        output_difference = compare(old.cuda(), output)
                    row = summarize_bmm(counted, lhs, rhs, output_difference)
                    row["cast_differing_bits"] = cast_difference
                    row["operator"] = name
                    records.append(row)
                return output
            with torch._C._DisableTorchDispatch():
                output = func(*args, **kwargs)
            is_float_cast = (
                name in ("aten::to", "aten::type_as")
                and isinstance(args[0], torch.Tensor)
                and isinstance(output, torch.Tensor)
                and args[0].dtype != output.dtype
                and args[0].dtype in (torch.float32, torch.bfloat16)
                and output.dtype in (torch.float32, torch.bfloat16)
            )
            if name not in ARITHMETIC and not is_float_cast:
                return output
            values = (output,) if isinstance(output, torch.Tensor) else tuple(
                item for item in output if isinstance(item, torch.Tensor))
            values = tuple(value for value in values
                           if value.dtype in (torch.float32, torch.bfloat16) and value.numel())
            for value in values:
                if phase[0] == 0:
                    snapshots.append((name, tuple(value.shape), value.dtype, value.detach().cpu()))
                else:
                    old_name, shape, dtype, old = snapshots[len(records)]
                    assert (name, tuple(value.shape), value.dtype) == (old_name, shape, dtype), (
                        len(records), name, old_name, value.shape, shape)
                    records.append({"operator": name, "shape": list(value.shape),
                                    "dtype_bits": value.element_size() * 8,
                                    "kind": "cast" if is_float_cast else "macro",
                                    "output_bits": value.numel() * value.element_size() * 8,
                                    "output_differing_bits": compare(old.cuda(), value)})
            return output

    def linear_hook(name):
        def hook(module, inputs, native):
            with torch._C._DisableTorchDispatch():
                flat = inputs[0].reshape(-1, module.in_features).contiguous()
                linear_inputs[name].append(flat.detach().cpu())
                bias = module.bias.contiguous() if module.bias is not None else empty_bias
                replacement, _ = operators.eval_linear(flat, module.weight.contiguous(), bias)
                replacement = replacement.reshape(native.shape)
                linear_outputs[name].append(replacement.detach().cpu())
                return replacement
        return hook

    def compiled_conv(values, weight, bias=None, activation=None, **kwargs):
        index = conv_index[0] % len(conv)
        name, module = conv[index]
        assert weight.data_ptr() == module.weight.squeeze(1).data_ptr()
        conv_index[0] += 1
        with torch._C._DisableTorchDispatch():
            conv_inputs[name].append(values.detach().cpu())
            preactivation, _ = operators.eval_conv(values.contiguous(), weight.contiguous())
        return torch.nn.functional.silu(preactivation)

    def forward_substitution(matrix, rhs, *, upper=False, unitriangular=False, **kwargs):
        assert not upper and unitriangular and not kwargs
        solve_count[0] += 1
        return unit_lower_forward_substitution(matrix, rhs)

    def explicit_softmax(values, dim=None, dtype=None, **kwargs):
        assert dim is not None and not kwargs
        softmax_count[0] += 1
        return explicit_stable_softmax(values, dim, dtype)

    handles = [module.register_forward_hook(linear_hook(name)) for name, module in linear]
    qwen_impl.causal_conv1d_fn = compiled_conv
    if expand_algorithms:
        torch.linalg.solve_triangular = forward_substitution
        torch.nn.functional.softmax = explicit_softmax
    try:
        with torch.inference_mode(), ArithmeticMode():
            logits_a = model(torch.tensor([ids[0]], device="cuda"), use_cache=False,
                             logits_to_keep=1).logits.detach()
            phase[0] = 1
            logits_b = model(torch.tensor([ids[1]], device="cuda"), use_cache=False,
                             logits_to_keep=1).logits.detach()
    finally:
        qwen_impl.causal_conv1d_fn = native_conv
        torch.linalg.solve_triangular = native_solve
        torch.nn.functional.softmax = native_softmax
        for handle in handles:
            handle.remove()
    assert len(records) == len(snapshots)
    assert conv_index[0] == 96
    if expand_algorithms:
        assert solve_count[0] == 192 and softmax_count[0] == 32

    fixed_linear = []
    for name, module in linear:
        branch_a, branch_b = linear_inputs[name]
        with torch._C._DisableTorchDispatch():
            left, right = branch_a.cuda().contiguous(), branch_b.cuda().contiguous()
            weight = module.weight.contiguous()
            bias = module.bias.contiguous() if module.bias is not None else empty_bias
            tokens, columns, rows = left.size(0), module.in_features, module.out_features
            entry = _summarize_linear(operators.count_linear(left, right, weight, bias),
                                      tokens, rows, columns, bias.numel() != 0)
            output_a, output_b = linear_outputs[name]
            entry["module_output_bits"] = 0 if name == "lm_head" else tokens * rows * 16
            entry["module_output_differing_bits"] = (0 if name == "lm_head" else
                                                      compare(output_a.cuda(), output_b.cuda()))
            entry["retained_ancilla_bits"] += entry["module_output_bits"]
            entry["differing_ancilla_bits"] += entry["module_output_differing_bits"]
        entry["module"] = name
        fixed_linear.append(entry)
    fixed_conv = []
    for name, module in conv:
        branch_a, branch_b = conv_inputs[name]
        with torch._C._DisableTorchDispatch():
            left, right = branch_a.cuda().contiguous(), branch_b.cuda().contiguous()
            weight = module.weight.squeeze(1).contiguous()
            entry = _summarize_conv(operators.count_conv(left, right, weight),
                                    left.size(2), left.size(1), weight.size(1))
        entry["module"] = name
        fixed_conv.append(entry)

    totals = Counter()
    by_operator = {}
    for row in records:
        kind = row["operator"]
        target = by_operator.setdefault(kind, Counter())
        target["calls"] += 1
        for field, value in row.items():
            if field.endswith("_bits"):
                target[field] += value
                totals[field] += value
    bmm_calls = sum(by_operator.get(op, {}).get("calls", 0)
                    for op in ("aten::bmm", "aten::matmul"))
    assert bmm_calls > 0, "dynamic matrix products were not intercepted"
    fixed_retained = sum(row["retained_ancilla_bits"] for row in fixed_linear + fixed_conv)
    fixed_differing = sum(row["differing_ancilla_bits"] for row in fixed_linear + fixed_conv)
    macro_retained = sum(value for key, value in totals.items()
                         if key in ("cast_bits", "product_bits", "sum_bits", "output_bits"))
    macro_differing = sum(value for key, value in totals.items()
                          if key in ("cast_differing_bits", "product_differing_bits",
                                     "sum_differing_bits", "output_differing_bits"))
    return {
        "model": MODEL_ID, "model_revision": MODEL_REVISION,
        "algorithm_expansion": bool(expand_algorithms),
        "solve_calls_both_branches": solve_count[0],
        "softmax_calls_both_branches": softmax_count[0],
        "transformers_revision": TRANSFORMERS_REVISION,
        "transformers_version": transformers.__version__, "prompts": PROMPTS,
        "token_ids": ids, "event_count": len(records),
        "by_operator": {key: dict(value) for key, value in by_operator.items()},
        "records": records,
        "observed_dispatch": dict(observed_dispatch),
        "totals": dict(totals), "dynamic_matmul_calls": bmm_calls,
        "linear_calls_per_branch": len(linear), "conv_calls_per_branch": len(conv),
        "fixed_linear": fixed_linear, "fixed_conv": fixed_conv,
        "fixed_retained_bits": fixed_retained, "fixed_differing_bits": fixed_differing,
        "macro_retained_bits": macro_retained, "macro_differing_bits": macro_differing,
        "extended_retained_bits": fixed_retained + macro_retained,
        "extended_differing_bits": fixed_differing + macro_differing,
        "final_logits": [{"relative_l2_to_native": float(
            (compiled.float() - native.float()).norm().item() /
            max(native.float().norm().item(), 1e-30)),
            "native_next_token": int(native[0, -1].argmax().item()),
            "compiled_next_token": int(compiled[0, -1].argmax().item())}
            for native, compiled in zip(native_logits, (logits_a, logits_b))],
        "accounting": "dynamic BMM products/sums/casts plus arithmetic macro outputs; "
                      "includes recounted fixed-weight linears/convs and intermediate "
                      "BF16 linear outputs; excludes final logits and uncomputed scratch "
                      "within nonlinear/reduction macros",
    }


@app.local_entrypoint()
def main():
    if __package__:
        from .count_qwen_bfloat_modal import CPP_SOURCE, CUDA_SOURCE
    else:  # Flat modules mounted in Modal workers.
        from count_qwen_bfloat_modal import CPP_SOURCE, CUDA_SOURCE

    result = count_extended.remote(CPP_SOURCE, CUDA_SOURCE)
    output = Path(__file__).resolve().parents[2] / "results/qwen/qwen38_27b_extended_branch_diff.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ("by_operator", "records", "fixed_linear", "fixed_conv")}, indent=2))
    print(output)


@app.local_entrypoint()
def expanded():
    if __package__:
        from .count_qwen_bfloat_modal import CPP_SOURCE, CUDA_SOURCE
    else:  # Flat modules mounted in Modal workers.
        from count_qwen_bfloat_modal import CPP_SOURCE, CUDA_SOURCE

    result = count_extended.remote(CPP_SOURCE, CUDA_SOURCE, True)
    output = Path(__file__).resolve().parents[2] / "results/qwen/qwen38_27b_algorithm_expanded_branch_diff.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ("by_operator", "records", "fixed_linear", "fixed_conv")}, indent=2))
    print(output)


@app.local_entrypoint()
def smoke():
    if __package__:
        from .count_qwen_bfloat_modal import CPP_SOURCE, CUDA_SOURCE
    else:  # Flat modules mounted in Modal workers.
        from count_qwen_bfloat_modal import CPP_SOURCE, CUDA_SOURCE

    tile = smoke_kernel.remote(CPP_SOURCE, CUDA_SOURCE)
    print(json.dumps({"tile": tile, "gate_validation": validate_dynamic_tile(tile)}, indent=2))
