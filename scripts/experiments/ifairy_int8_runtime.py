"""INT8 phase projections with exact, in-place INT32 accumulation.

Activation quantization keeps the checkpoint's BF16 scale/round/clamp steps.
The integer dot is scaled once in FP32 and rounded to BF16 per real projection.
It defines a different finite-bit trajectory from dequantizing every input
before an ordered floating dot. Both are compared explicitly, not equated.
"""

CPP_INT8 = r"""
torch::Tensor int8_phase_dot(torch::Tensor input, torch::Tensor weights);
torch::Tensor count_integer_difference(torch::Tensor left, torch::Tensor right);
"""

CUDA_INT8 = r"""
__global__ void int8_phase_dot_kernel(const int8_t* input, const int8_t* weights,
                                      int32_t* output, int tokens, int rows, int columns) {
    int row = blockIdx.x * blockDim.x + threadIdx.x, token = blockIdx.y;
    if (row >= rows || token >= tokens) return;
    int32_t accumulator = 0;
    for (int col = 0; col < columns; ++col) {
        int8_t weight = weights[row * columns + col];
        int32_t value = input[token * columns + col];
        if (weight == 1) accumulator += value;
        else if (weight == -1) accumulator -= value;
    }
    output[token * rows + row] = accumulator;
}

torch::Tensor int8_phase_dot(torch::Tensor input, torch::Tensor weights) {
    TORCH_CHECK(input.is_cuda() && weights.is_cuda() && input.is_contiguous() && weights.is_contiguous());
    TORCH_CHECK(input.scalar_type() == torch::kInt8 && weights.scalar_type() == torch::kInt8);
    TORCH_CHECK(input.dim() == 2 && weights.dim() == 2 && input.size(1) == weights.size(1));
    TORCH_CHECK(input.size(1) > 0 && input.size(1) <= 16777215);
    int tokens = input.size(0), rows = weights.size(0), columns = input.size(1);
    auto output = torch::empty({tokens, rows}, input.options().dtype(torch::kInt32));
    int8_phase_dot_kernel<<<dim3((rows + 127) / 128, tokens), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<int8_t>(), weights.data_ptr<int8_t>(), output.data_ptr<int32_t>(), tokens, rows, columns);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

template<typename T, unsigned int Mask>
__global__ void integer_difference_kernel(const T* left, const T* right, int64_t* output, int64_t count) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) output[i] = __popc((unsigned(left[i]) ^ unsigned(right[i])) & Mask);
}

torch::Tensor count_integer_difference(torch::Tensor left, torch::Tensor right) {
    TORCH_CHECK(left.is_cuda() && right.is_cuda() && left.is_contiguous() && right.is_contiguous());
    TORCH_CHECK(left.sizes() == right.sizes() && left.scalar_type() == right.scalar_type());
    TORCH_CHECK(left.scalar_type() == torch::kInt8 || left.scalar_type() == torch::kInt32);
    auto output = torch::empty({left.numel()}, left.options().dtype(torch::kInt64));
    if (!left.numel()) return output;
    if (left.scalar_type() == torch::kInt8) {
        integer_difference_kernel<int8_t, 255u><<<(left.numel() + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            left.data_ptr<int8_t>(), right.data_ptr<int8_t>(), output.data_ptr<int64_t>(), left.numel());
    } else {
        integer_difference_kernel<int32_t, 0xffffffffu><<<(left.numel() + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            left.data_ptr<int32_t>(), right.data_ptr<int32_t>(), output.data_ptr<int64_t>(), left.numel());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""


def compile_int8_plan(weights):
    import torch
    if __package__:
        from .ifairy_phase_runtime import compile_phase_plan
    else:  # Flat modules mounted in Modal workers.
        from ifairy_phase_runtime import compile_phase_plan

    plan = compile_phase_plan(weights)
    # Integers, indices and signs here are fixed checkpoint data.
    plan["signs"] = weights.sign().to(torch.int8).contiguous()
    if weights.size(1) * 128 >= 2**24:
        raise ValueError("this contract requires an exact INT32-to-FP32 conversion")
    return plan


def record_cast(ledger, name, value):
    """Account for conversions whose integer side is outside float dispatch."""
    import torch

    with torch._C._DisableTorchDispatch():
        integer = value.dtype == torch.int8
        kind = "integer_result_macro" if integer else "scalar_result_macro"
        old = ledger.push(kind, (name, tuple(value.shape), str(value.dtype)), value.detach().cpu().clone())
        if ledger.phase:
            diff = (int(ledger.ops.count_integer_difference(old.to(value.device).contiguous(), value.contiguous()).sum())
                    if integer else ledger.difference(old.to(value.device), value))
            ledger.records.append({"kind": kind, "operator": name, "shape": list(value.shape),
                                   "dtype_bits": 8 if integer else 32,
                                   "retained_ancilla_bits": value.numel() * (8 if integer else 32),
                                   "differing_ancilla_bits": diff})
    return value


def quantize_activation(ledger, value, name):
    """Retain quantizer results under the existing scalar-result boundary."""
    import torch

    scale = 127.0 / value.abs().max(dim=-1, keepdim=True).values.clamp_(min=1e-5)
    rounded = (value * scale).contiguous()
    rounded.round_()
    rounded.clamp_(-128, 127)
    with torch._C._DisableTorchDispatch():
        if not bool(torch.isfinite(rounded).all() & torch.isfinite(scale).all() & (scale > 0).all()):
            raise AssertionError("nonfinite or invalid INT8 quantizer output")
        integer = rounded.to(torch.int8)
    record_cast(ledger, name + "/to_int8", integer)
    return integer, scale


def integer_dot(ledger, value, plan, name):
    import torch
    from qllm_compiler.compiler.int8_phase import scratch_peak

    with torch._C._DisableTorchDispatch():
        k = value.size(-1)
        flat = value.reshape(-1, k).contiguous()
        accumulator = ledger.ops.int8_phase_dot(flat, plan["signs"])
        # All products and all possible partial sums are exact in FP64 here.
        reference = flat.double() @ plan["signs"].double().T
        if not torch.equal(accumulator.double(), reference):
            raise AssertionError(f"integer dot mismatch at {name}")
        ledger.integer_reference_checks += accumulator.numel()
        call = ledger.calls[name]
        ledger.calls[name] += 1
        old = ledger.push("int8_dot", (name, call, tuple(flat.shape), tuple(plan["signs"].shape)),
                          accumulator.detach().cpu())
        if ledger.phase:
            t, n = accumulator.shape
            diff = int(ledger.ops.count_integer_difference(old.to(value.device), accumulator).sum())
            ledger.records.append({"kind": "int8_inplace_dot", "operator": name, "call": call,
                                   "tokens": t, "rows": n, "columns": k, "accumulator_bits": 32,
                                   "absolute_sum_bound": 128 * k,
                                   "coefficient_counts": plan["coefficient_counts"],
                                   "integer_updates": t * sum(plan["coefficient_counts"][:2]),
                                   "clean_scratch_peak_bits": scratch_peak(32),
                                   "retained_ancilla_bits": t * n * 32, "differing_ancilla_bits": diff})
        result = accumulator.reshape(*value.shape[:-1], accumulator.size(-1)).float()
    return record_cast(ledger, name + "/int32_to_float", result)


def scaled_projection(ledger, value, scale, plan, name):
    import torch

    accumulated = integer_dot(ledger, value, plan, name)
    factor = plan["scale"] / scale.float()
    scaled = accumulated * factor
    output = scaled.to(torch.bfloat16)
    with torch._C._DisableTorchDispatch():
        reference = accumulated.double() * plan["scale"] / scale.double()
        bound = 4 * 2.**-24 * reference.abs() + 2.**-8 * scaled.double().abs() + 2.**-134
        error = (output.double() - reference).abs()
        ratio = float((error / bound.clamp_min(1e-300)).max())
        finite = bool(torch.isfinite(output).all() & torch.isfinite(scaled).all())
        ledger.precision.append({"operator": name, "phase": ledger.phase, "sampled_values": output.numel(),
                                 "max_error_to_bound": ratio, "all_finite": finite})
        if not finite or ratio > 1.0001:
            raise AssertionError(f"integer projection scaling precision failed: {name}")
        # Diagnostic only. Reference arithmetic creates no counted registers.
        dequantized = (value.to(torch.bfloat16) / scale).reshape(-1, value.size(-1)).contiguous()
        old_output, _ = ledger.ops.eval_linear(dequantized, plan["weights"],
                                              torch.empty(0, dtype=torch.bfloat16, device=value.device))
        new_output = output.reshape_as(old_output)
        ledger.integer_legacy_differing_bits += ledger.difference(old_output, new_output)
        ledger.integer_legacy_relative_l2.append(float((new_output.float() - old_output.float()).norm() /
                                                       old_output.float().norm().clamp_min(1e-30)))
    return output


def complex_int8_forward(ledger, real, imag, real_plan, imag_plan, name):
    qr, sr = quantize_activation(ledger, real, name + "/real")
    qi, si = quantize_activation(ledger, imag, name + "/imag")
    rr = scaled_projection(ledger, qr, sr, real_plan, name + "/real_real")
    ii = scaled_projection(ledger, qi, si, imag_plan, name + "/imag_imag")
    ri = scaled_projection(ledger, qr, sr, imag_plan, name + "/real_imag")
    ir = scaled_projection(ledger, qi, si, real_plan, name + "/imag_real")
    return rr + ii, ri - ir
