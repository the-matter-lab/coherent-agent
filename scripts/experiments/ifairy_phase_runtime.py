"""Phase-weight selection kernels, preserving the existing FP32 sum order.

The shared bank contains x*s, -(x*s), and x*(+0), each once per input.
The latter preserves signed zero. No zero addition is dropped, no scale is
moved across a sum, and each of the four real projections is rounded as before.
"""

CPP_PHASE = r"""
torch::Tensor phase_prepare(torch::Tensor input, double scale);
std::vector<torch::Tensor> phase_eval(torch::Tensor bank, torch::Tensor codes, torch::Tensor bias);
torch::Tensor phase_count(torch::Tensor left, torch::Tensor right, torch::Tensor codes, torch::Tensor bias);
"""

CUDA_PHASE = r"""
__global__ void phase_prepare_kernel(const __nv_bfloat16* input, float* bank,
                                     float scale, int count, int columns) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int token = i / columns, col = i % columns;
    float value = __bfloat162float(input[i]);
    float positive = __fmul_rn(value, scale);
    bank[(token * 3) * columns + col] = positive;
    bank[(token * 3 + 1) * columns + col] = __uint_as_float(__float_as_uint(positive) ^ 0x80000000u);
    bank[(token * 3 + 2) * columns + col] = __fmul_rn(value, 0.0f);
}

torch::Tensor phase_prepare(torch::Tensor input, double scale) {
    TORCH_CHECK(input.is_cuda() && input.is_contiguous() && input.dim() == 2 &&
                input.scalar_type() == torch::kBFloat16 && input.size(1) > 0);
    auto bank = torch::empty({input.size(0), 3, input.size(1)}, input.options().dtype(torch::kFloat32));
    phase_prepare_kernel<<<(input.numel() + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
        bank.data_ptr<float>(), float(scale), input.numel(), input.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return bank;
}

template<bool Count>
__global__ void phase_dot_kernel(const float* left, const float* right, const uint8_t* codes,
                                const __nv_bfloat16* bias, float* output, int64_t* differences,
                                int tokens, int rows, int columns, bool has_bias) {
    int row = blockIdx.x * blockDim.x + threadIdx.x, token = blockIdx.y;
    if (row >= rows || token >= tokens) return;
    const uint8_t* w = codes + row * columns;
    const float* l = left + token * 3 * columns;
    const float* r = right + token * 3 * columns;
    float a = l[w[0] * columns], b = r[w[0] * columns];
    int64_t sum_diff = 0, bias_diff = 0;
    for (int col = 1; col < columns; ++col) {
        a = __fadd_rn(a, l[w[col] * columns + col]);
        if (Count) {
            b = __fadd_rn(b, r[w[col] * columns + col]);
            sum_diff += __popc(__float_as_uint(a) ^ __float_as_uint(b));
        }
    }
    if (has_bias) {
        float offset = __bfloat162float(bias[row]);
        a = __fadd_rn(a, offset);
        if (Count) {
            b = __fadd_rn(b, offset);
            bias_diff = __popc(__float_as_uint(a) ^ __float_as_uint(b));
        }
    }
    if (Count) {
        differences[(token * rows + row) * 2] = sum_diff;
        differences[(token * rows + row) * 2 + 1] = bias_diff;
    } else output[token * rows + row] = a;
}

void phase_check(torch::Tensor bank, torch::Tensor codes, torch::Tensor bias) {
    TORCH_CHECK(bank.is_cuda() && bank.is_contiguous() && bank.dim() == 3 &&
                bank.scalar_type() == torch::kFloat32 && bank.size(1) == 3);
    TORCH_CHECK(codes.is_cuda() && codes.is_contiguous() && codes.dim() == 2 &&
                codes.scalar_type() == torch::kUInt8 && codes.size(1) == bank.size(2) && codes.size(1) > 0);
    TORCH_CHECK(bias.is_cuda() && bias.is_contiguous() && bias.scalar_type() == torch::kBFloat16 &&
                (bias.numel() == 0 || bias.numel() == codes.size(0)));
}

std::vector<torch::Tensor> phase_eval(torch::Tensor bank, torch::Tensor codes, torch::Tensor bias) {
    phase_check(bank, codes, bias);
    int tokens = bank.size(0), rows = codes.size(0), columns = codes.size(1);
    auto output = torch::empty({tokens, rows}, bank.options());
    phase_dot_kernel<false><<<dim3((rows + 127) / 128, tokens), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        bank.data_ptr<float>(), bank.data_ptr<float>(), codes.data_ptr<uint8_t>(),
        reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr<at::BFloat16>()),
        output.data_ptr<float>(), nullptr, tokens, rows, columns, bias.numel() != 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {output.to(torch::kBFloat16), output};
}

torch::Tensor phase_count(torch::Tensor left, torch::Tensor right, torch::Tensor codes, torch::Tensor bias) {
    phase_check(left, codes, bias);
    phase_check(right, codes, bias);
    TORCH_CHECK(left.sizes() == right.sizes());
    int tokens = left.size(0), rows = codes.size(0), columns = codes.size(1);
    auto output = torch::empty({tokens, rows, 2}, left.options().dtype(torch::kInt64));
    phase_dot_kernel<true><<<dim3((rows + 127) / 128, tokens), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        left.data_ptr<float>(), right.data_ptr<float>(), codes.data_ptr<uint8_t>(),
        reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr<at::BFloat16>()),
        nullptr, output.data_ptr<int64_t>(), tokens, rows, columns, bias.numel() != 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""


def compile_phase_plan(weights):
    """Validate the fixed alphabet once, before executing either branch."""
    import torch

    if weights.dtype != torch.bfloat16 or weights.ndim != 2 or not weights.numel():
        raise ValueError("phase weights must be a nonempty BF16 matrix")
    magnitude = weights.abs()
    scale = magnitude.max()
    if not bool(torch.isfinite(scale) & (scale > 0)) or not bool(((magnitude == 0) | (magnitude == scale)).all()):
        raise ValueError("phase weights require exactly one finite nonzero magnitude")
    if bool(((weights == 0) & weights.signbit()).any()):
        raise ValueError("negative-zero weights are outside the phase alphabet")
    codes = torch.where(weights == 0, 2, torch.where(weights < 0, 1, 0)).to(torch.uint8).contiguous()
    return {"scale": float(scale), "codes": codes, "weights": weights,
            "coefficient_counts": [int((codes == i).sum()) for i in range(3)]}


def summarize_phase(ledger, previous, flat, plan, bias, bank, output):
    old = previous.to(flat.device)
    old_bank = ledger.ops.phase_prepare(old, plan["scale"])
    first, _ = ledger.ops.phase_eval(old_bank, plan["codes"], bias)
    raw = ledger.ops.phase_count(old_bank, bank, plan["codes"], bias)
    t, k = flat.shape
    n = plan["codes"].size(0)
    bits = {"cast": t * k * 32, "product": t * k * 32,
            "sign": t * k * 32, "zero": t * k * 32,
            "sum": t * n * (k - 1) * 32, "bias": t * n * 32 if bias.numel() else 0,
            "output": t * n * 16}
    differences = {"cast": ledger.difference(old.float(), flat.float()),
                   "product": ledger.difference(old_bank[:, 0], bank[:, 0]),
                   "sign": ledger.difference(old_bank[:, 1], bank[:, 1]),
                   "zero": ledger.difference(old_bank[:, 2], bank[:, 2]),
                   "sum": int(raw[:, :, 0].sum()), "bias": int(raw[:, :, 1].sum()),
                   "output": ledger.difference(first, output)}
    row = {"tokens": t, "rows": n, "columns": k, "has_bias": bool(bias.numel()),
           "scale": plan["scale"], "coefficient_counts": plan["coefficient_counts"],
           "retained_ancilla_bits": sum(bits.values()),
           "differing_ancilla_bits": sum(differences.values())}
    row.update({key + "_bits": value for key, value in bits.items()})
    row.update({key + "_differing_bits": value for key, value in differences.items()})
    return row
