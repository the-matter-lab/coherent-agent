"""Exact FP16/E8P dots with reusable INT64 accumulators.

Inputs are encoded in signed 41-bit fixed-point words (unit 2^-24), E8P
weights are fixed signed odd integers divided by four, and the final sum
is rounded directly from unit 2^-26 to FP16. Clean operator scratch is not
retained. This changes the rounding order of the old FP32 sum history.
"""

CPP_FIXED = r"""
torch::Tensor quip_encode(torch::Tensor input);
torch::Tensor quip_accumulate(torch::Tensor input, torch::Tensor weights);
torch::Tensor quip_round(torch::Tensor input);
torch::Tensor quip_integer_difference(torch::Tensor left, torch::Tensor right, int64_t bits);
"""
CUDA_FIXED = r"""
__global__ void quip_encode_kernel(const uint16_t* input, int64_t* output, int64_t size) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size) return;
    unsigned word = input[i], exponent = (word >> 10) & 31, fraction = word & 1023;
    int64_t magnitude = exponent ? (int64_t(1024 + fraction) << (exponent - 1)) : fraction;
    output[i] = (word & 32768) ? -magnitude : magnitude;
}
torch::Tensor quip_encode(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda() && input.is_contiguous() && input.scalar_type() == torch::kFloat16);
    auto output = torch::empty(input.sizes(), input.options().dtype(torch::kInt64));
    quip_encode_kernel<<<(input.numel()+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint16_t*>(input.data_ptr<at::Half>()),output.data_ptr<int64_t>(),input.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
__global__ void quip_accumulate_kernel(const int64_t* input, const int8_t* weights,
                                      int64_t* output, int tokens, int rows, int columns) {
    int row = blockIdx.x * blockDim.x + threadIdx.x, token = blockIdx.y;
    if (row >= rows || token >= tokens) return;
    int64_t accumulator = 0;
    for (int col=0; col<columns; ++col)
        accumulator += input[token*columns+col] * int64_t(weights[row*columns+col]);
    output[token*rows+row] = accumulator;
}
torch::Tensor quip_accumulate(torch::Tensor input, torch::Tensor weights) {
    TORCH_CHECK(input.is_cuda() && weights.is_cuda() && input.is_contiguous() && weights.is_contiguous());
    TORCH_CHECK(input.scalar_type()==torch::kInt64 && weights.scalar_type()==torch::kInt8);
    TORCH_CHECK(input.dim()==2 && weights.dim()==2 && input.size(1)==weights.size(1));
    auto output=torch::empty({input.size(0),weights.size(0)},input.options());
    quip_accumulate_kernel<<<dim3((weights.size(0)+127)/128,input.size(0)),128,0,at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<int64_t>(),weights.data_ptr<int8_t>(),output.data_ptr<int64_t>(),
        input.size(0),weights.size(0),input.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
__global__ void quip_round_kernel(const int64_t* input, uint16_t* output, int64_t size) {
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=size) return;
    int64_t value=input[i];
    uint16_t sign=value<0 ? 32768 : 0;
    uint64_t magnitude=value<0 ? uint64_t(-value) : uint64_t(value);
    int shift=magnitude ? max(2, 63-__clzll(magnitude)-10) : 2;
    uint64_t q=magnitude>>shift, remainder=magnitude&((uint64_t(1)<<shift)-1);
    uint64_t halfway=uint64_t(1)<<(shift-1);
    if(remainder>halfway || (remainder==halfway && (q&1))) ++q;
    if(q==2048) {q>>=1; ++shift;}
    int exponent=shift-1;
    uint16_t word;
    if(q<1024) word=uint16_t(q);
    else if(exponent>=31) word=31744;
    else word=uint16_t((exponent<<10)|(q-1024));
    output[i]=sign|word;
}
torch::Tensor quip_round(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda() && input.is_contiguous() && input.scalar_type()==torch::kInt64);
    auto output=torch::empty(input.sizes(),input.options().dtype(torch::kFloat16));
    quip_round_kernel<<<(input.numel()+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<int64_t>(),reinterpret_cast<uint16_t*>(output.data_ptr<at::Half>()),input.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
__global__ void quip_difference_kernel(const int64_t* left,const int64_t* right,int64_t* output,
                                      int64_t size,uint64_t mask) {
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<size) output[i]=__popcll((uint64_t(left[i])^uint64_t(right[i]))&mask);
}
torch::Tensor quip_integer_difference(torch::Tensor left,torch::Tensor right,int64_t bits) {
    TORCH_CHECK(left.is_cuda() && right.is_cuda() && left.is_contiguous() && right.is_contiguous());
    TORCH_CHECK(left.scalar_type()==torch::kInt64 && right.scalar_type()==torch::kInt64 && left.sizes()==right.sizes());
    TORCH_CHECK(bits==41 || bits==64);
    auto output=torch::empty({left.numel()},left.options());
    uint64_t mask=bits==64 ? ~uint64_t(0) : (uint64_t(1)<<bits)-1;
    quip_difference_kernel<<<(left.numel()+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(
        left.data_ptr<int64_t>(),right.data_ptr<int64_t>(),output.data_ptr<int64_t>(),left.numel(),mask);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""


def compile_fixed_plan(weights):
    import torch
    scaled = weights.float() * 4
    if not bool(torch.isfinite(scaled).all() & (scaled == scaled.round()).all() &
                (scaled.abs() <= 11).all() & (scaled.abs().remainder(2) == 1).all()):
        raise AssertionError("unexpected E8P coefficient alphabet")
    k = weights.size(1)
    bound = 65504 * 2**24 * 11 * k
    if bound >= 2**63:
        raise ValueError("E8P dot exceeds the signed INT64 bound")
    return {"weights": weights, "coefficients": scaled.to(torch.int8).contiguous(),
            "absolute_sum_bound": bound}


def exact_reference(encoded, coefficients):
    """All FP64 dot terms and partial sums are exact after radix splitting."""
    high = encoded.div(2**24, rounding_mode="floor")
    low = encoded - high * 2**24
    # For K <= 11008, each low partial sum has magnitude < 2^41, and
    # each high partial sum < 2^34. Both are exactly representable in FP64.
    high_sum = high.double() @ coefficients.double().T
    low_sum = low.double() @ coefficients.double().T
    return high_sum.to(encoded.dtype) * 2**24 + low_sum.to(encoded.dtype)


def fixed_linear(ledger, value, plan, name):
    import torch
    with torch._C._DisableTorchDispatch():
        shape = value.shape
        flat = value.reshape(-1, shape[-1]).contiguous()
        if not bool(torch.isfinite(flat).all()):
            raise AssertionError("nonfinite FP16 fixed-point input")
        encoded = ledger.ops.quip_encode(flat)
        # Exact independent conversion reference for every activation.
        if not torch.equal(encoded, (flat.double() * 2**24).to(torch.int64)):
            raise AssertionError("FP16 encoding mismatch")
        accumulator = ledger.ops.quip_accumulate(encoded, plan["coefficients"])
        reference = exact_reference(encoded, plan["coefficients"])
        if not torch.equal(accumulator, reference):
            raise AssertionError(f"exact E8P dot mismatch at {name}")
        ledger.integer_reference_checks += accumulator.numel()
        output = ledger.ops.quip_round(accumulator)
        if not bool(torch.isfinite(output).all()):
            raise AssertionError(f"nonfinite fixed-point output at {name}")
        # A finite half result implies |accumulator| < 2^43, hence this FP64
        # reference is exact. The error is only one final FP16 rounding.
        exact = reference.double() * 2.**-26
        bound = 2.**-11 * exact.abs() + 2.**-25
        error = (output.double() - exact).abs()
        ratio = float((error / bound).max())
        if ratio > 1.0001:
            raise AssertionError(f"fixed-point rounding bound failed at {name}")
        ledger.precision.append({"operator":name,"phase":ledger.phase,"sampled_values":output.numel(),
                                 "all_finite":True,"max_error_to_bound":ratio})
        # The old arithmetic is a diagnostic on these same incoming activations.
        legacy, _ = ledger.ops.eval_linear(flat, plan["weights"], torch.empty(0,dtype=value.dtype,device=value.device))
        ledger.integer_legacy_differing_bits += ledger.difference(legacy, output)
        ledger.integer_legacy_relative_l2.append(float((legacy.float()-output.float()).norm()/legacy.float().norm().clamp_min(1e-30)))
        call = ledger.calls[name]
        ledger.calls[name] += 1
        old = ledger.push("fixed_dot",(name,call,tuple(flat.shape),tuple(plan["weights"].shape)),
                          (encoded.cpu(),accumulator.cpu(),output.cpu()))
        if ledger.phase:
            old_encoded,old_accumulator,old_output=(item.to(value.device) for item in old)
            t,n = accumulator.shape
            row={"kind":"fixed_inplace_dot","operator":name,"call":call,"tokens":t,"rows":n,
                 "columns":flat.size(1),"input_encoding_bits":41,"accumulator_bits":64,
                 "absolute_sum_bound":plan["absolute_sum_bound"],
                 "encoding_bits":encoded.numel()*41,"accumulation_bits":accumulator.numel()*64,
                 "output_bits":output.numel()*16,
                 "encoding_differing_bits":int(ledger.ops.quip_integer_difference(old_encoded,encoded,41).sum()),
                 "accumulation_differing_bits":int(ledger.ops.quip_integer_difference(old_accumulator,accumulator,64).sum()),
                 "output_differing_bits":ledger.difference(old_output,output)}
            row["retained_ancilla_bits"]=sum(row[key+"_bits"] for key in ("encoding","accumulation","output"))
            row["differing_ancilla_bits"]=sum(row[key+"_differing_bits"] for key in ("encoding","accumulation","output"))
            ledger.records.append(row)
        return output.reshape(*shape[:-1],output.size(-1))
