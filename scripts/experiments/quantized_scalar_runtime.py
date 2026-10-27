"""Value-executed scalar-dot ledgers shared by iFairy and QuIP#.

Every dot product and running sum is evaluated in the emitted arithmetic order.
No module-output size scaling or interpolation is used. Nonlinear/reduction
result macros have the same allocation boundary as the existing Qwen runs and
are reported separately from the gate-validated dot histories.
"""

from collections import Counter

import torch
from torch.utils._python_dispatch import TorchDispatchMode

if __package__:
    from .count_qwen38_compiled_modal import _summarize_linear
    from .count_qwen38_extended_modal import ARITHMETIC, CPP_EXTRA, CUDA_EXTRA, summarize_bmm
    from .count_qwen_bfloat_modal import CPP_SOURCE, CUDA_SOURCE
    from .ifairy_phase_runtime import CPP_PHASE, CUDA_PHASE, summarize_phase
    from .ifairy_int8_runtime import CPP_INT8, CUDA_INT8
    from .quip_fixed_runtime import CPP_FIXED, CUDA_FIXED
else:  # Flat modules mounted in Modal workers.
    from count_qwen38_compiled_modal import _summarize_linear
    from count_qwen38_extended_modal import ARITHMETIC, CPP_EXTRA, CUDA_EXTRA, summarize_bmm
    from count_qwen_bfloat_modal import CPP_SOURCE, CUDA_SOURCE
    from ifairy_phase_runtime import CPP_PHASE, CUDA_PHASE, summarize_phase
    from ifairy_int8_runtime import CPP_INT8, CUDA_INT8
    from quip_fixed_runtime import CPP_FIXED, CUDA_FIXED


def compile_operators(half=False):
    from torch.utils.cpp_extension import load_inline

    source = CUDA_SOURCE + CUDA_EXTRA + ("" if half else CUDA_PHASE + CUDA_INT8)
    if half:
        for old, new in (("cuda_bf16.h", "cuda_fp16.h"),
                         ("__nv_bfloat16", "__half"),
                         ("__bfloat162float", "__half2float"),
                         ("__float2bfloat16_rn", "__float2half_rn"),
                         ("torch::kBFloat16", "torch::kFloat16"),
                         ("at::BFloat16", "at::Half")):
            source = source.replace(old, new)
        source += CUDA_FIXED
    return load_inline(
        name="quantized_scalar_half_fixed_v1" if half else "quantized_scalar_bfloat_int8_v1",
        cpp_sources=CPP_SOURCE + CPP_EXTRA + (CPP_FIXED if half else CPP_PHASE + CPP_INT8), cuda_sources=source,
        functions=["count_linear", "eval_linear", "eval_dynamic_bmm",
                   "count_dynamic_bmm", "count_tensor_difference"] +
                  (["quip_encode", "quip_accumulate", "quip_round", "quip_integer_difference"] if half else ["phase_prepare", "phase_eval", "phase_count",
                                    "int8_phase_dot", "count_integer_difference"]),
        with_cuda=True, extra_cuda_cflags=["--fmad=false"], verbose=False,
    )


EXTRA_ARITHMETIC = {
    "aten::abs", "aten::round", "aten::round_", "aten::clamp", "aten::clamp_",
    "aten::clamp_min", "aten::max", "aten::relu", "aten::relu_",
    "aten::div_", "aten::mul_", "aten::add_", "aten::sub_",
}


class ScalarLedger(TorchDispatchMode):
    def __init__(self, operators, final_weight, phase_plans=None):
        super().__init__()
        self.ops = operators
        self.final_weight = final_weight
        self.phase = 0
        self.snapshots = []
        self.records = []
        self.observed = Counter()
        self.calls = Counter()
        self.precision = []
        # Keep storage alive while its address marks an external output. A bare
        # pointer can be recycled for an unrelated tensor in the other branch.
        self.final_values = {}
        self.phase_plans = phase_plans or {}
        self.phase_reference_checks = 0
        self.integer_reference_checks = 0
        self.integer_legacy_differing_bits = 0
        self.integer_legacy_relative_l2 = []

    def difference(self, left, right):
        # FP16/BF16 promotion has different bit layout: compare promoted words
        # explicitly whenever the destination is FP32.
        return int(self.ops.count_tensor_difference(left.contiguous(), right.contiguous()).sum().item())

    def push(self, kind, signature, payload):
        if self.phase == 0:
            self.snapshots.append((kind, signature, payload))
            return None
        old_kind, old_signature, old = self.snapshots[len(self.records)]
        if (kind, signature) != (old_kind, old_signature):
            raise AssertionError(f"unaligned scalar operation: {(kind, signature)} != {(old_kind, old_signature)}")
        return old

    def linear(self, value, weights, bias=None, name="linear"):
        with torch._C._DisableTorchDispatch():
            original_shape = value.shape
            final = weights.data_ptr() == self.final_weight.data_ptr()
            # Only the last-token logits are consumed during generation.
            if final and value.ndim == 3:
                value = value[:, -1:, :]
            flat = value.reshape(-1, weights.size(1)).contiguous()
            weights = weights.contiguous()
            bias = bias.contiguous() if bias is not None else torch.empty(0, dtype=value.dtype, device=value.device)
            plan = self.phase_plans.get(weights.data_ptr())
            if plan is None:
                output, accum = self.ops.eval_linear(flat, weights, bias)
            else:
                if final:
                    raise ValueError("phase lowering applies to internal complex projections only")
                bank = self.ops.phase_prepare(flat, plan["scale"])
                output, accum = self.ops.phase_eval(bank, plan["codes"], bias)
                # Verify every output word and FP32 accumulator in both branches,
                # including signed zero, against the previous arithmetic contract.
                reference_output, reference_accum = self.ops.eval_linear(flat, weights, bias)
                if (self.difference(output, reference_output) or
                        self.difference(accum, reference_accum)):
                    raise AssertionError(f"phase lowering changed dot output at {name}")
                self.phase_reference_checks += output.numel()
            call = self.calls[name]
            self.calls[name] += 1
            signature = (name, call, tuple(flat.shape), tuple(weights.shape), str(value.dtype), final)
            previous = self.push("linear", signature, flat.detach().cpu())
            if self.phase:
                if plan is not None:
                    row = summarize_phase(self, previous, flat, plan, bias, bank, output)
                    row.update(kind="phase_shared_dot", operator=name, call=call)
                else:
                    raw = self.ops.count_linear(previous.cuda(), flat, weights, bias)
                    row = _summarize_linear(raw, flat.size(0), weights.size(0), weights.size(1), bias.numel() != 0)
                    first, _ = self.ops.eval_linear(previous.cuda(), weights, bias)
                    output_bits = 0 if final else output.numel() * 16
                    output_diff = 0 if final else self.difference(first, output)
                    row.update(kind="scalar_dot", operator=name, call=call,
                               output_bits=output_bits, output_differing_bits=output_diff)
                    row["retained_ancilla_bits"] += output_bits
                    row["differing_ancilla_bits"] += output_diff
                self.records.append(row)
            # Audit a deterministic subset of actual rows against FP64, at
            # every call; avoid a second full model-sized FP64 multiplication.
            selected = torch.linspace(0, weights.size(0) - 1, min(4, weights.size(0)), device=value.device).long()
            reference = flat[:1].double() @ weights[selected].double().T
            if bias.numel():
                reference += bias[selected].double()
            terms = flat[:1].double().abs() @ weights[selected].double().abs().T
            n = flat.size(1) + int(bias.numel() != 0)
            gamma = n * 2.0**-24 / (1 - n * 2.0**-24)
            eps = 2.0**(-11 if value.dtype == torch.float16 else -8)
            subnormal = 2.0**(-25 if value.dtype == torch.float16 else -134)
            # Covers rounded products as well as ordered sums, then output cast.
            bound = gamma * terms + eps * accum[:1, selected].double().abs() + subnormal
            error = (output[:1, selected].double() - reference).abs()
            finite = bool(torch.isfinite(output).all() and torch.isfinite(accum).all())
            ratio = float((error / bound.clamp_min(1e-300)).max())
            self.precision.append({"operator": name, "phase": self.phase,
                                   "sampled_values": selected.numel(), "max_error_to_bound": ratio,
                                   "all_finite": finite})
            if not finite or ratio > 1.0001:
                raise AssertionError(f"precision contract failed at {name}: {self.precision[-1]}")
            shape = (*original_shape[:-1], weights.size(0))
            if final and len(shape) == 3:
                shape = (shape[0], 1, shape[2])
            result = output.reshape(shape)
            if final:
                self.final_values[result.data_ptr()] = result
            return result

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = func._schema.name
        if self.phase == 0:
            self.observed[name] += 1
        if func in (torch.ops.aten.bmm.default, torch.ops.aten.mm.default, torch.ops.aten.matmul.default):
            with torch._C._DisableTorchDispatch():
                left, right = args[:2]
                if left.dtype not in (torch.bfloat16, torch.float16, torch.float32):
                    raise TypeError(f"unsupported dot dtype {left.dtype}")
                batch = torch.broadcast_shapes(left.shape[:-2], right.shape[:-2])
                lhs = left.expand(*batch, *left.shape[-2:]).reshape(-1, *left.shape[-2:]).contiguous()
                rhs = right.expand(*batch, *right.shape[-2:]).reshape(-1, *right.shape[-2:]).contiguous()
                output = self.ops.eval_dynamic_bmm(lhs, rhs)
                previous = self.push("dot", (name, tuple(lhs.shape), tuple(rhs.shape), str(lhs.dtype)),
                                     (lhs.detach().cpu(), rhs.detach().cpu()))
                if self.phase:
                    old_lhs, old_rhs = [value.cuda() for value in previous]
                    raw = self.ops.count_dynamic_bmm(old_lhs, old_rhs, lhs, rhs)
                    old_output = self.ops.eval_dynamic_bmm(old_lhs, old_rhs)
                    row = summarize_bmm(raw, lhs, rhs, self.difference(old_output, output))
                    # A cast's differing bits belong to its FP32 destination.
                    row["cast_differing_bits"] = (self.difference(old_lhs.float(), lhs.float()) +
                                                   self.difference(old_rhs.float(), rhs.float())) if lhs.element_size() == 2 else 0
                    row.update(kind="scalar_dot", operator=name)
                    row["retained_ancilla_bits"] = sum(row[key] for key in ("cast_bits", "product_bits", "sum_bits", "output_bits"))
                    row["differing_ancilla_bits"] = sum(row[key] for key in ("cast_differing_bits", "product_differing_bits", "sum_differing_bits", "output_differing_bits"))
                    self.records.append(row)
                return output.reshape(*batch, left.shape[-2], right.shape[-1])
        with torch._C._DisableTorchDispatch():
            output = func(*args, **kwargs)
            is_cast = (name in ("aten::to", "aten::type_as", "aten::_to_copy")
                       and isinstance(args[0], torch.Tensor) and isinstance(output, torch.Tensor)
                       and args[0].dtype != output.dtype
                       and args[0].dtype in (torch.float16, torch.bfloat16, torch.float32)
                       and output.dtype in (torch.float16, torch.bfloat16, torch.float32))
            if is_cast and args[0].data_ptr() in self.final_values:
                # Llama returns FP32 logits after an FP16 head. Both widths are
                # external outputs, not retained arithmetic ancilla registers.
                self.final_values[output.data_ptr()] = output
                return output
            if name not in ARITHMETIC | EXTRA_ARITHMETIC and not is_cast:
                return output
            values = (output,) if isinstance(output, torch.Tensor) else output
            for value in values:
                if not isinstance(value, torch.Tensor) or value.dtype not in (torch.float16, torch.bfloat16, torch.float32) or not value.numel():
                    continue
                old = self.push("scalar_result", (name, tuple(value.shape), str(value.dtype)), value.detach().cpu().clone())
                if self.phase:
                    bits = value.numel() * value.element_size() * 8
                    diff = self.difference(old.cuda(), value)
                    self.records.append({"kind": "scalar_result_macro", "operator": name,
                                         "shape": list(value.shape), "dtype_bits": value.element_size() * 8,
                                         "retained_ancilla_bits": bits, "differing_ancilla_bits": diff})
            return output

    def second_branch(self):
        self.phase = 1
        self.calls.clear()

    def summary(self):
        if len(self.records) != len(self.snapshots):
            raise AssertionError("the two scalar graphs did not finish at the same address")
        grouped = {}
        for row in self.records:
            aggregate = grouped.setdefault(row["kind"], Counter())
            aggregate["calls"] += 1
            for field in ("retained_ancilla_bits", "differing_ancilla_bits"):
                aggregate[field] += row[field]
        return {"retained_bits": sum(row["retained_ancilla_bits"] for row in self.records),
                "differing_bits": sum(row["differing_ancilla_bits"] for row in self.records),
                "by_kind": {key: dict(value) for key, value in grouped.items()},
                "records": self.records, "observed_dispatch": dict(self.observed),
                "phase_reference_checks": self.phase_reference_checks,
                "integer_reference_checks": self.integer_reference_checks,
                "integer_legacy_differing_bits": self.integer_legacy_differing_bits,
                "integer_legacy_max_projection_relative_l2": max(self.integer_legacy_relative_l2, default=0.),
                "precision": {"all_finite": all(row["all_finite"] for row in self.precision),
                              "sampled_values": sum(row["sampled_values"] for row in self.precision),
                              "max_error_to_bound": max(row["max_error_to_bound"] for row in self.precision)}}


def hadamard_expanded(value, had, k, transpose=False):
    """Explicit butterfly additions/subtractions plus the fixed K-point block."""
    import math

    n = value.size(-1)
    result = value.float().reshape(-1, k, n // k)
    width = 1
    while width < n // k:
        blocks = result.reshape(*result.shape[:-1], -1, 2, width)
        a, b = blocks[..., 0, :], blocks[..., 1, :]
        result = torch.stack((a + b, a - b), dim=-2).reshape(result.shape)
        width *= 2
    result = result * (1 / math.sqrt(n))
    if k > 1:
        # Static Hadamard tables are compiled constants, including their casts.
        with torch._C._DisableTorchDispatch():
            fixed = had.T if transpose else had
            fixed = fixed.to(result.device).float()
        result = fixed @ result
    return result.to(value.dtype).reshape(value.shape)
