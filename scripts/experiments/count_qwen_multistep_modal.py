"""Paired compiled-operator generation on Qwen 7B and 27B.

The default cached mode runs prompt prefill followed by one-token decodes.
Branches stop independently at EOS; subsequent fresh destinations for a halted
branch stay zero while the live branch continues. An explicit uncached mode
recomputes each prefix and counts its fresh arithmetic records again.
"""

import json
from collections import Counter
from pathlib import Path

import modal
if __package__:
    from .generation_protocol import PROMPTS, advance_branches, execution_branches, save_report
else:  # Flat modules mounted in Modal workers.
    from generation_protocol import PROMPTS, advance_branches, execution_branches, save_report

# Only local entrypoints use ROOT. Chained parents also allow Modal to import
# this module from a shallower remote mount such as /root/<module>.py.
ROOT = Path(__file__).resolve().parent.parent.parent
app = modal.App("qwen-compiled-multistep-ancillas")
hf_volume = modal.Volume.from_name("hf-cache", create_if_missing=True)
base = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "g++", "ninja-build")
    .pip_install("torch==2.5.1", "numpy", "ninja", "accelerate")
    .env({"TORCH_CUDA_ARCH_LIST": "9.0", "MAX_JOBS": "4", "CXX": "g++", "CC": "gcc"})
)
image_7b = base.pip_install("transformers==4.56.2")
image_27b = base.pip_install(
    "git+https://github.com/huggingface/transformers.git@98d39824ed30e684e5122d04a2d9564efffc4965"
)
for path in ("count_qwen_bfloat_modal.py", "count_qwen38_compiled_modal.py",
             "count_qwen38_extended_modal.py", "generation_protocol.py"):
    target = str(Path(__file__).with_name(path))
    image_7b = image_7b.add_local_file(target, f"/root/{path}")
    image_27b = image_27b.add_local_file(target, f"/root/{path}")

PROMPT_SETS = {
    "repeat": (
        "Repeat exactly: Spin up was observed.",
        "Repeat exactly: Spin down was observed.",
    ),
    "experimentalist": PROMPTS,
}
MODEL_REVISIONS = {
    "7b": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
    "27b": ("Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"),
}


def count_generation(model_size, max_new_tokens=1024, count_bits=True,
                     prompt_style="experimentalist", compact=True, cache_mode=True):
    import copy
    from collections.abc import Mapping

    import torch
    import transformers
    if __package__:
        from .count_qwen38_compiled_modal import _compile, _summarize_conv, _summarize_linear
        from .count_qwen38_extended_modal import (
            ARITHMETIC,
            CPP_EXTRA,
            CUDA_EXTRA,
            explicit_stable_softmax,
            summarize_bmm,
            unit_lower_forward_substitution,
        )
        from .count_qwen_bfloat_modal import CPP_SOURCE, CUDA_SOURCE
    else:  # Flat modules mounted in Modal workers.
        from count_qwen38_compiled_modal import _compile, _summarize_conv, _summarize_linear
        from count_qwen38_extended_modal import (
            ARITHMETIC,
            CPP_EXTRA,
            CUDA_EXTRA,
            explicit_stable_softmax,
            summarize_bmm,
            unit_lower_forward_substitution,
        )
        from count_qwen_bfloat_modal import CPP_SOURCE, CUDA_SOURCE
    from torch.utils._python_dispatch import TorchDispatchMode
    from transformers import AutoTokenizer

    model_id, revision = MODEL_REVISIONS[model_size]
    prompts = PROMPT_SETS[prompt_style]
    if model_size == "7b":
        from transformers import AutoModelForCausalLM

        model_type = AutoModelForCausalLM
        layer_prefix = "model.layers."
    else:
        import transformers.models.qwen3_5.modeling_qwen3_5 as qwen_impl
        from transformers import Qwen3_5ForConditionalGeneration

        model_type = Qwen3_5ForConditionalGeneration
        layer_prefix = "model.language_model.layers."

    operators = _compile(
        CPP_SOURCE + CPP_EXTRA, CUDA_SOURCE + CUDA_EXTRA,
        name=f"qwen_multistep_{model_size}_ops_v1",
        extra_functions=("eval_dynamic_bmm", "count_dynamic_bmm", "count_tensor_difference"),
    )
    paired_operators = operators
    idle_operators = None
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    ids = []
    for prompt in prompts:
        options = {"tokenize": True, "add_generation_prompt": True}
        if model_size == "27b":
            options["enable_thinking"] = False
        encoded = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], **options)
        if isinstance(encoded, Mapping):
            encoded = encoded["input_ids"]
        if isinstance(encoded, str):
            encoded = tokenizer.encode(encoded, add_special_tokens=False)
        if isinstance(encoded, torch.Tensor):
            encoded = encoded.tolist()
        if encoded and isinstance(encoded[0], list):
            encoded = encoded[0]
        assert all(isinstance(token, int) for token in encoded)
        ids.append(list(encoded))
    assert len(ids[0]) == len(ids[1])
    initial_ids = [list(branch) for branch in ids]
    eos_ids = set()
    if tokenizer.eos_token_id is not None:
        eos_ids.add(tokenizer.eos_token_id)

    model = model_type.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16,
        attn_implementation="eager", low_cpu_mem_usage=True,
    ).eval().cuda()
    if model.generation_config.eos_token_id is not None:
        generated_eos = model.generation_config.eos_token_id
        eos_ids.update({generated_eos} if isinstance(generated_eos, int) else generated_eos)
    linear = [(name, module) for name, module in model.named_modules()
              if (name.startswith(layer_prefix) or name == "lm_head")
              and isinstance(module, torch.nn.Linear)]
    conv = [(name, module) for name, module in model.named_modules()
            if name.startswith(layer_prefix) and isinstance(module, torch.nn.Conv1d)]
    assert len(linear) == (197 if model_size == "7b" else 497)
    assert len(conv) == (0 if model_size == "7b" else 48)
    empty_bias = torch.empty(0, dtype=torch.bfloat16, device="cuda")
    native_softmax = torch.nn.functional.softmax
    native_solve = torch.linalg.solve_triangular
    native_conv = qwen_impl.causal_conv1d_fn if model_size == "27b" else None
    native_conv_update = qwen_impl.causal_conv1d_update if model_size == "27b" else None
    compile_enabled = [False]
    state = {"linear_inputs": {}, "linear_outputs": {}, "conv_inputs": {},
             "conv_position": 0, "conv_update_position": 0,
             "solve_calls": 0, "softmax_calls": 0}

    def compare(left, right):
        with torch._C._DisableTorchDispatch():
            return int(operators.count_tensor_difference(
                left.contiguous(), right.contiguous()).sum().item())

    def flatten_matmul(left, right):
        assert left.ndim >= 2 and right.ndim >= 2 and left.shape[-1] == right.shape[-2]
        batch_shape = torch.broadcast_shapes(left.shape[:-2], right.shape[:-2])
        with torch._C._DisableTorchDispatch():
            lhs = left.expand(*batch_shape, *left.shape[-2:]).reshape(
                -1, left.shape[-2], left.shape[-1]).contiguous()
            rhs = right.expand(*batch_shape, *right.shape[-2:]).reshape(
                -1, right.shape[-2], right.shape[-1]).contiguous()
        return lhs, rhs, (*batch_shape, left.shape[-2], right.shape[-1])

    class PairLedger(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.phase = 0
            self.snapshots = []
            self.records = []
            self.observed = Counter()

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            name = func._schema.name
            if self.phase == 0:
                self.observed[name] += 1
            if func in (torch.ops.aten.bmm.default, torch.ops.aten.matmul.default) and args[0].dtype in (torch.float32, torch.bfloat16):
                with torch._C._DisableTorchDispatch():
                    lhs, rhs, output_shape = flatten_matmul(args[0], args[1])
                    output = operators.eval_dynamic_bmm(lhs, rhs).reshape(output_shape)
                if self.phase == -1:
                    return output
                if self.phase == 0:
                    self.snapshots.append((name, tuple(output.shape), output.dtype,
                                           output.detach().cpu(), lhs.detach().cpu(), rhs.detach().cpu()))
                else:
                    old_name, shape, dtype, old, old_lhs, old_rhs = self.snapshots[len(self.records)]
                    assert (name, tuple(output.shape), output.dtype) == (old_name, shape, dtype)
                    with torch._C._DisableTorchDispatch():
                        counts = operators.count_dynamic_bmm(
                            old_lhs.cuda(), old_rhs.cuda(), lhs, rhs)
                        cast_diff = (compare(old_lhs.cuda(), lhs) + compare(old_rhs.cuda(), rhs)
                                     if dtype == torch.bfloat16 else 0)
                        output_diff = compare(old.cuda(), output)
                    row = summarize_bmm(counts, lhs, rhs, output_diff)
                    row.update({"operator": name, "cast_differing_bits": cast_diff})
                    self.records.append(row)
                return output
            with torch._C._DisableTorchDispatch():
                output = func(*args, **kwargs)
            if self.phase == -1:
                return output
            is_cast = (
                name in ("aten::to", "aten::type_as")
                and isinstance(args[0], torch.Tensor) and isinstance(output, torch.Tensor)
                and args[0].dtype != output.dtype
                and args[0].dtype in (torch.float32, torch.bfloat16)
                and output.dtype in (torch.float32, torch.bfloat16)
            )
            if name not in ARITHMETIC and not is_cast:
                return output
            values = (output,) if isinstance(output, torch.Tensor) else tuple(
                item for item in output if isinstance(item, torch.Tensor))
            values = tuple(value for value in values
                           if value.dtype in (torch.float32, torch.bfloat16) and value.numel())
            for value in values:
                if self.phase == 0:
                    self.snapshots.append((name, tuple(value.shape), value.dtype, value.detach().cpu()))
                else:
                    old_name, shape, dtype, old = self.snapshots[len(self.records)]
                    assert (name, tuple(value.shape), value.dtype) == (old_name, shape, dtype)
                    self.records.append({
                        "operator": name, "shape": list(value.shape),
                        "kind": "cast" if is_cast else "macro",
                        "dtype_bits": value.element_size() * 8,
                        "output_bits": value.numel() * value.element_size() * 8,
                        "output_differing_bits": compare(old.cuda(), value),
                    })
            return output

    def linear_hook(name):
        def hook(module, inputs, native):
            if not compile_enabled[0]:
                return None
            with torch._C._DisableTorchDispatch():
                flat = inputs[0].reshape(-1, module.in_features).contiguous()
                state["linear_inputs"][name].append(flat.detach().cpu())
                bias = module.bias.contiguous() if module.bias is not None else empty_bias
                replacement, _ = operators.eval_linear(flat, module.weight.contiguous(), bias)
                replacement = replacement.reshape(native.shape)
                state["linear_outputs"][name].append(replacement.detach().cpu())
                return replacement
        return hook

    def compiled_conv(values, weight, bias=None, activation=None, **kwargs):
        if not compile_enabled[0]:
            return native_conv(values, weight, bias, activation=activation, **kwargs)
        index = state["conv_position"] % len(conv)
        name, module = conv[index]
        assert weight.data_ptr() == module.weight.squeeze(1).data_ptr()
        state["conv_position"] += 1
        with torch._C._DisableTorchDispatch():
            state["conv_inputs"][name].append(values.detach().cpu())
            preactivation, _ = operators.eval_conv(values.contiguous(), weight.contiguous())
        return torch.nn.functional.silu(preactivation)

    def compiled_conv_update(values, conv_state, weight, bias=None, activation=None):
        if not compile_enabled[0]:
            return native_conv_update(values, conv_state, weight, bias, activation)
        index = state["conv_update_position"] % len(conv)
        name, module = conv[index]
        assert weight.data_ptr() == module.weight.squeeze(1).data_ptr()
        assert bias is None and activation == "silu" and values.shape[-1] == 1
        state["conv_update_position"] += 1
        with torch._C._DisableTorchDispatch():
            combined = torch.cat([conv_state, values], dim=-1).to(weight.dtype).contiguous()
            conv_state.copy_(combined[..., -conv_state.shape[-1]:])
            state["conv_inputs"][name].append(combined.detach().cpu())
            preactivation, _ = operators.eval_conv(combined, weight.contiguous())
        return torch.nn.functional.silu(preactivation[..., -1:]).to(values.dtype)

    def compiled_solve(matrix, rhs, *, upper=False, unitriangular=False, **kwargs):
        if not compile_enabled[0]:
            return native_solve(matrix, rhs, upper=upper, unitriangular=unitriangular, **kwargs)
        assert not upper and unitriangular and not kwargs
        state["solve_calls"] += 1
        return unit_lower_forward_substitution(matrix, rhs)

    def compiled_softmax(values, dim=None, dtype=None, **kwargs):
        if not compile_enabled[0]:
            return native_softmax(values, dim=dim, dtype=dtype, **kwargs)
        assert dim is not None and not kwargs
        state["softmax_calls"] += 1
        return explicit_stable_softmax(values, dim, dtype)

    def run_forward(branch_ids, cache=None, step=0):
        query = branch_ids if not cache_mode or step == 0 else branch_ids[-1:]
        tokens = torch.tensor([query], device="cuda")
        with torch.inference_mode():
            output = model(tokens, past_key_values=cache, use_cache=cache_mode,
                           logits_to_keep=1)
            return output.logits.detach(), output.past_key_values if cache_mode else None

    def merge_prefix(prior, delta, total_tokens):
        if prior is None:
            delta["tokens"] = total_tokens
            return delta
        for field, amount in prior.items():
            if field.endswith("_bits"):
                delta[field] += amount
        delta["tokens"] = total_tokens
        return delta

    previous_linear = {}
    previous_conv = {}

    def fixed_ledger():
        linear_records, conv_records = [], []
        linear_reused = conv_reused = 0
        for name, module in linear:
            pair = state["linear_inputs"][name]
            outputs = state["linear_outputs"][name]
            assert len(pair) == len(outputs) == 2
            left_cpu, right_cpu = pair
            output_left, output_right = outputs
            tokens, columns, rows = left_cpu.size(0), module.in_features, module.out_features
            prior = previous_linear.get(name)
            reused = (not cache_mode and name != "lm_head" and prior is not None and
                      tokens > prior["tokens"] and
                      torch.equal(left_cpu[:prior["tokens"]], prior["left"]) and
                      torch.equal(right_cpu[:prior["tokens"]], prior["right"]) and
                      torch.equal(output_left[:prior["tokens"]], prior["output_left"]) and
                      torch.equal(output_right[:prior["tokens"]], prior["output_right"]))
            start = prior["tokens"] if reused else 0
            with torch._C._DisableTorchDispatch():
                left = left_cpu[start:].cuda().contiguous()
                right = right_cpu[start:].cuda().contiguous()
                weight = module.weight.contiguous()
                bias = module.bias.contiguous() if module.bias is not None else empty_bias
                row = _summarize_linear(operators.count_linear(left, right, weight, bias),
                                        tokens - start, rows, columns, bias.numel() != 0)
                row["module_output_bits"] = 0 if name == "lm_head" else (tokens - start) * rows * 16
                row["module_output_differing_bits"] = (0 if name == "lm_head" else compare(
                    output_left[start:].cuda(), output_right[start:].cuda()))
                row["retained_ancilla_bits"] += row["module_output_bits"]
                row["differing_ancilla_bits"] += row["module_output_differing_bits"]
            row = merge_prefix(prior["record"] if reused else None, row, tokens)
            row["module"] = name
            linear_records.append(row)
            previous_linear[name] = {"tokens": tokens, "left": left_cpu, "right": right_cpu,
                                     "output_left": output_left, "output_right": output_right,
                                     "record": row}
            linear_reused += reused
        for name, module in conv:
            left_cpu, right_cpu = state["conv_inputs"][name]
            tokens, channels = left_cpu.size(2), left_cpu.size(1)
            weight = module.weight.squeeze(1).contiguous()
            width = weight.size(1)
            prior = previous_conv.get(name)
            reused = (not cache_mode and prior is not None and
                      tokens == prior["tokens"] + 1 and
                      torch.equal(left_cpu[:, :, :prior["tokens"]], prior["left"]) and
                      torch.equal(right_cpu[:, :, :prior["tokens"]], prior["right"]))
            with torch._C._DisableTorchDispatch():
                start = max(0, tokens - width) if reused else 0
                left = left_cpu[:, :, start:].cuda().contiguous()
                right = right_cpu[:, :, start:].cuda().contiguous()
                raw = operators.count_conv(left, right, weight)
                if reused or (cache_mode and len(steps) > 0):
                    raw = raw[-1:]
                counted_tokens = 1 if reused or (cache_mode and len(steps) > 0) else tokens
                row = _summarize_conv(raw, counted_tokens, channels, width)
            row = merge_prefix(prior["record"] if reused else None, row, counted_tokens)
            row["module"] = name
            conv_records.append(row)
            previous_conv[name] = {"tokens": tokens, "left": left_cpu, "right": right_cpu,
                                   "record": row}
            conv_reused += reused
        return linear_records, conv_records, {"linear": linear_reused, "conv": conv_reused}

    handles = [module.register_forward_hook(linear_hook(name)) for name, module in linear]
    if model_size == "27b":
        qwen_impl.causal_conv1d_fn = compiled_conv
        if cache_mode:
            qwen_impl.causal_conv1d_update = compiled_conv_update
        torch.linalg.solve_triangular = compiled_solve
    torch.nn.functional.softmax = compiled_softmax
    steps = []
    stop_reason = "safety_limit_incomplete"
    finished = [False, False]
    native_caches = [None, None]
    compiled_caches = [None, None]
    try:
        for step in range(max_new_tokens):
            lanes = execution_branches(finished)
            idle = lanes[0] == lanes[1]
            if idle and idle_operators is None and count_bits:
                idle_operators = _compile(
                    CPP_SOURCE + CPP_EXTRA, CUDA_SOURCE + CUDA_EXTRA,
                    name=f"qwen_multistep_{model_size}_idle_ops_v1",
                    extra_functions=("eval_dynamic_bmm", "count_dynamic_bmm", "count_tensor_difference"),
                    zero_reference=True,
                )
            operators = idle_operators if idle and count_bits else paired_operators
            query_tokens = len(ids[lanes[0]]) if not cache_mode or step == 0 else 1
            # Copy before running either lane: DynamicCache mutates in place.
            native_inputs = [copy.deepcopy(native_caches[branch]) for branch in lanes]
            compiled_inputs = [copy.deepcopy(compiled_caches[branch]) for branch in lanes]
            compile_enabled[0] = False
            native_outputs = [run_forward(ids[branch], native_inputs[lane], step)
                              for lane, branch in enumerate(lanes)]
            native = [result[0] for result in native_outputs]
            for lane, branch in enumerate(lanes):
                native_caches[branch] = native_outputs[lane][1]
            state.update({"linear_inputs": {name: [] for name, _ in linear},
                          "linear_outputs": {name: [] for name, _ in linear},
                          "conv_inputs": {name: [] for name, _ in conv},
                          "conv_position": 0, "conv_update_position": 0,
                          "solve_calls": 0, "softmax_calls": 0})
            if not count_bits:
                compile_enabled[0] = True
                evaluator = PairLedger()
                evaluator.phase = -1
                with torch.inference_mode(), evaluator:
                    compiled_a, compiled_cache_a = run_forward(ids[lanes[0]], compiled_inputs[0], step)
                    compiled_b, compiled_cache_b = run_forward(ids[lanes[1]], compiled_inputs[1], step)
                compile_enabled[0] = False
                for branch, cache in zip(lanes, (compiled_cache_a, compiled_cache_b)):
                    compiled_caches[branch] = cache
                next_ids = [int(logits[0, -1].argmax().item()) for logits in
                            (compiled_a, compiled_b)]
                record = {
                    "step": step, "context_tokens": len(ids[lanes[0]]),
                    "execution_branches": lanes, "idle_reference": idle,
                    "query_tokens": query_tokens,
                    "next_ids": next_ids,
                    "native_next_ids": [int(logits[0, -1].argmax().item()) for logits in native],
                    "native_logit_relative_l2": [float(
                        (compiled.float() - baseline.float()).norm().item() /
                        max(baseline.float().norm().item(), 1e-30))
                        for baseline, compiled in zip(native, (compiled_a, compiled_b))],
                    "eos_emitted": [token in eos_ids for token in next_ids],
                }
                steps.append(record)
                print(model_size, "preview step", step, "next", next_ids, flush=True)
                advance_branches(ids, finished, lanes, next_ids, eos_ids)
                if all(finished):
                    stop_reason = "both_eos"
                    break
                continue
            ledger = PairLedger()
            compile_enabled[0] = True
            with torch.inference_mode(), ledger:
                compiled_a, compiled_cache_a = run_forward(ids[lanes[0]], compiled_inputs[0], step)
                ledger.phase = 1
                compiled_b, compiled_cache_b = run_forward(ids[lanes[1]], compiled_inputs[1], step)
            compile_enabled[0] = False
            for branch, cache in zip(lanes, (compiled_cache_a, compiled_cache_b)):
                compiled_caches[branch] = cache
            assert len(ledger.records) == len(ledger.snapshots)
            assert state["conv_position"] == (2 * len(conv) if not cache_mode or step == 0 else 0)
            assert state["conv_update_position"] == (2 * len(conv) if cache_mode and step > 0 else 0)
            if model_size == "27b":
                assert state["solve_calls"] == (192 if not cache_mode or step == 0 else 0)
            assert state["softmax_calls"] == (32 if model_size == "27b" else 56)
            fixed_linear, fixed_conv, reused = fixed_ledger()
            fixed_retained = sum(row["retained_ancilla_bits"] for row in fixed_linear + fixed_conv)
            fixed_differing = sum(row["differing_ancilla_bits"] for row in fixed_linear + fixed_conv)
            by_operator = {}
            totals = Counter()
            for row in ledger.records:
                target = by_operator.setdefault(row["operator"], Counter())
                target["calls"] += 1
                for field, amount in row.items():
                    if field.endswith("_bits"):
                        target[field] += amount
                        totals[field] += amount
            extra_retained = sum(totals.get(field, 0) for field in
                                 ("cast_bits", "product_bits", "sum_bits", "output_bits"))
            extra_differing = sum(totals.get(field, 0) for field in
                                  ("cast_differing_bits", "product_differing_bits",
                                   "sum_differing_bits", "output_differing_bits"))
            next_ids = [int(logits[0, -1].argmax().item()) for logits in
                        (compiled_a, compiled_b)]
            native_ids = [int(logits[0, -1].argmax().item()) for logits in native]
            errors = [float((compiled.float() - baseline.float()).norm().item() /
                            max(baseline.float().norm().item(), 1e-30))
                      for baseline, compiled in zip(native, (compiled_a, compiled_b))]
            record = {
                "step": step, "context_tokens": len(ids[lanes[0]]), "branch_token_ids": [list(x) for x in ids],
                "execution_branches": lanes, "idle_reference": idle,
                "query_tokens": query_tokens,
                "next_ids": next_ids, "native_next_ids": native_ids,
                "native_logit_relative_l2": errors,
                "next_text": [tokenizer.decode([token]) for token in next_ids],
                "eos_emitted": [token in eos_ids for token in next_ids],
                "fixed_retained_bits": fixed_retained, "fixed_differing_bits": fixed_differing,
                "other_retained_bits": extra_retained, "other_differing_bits": extra_differing,
                "retained_bits": fixed_retained + extra_retained,
                "differing_bits": fixed_differing + extra_differing,
                "prefix_reused_modules": reused, "event_count": len(ledger.records),
                "observed_dispatch": dict(ledger.observed),
                "by_operator": {key: dict(value) for key, value in by_operator.items()},
                "fixed_linear": fixed_linear, "fixed_conv": fixed_conv,
            }
            if not compact or step == 0:
                record["operator_records"] = ledger.records
            steps.append(record)
            print(model_size, "step", step, "T", len(ids[0]), "next", next_ids,
                  "differing", record["differing_bits"], "reused", reused, flush=True)
            advance_branches(ids, finished, lanes, next_ids, eos_ids)
            if all(finished):
                stop_reason = "both_eos"
                break
    finally:
        compile_enabled[0] = False
        for handle in handles:
            handle.remove()
        torch.nn.functional.softmax = native_softmax
        torch.linalg.solve_triangular = native_solve
        if model_size == "27b":
            qwen_impl.causal_conv1d_fn = native_conv
            qwen_impl.causal_conv1d_update = native_conv_update

    return {
        "model": model_id, "model_revision": revision,
        "transformers_version": transformers.__version__,
        "prompt_style": prompt_style, "prompt_pair": list(prompts),
        "initial_ids": initial_ids,
        "initial_tokens": len(initial_ids[0]), "eos_ids": sorted(eos_ids),
        "generation_mode": ("greedy prefill followed by cached single-token decode; use_cache=True"
                            if cache_mode else "greedy full-context recomputation; use_cache=False"),
        "arithmetic": (
            "BF16 inputs, FP32 ordered dot products; explicit stable softmax"
            + ("; DeltaNet prefill forward substitution and cached recurrent decode"
               if model_size == "27b" and cache_mode else
               " and DeltaNet forward substitution" if model_size == "27b" else "")
        ),
        "history_convention": (
            "fresh per-round arithmetic records; cache values are inputs excluded from the ancilla ledger"
            if cache_mode else
            "fresh retained operator records for every recomputation step; clean reusable macro scratch excluded"
        ),
        "counted": bool(count_bits), "compact": bool(compact), "cache_mode": bool(cache_mode),
        "max_new_tokens": max_new_tokens, "stop_reason": stop_reason,
        "branch_finished": finished,
        "branch_generated_lengths": [len(branch) - len(initial_ids[index]) for index, branch in enumerate(ids)],
        "halt_convention": "After its EOS a branch executes identity; fresh named scalar destinations stay zero. The live tail is counted against those zeros, not against arithmetic evaluated on zero inputs.",
        "generated_ids": [branch[len(initial_ids[index]):] for index, branch in enumerate(ids)],
        "generated_text": [tokenizer.decode(branch[len(initial_ids[index]):])
                           for index, branch in enumerate(ids)],
        "cumulative_retained_bits": sum(row.get("retained_bits", 0) for row in steps),
        "cumulative_differing_bits": sum(row.get("differing_bits", 0) for row in steps),
        "steps": steps,
    }


@app.function(image=image_7b, gpu="H100", timeout=7200,
              volumes={"/root/.cache/huggingface": hf_volume})
def run_7b(max_new_tokens=1024, count_bits=True, prompt_style="experimentalist", compact=True,
           cache_mode=True):
    return count_generation("7b", max_new_tokens, count_bits, prompt_style, compact, cache_mode)


@app.function(image=image_27b, gpu="H100", timeout=7200,
              volumes={"/root/.cache/huggingface": hf_volume})
def run_27b(max_new_tokens=1024, count_bits=True, prompt_style="experimentalist", compact=True,
            cache_mode=True):
    return count_generation("27b", max_new_tokens, count_bits, prompt_style, compact, cache_mode)


@app.local_entrypoint()
def main(model_size: str, max_new_tokens: int = 1024,
         prompt_style: str = "experimentalist", compact: bool = True, cache_mode: bool = True,
         run_id: str = ""):
    if model_size not in ("7b", "27b"):
        raise ValueError("model_size must be 7b or 27b")
    if prompt_style not in PROMPT_SETS:
        raise ValueError(f"prompt_style must be one of {tuple(PROMPT_SETS)}")
    function = run_7b if model_size == "7b" else run_27b
    report = function.remote(max_new_tokens, True, prompt_style, compact, cache_mode)
    suffix = "compiled" if prompt_style == "repeat" else prompt_style
    cache_suffix = "_cached" if cache_mode else ""
    output = save_report(ROOT, f"qwen_{model_size}_{suffix}{cache_suffix}_multistep", report, run_id or None)
    print(json.dumps({key: value for key, value in report.items() if key != "steps"}, indent=2))
    print(output)


@app.local_entrypoint()
def preview(model_size: str, max_new_tokens: int = 16, prompt_style: str = "repeat",
            cache_mode: bool = True):
    if model_size not in ("7b", "27b"):
        raise ValueError("model_size must be 7b or 27b")
    if prompt_style not in PROMPT_SETS:
        raise ValueError(f"prompt_style must be one of {tuple(PROMPT_SETS)}")
    function = run_7b if model_size == "7b" else run_27b
    report = function.remote(max_new_tokens, False, prompt_style, False, cache_mode)
    suffix = "compiled" if prompt_style == "repeat" else prompt_style
    cache_suffix = "_cached" if cache_mode else ""
    output = ROOT / f"results/qwen/qwen_{model_size}_{suffix}{cache_suffix}_multistep_preview.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "steps"}, indent=2))
    print(output)


@app.local_entrypoint()
def smoke_cached(model_size: str, max_new_tokens: int = 2):
    if model_size not in ("7b", "27b"):
        raise ValueError("model_size must be 7b or 27b")
    function = run_7b if model_size == "7b" else run_27b
    report = function.remote(max_new_tokens, True, "experimentalist", True, True)
    print(json.dumps({
        "model": report["model"], "stop_reason": report["stop_reason"],
        "steps": [{key: row[key] for key in ("step", "query_tokens", "retained_bits",
                                               "differing_bits", "next_ids")}
                  for row in report["steps"]],
    }, indent=2))


@app.function(image=image_7b.add_local_dir(str(ROOT / "src"), "/root/compiler_src"),
              gpu="H100", timeout=1200)
def validate_idle_kernels():
    import sys
    import torch
    sys.path.insert(0, "/root/compiler_src")
    from qllm_compiler.compiler.mini_float import FloatProgram
    if __package__:
        from .count_qwen38_compiled_modal import _compile, _summarize_linear
        from .count_qwen_bfloat_modal import CPP_SOURCE, CUDA_SOURCE
        from .count_qwen38_extended_modal import CPP_EXTRA, CUDA_EXTRA, summarize_bmm
    else:  # Flat modules mounted in Modal workers.
        from count_qwen38_compiled_modal import _compile, _summarize_linear
        from count_qwen_bfloat_modal import CPP_SOURCE, CUDA_SOURCE
        from count_qwen38_extended_modal import CPP_EXTRA, CUDA_EXTRA, summarize_bmm

    ops = _compile(CPP_SOURCE + CPP_EXTRA, CUDA_SOURCE + CUDA_EXTRA,
                   name="qwen_idle_validation_v1", zero_reference=True,
                   extra_functions=("eval_dynamic_bmm", "count_dynamic_bmm", "count_tensor_difference"))
    x = torch.tensor([[1., -2.]], dtype=torch.bfloat16, device="cuda")
    weights = torch.tensor([[2., 4.]], dtype=torch.bfloat16, device="cuda")
    bias = torch.tensor([1.], dtype=torch.bfloat16, device="cuda")
    program = FloatProgram()
    inputs = [program.input("x0", 16), program.input("x1", 16)]
    output = program.bfloat_linear(inputs, [[0x4000, 0x4080]], bias_bits=[0x3f80])[0]
    program.mark_output(output)
    bits = {"x0": 0x3f80, "x1": 0xc000}
    gates = program.compare_basis_inputs(bits, bits)
    expected = sum(int(row["left_hex"], 16).bit_count() for row in gates["nodes"] if row["kind"] == "ancilla")
    actual = _summarize_linear(ops.count_linear(x, x, weights, bias), 1, 1, 2, True)
    assert actual["differing_ancilla_bits"] == expected, (actual, expected)
    assert actual["retained_ancilla_bits"] == gates["retained_ancilla_qubits"]
    a, b = x.reshape(1, 1, 2), weights.T.reshape(1, 2, 1).contiguous()
    dynamic = FloatProgram()
    xx = [dynamic.input("x0", 16), dynamic.input("x1", 16)]
    ww = [dynamic.input("w0", 16), dynamic.input("w1", 16)]
    terms = [dynamic.multiply(dynamic.bfloat_to_float(u), dynamic.bfloat_to_float(v)) for u, v in zip(xx, ww)]
    dynamic.float_to_bfloat(dynamic.add(*terms))
    supplied = {**bits, "w0": 0x4000, "w1": 0x4080}
    replay = dynamic.compare_basis_inputs(supplied, supplied)
    output = ops.eval_dynamic_bmm(a, b)
    row = summarize_bmm(ops.count_dynamic_bmm(a, b, a, b), a, b,
                        int(ops.count_tensor_difference(output, output).sum().item()))
    row["cast_differing_bits"] = int(ops.count_tensor_difference(a, a).sum().item() + ops.count_tensor_difference(b, b).sum().item())
    counted = sum(row[key] for key in ("cast_differing_bits", "product_differing_bits", "sum_differing_bits", "output_differing_bits"))
    gate_counted = sum(int(item["left_hex"], 16).bit_count() for item in replay["nodes"])
    assert counted == gate_counted, (row, gate_counted)
    # Last causal-convolution token is the same two-term, unbiased dot.
    conv = ops.count_conv(x.reshape(1, 1, 2), x.reshape(1, 1, 2), weights)[-1, 0]
    raw = ops.count_linear(x, x, weights, torch.empty(0, dtype=x.dtype, device="cuda"))[0, 0]
    assert conv[1:3].tolist() == raw[1:3].tolist()
    assert int(conv[3]) == int(ops.count_tensor_difference(output, output).sum())
    return {"passed": True, "linear_gate_ancillas": gates["retained_ancilla_qubits"],
            "linear_idle_differing_bits": expected, "dynamic_idle_differing_bits": counted,
            "conv_products_sums_and_output_match": True}


@app.local_entrypoint()
def validate_idle(run_id: str = ""):
    report = validate_idle_kernels.remote()
    print(report)
    print(save_report(ROOT, "idle_gate_validation", report, run_id or None))
