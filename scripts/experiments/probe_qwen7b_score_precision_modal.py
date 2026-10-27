"""Qwen2.5-7B BF16 attention-score diagnostic for the prefill logit gap.

Prefill only, on the experimentalist prompt pair; no ancilla counting and no
generation. Two Modal entrypoints (H100), each writing raw JSON to
``tmp/qwen7b_debug/<name>_<tag>.json``:

``modal run scripts/experiments/probe_qwen7b_score_precision_modal.py::main``
    Native BF16 (eager, no reduced-precision reduction, SDPA), FP32, and
    compiled-operator variants (all, Linear only, BMM only, softmax only),
    with per-layer residual comparisons and FP64 checks of every fixed Linear,
    dynamic BMM and softmax call on identical inputs
    (``prefill_debug_<tag>.json``).

``modal run scripts/experiments/probe_qwen7b_score_precision_modal.py::scores``
    Follow-up that replaces eager attention by one with FP32 QK^T, scaling
    and mask add, for native and compiled BF16 models, against FP32 eager;
    records per-layer BF16 score rounding error (``score_precision_<tag>.json``).

The retained run is ``results/runs/qwen7b-score-precision-20261026/``. It was
produced under the earlier name ``debug_qwen7b_native_gap_modal.py``; its
``source_sha256.json`` hashes that file before this docstring was added.
"""

import json
from pathlib import Path

import modal

if __package__:
    from .count_qwen_multistep_modal import MODEL_REVISIONS, PROMPT_SETS, image_7b, hf_volume
else:  # Flat modules mounted in Modal workers.
    from count_qwen_multistep_modal import MODEL_REVISIONS, PROMPT_SETS, image_7b, hf_volume

ROOT = Path(__file__).resolve().parent.parent.parent
app = modal.App("qwen7b-native-gap-debug")
image = image_7b.add_local_file(
    str(Path(__file__).with_name("count_qwen_multistep_modal.py")),
    "/root/count_qwen_multistep_modal.py",
)


def run_debug():
    from collections.abc import Mapping

    import torch
    import transformers
    from torch.utils._python_dispatch import TorchDispatchMode
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if __package__:
        from .count_qwen38_compiled_modal import _compile
        from .count_qwen38_extended_modal import CPP_EXTRA, CUDA_EXTRA, explicit_stable_softmax
        from .count_qwen_bfloat_modal import CPP_SOURCE, CUDA_SOURCE
    else:
        from count_qwen38_compiled_modal import _compile
        from count_qwen38_extended_modal import CPP_EXTRA, CUDA_EXTRA, explicit_stable_softmax
        from count_qwen_bfloat_modal import CPP_SOURCE, CUDA_SOURCE

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    default_rr = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    model_id, revision = MODEL_REVISIONS["7b"]
    operators = _compile(
        CPP_SOURCE + CPP_EXTRA, CUDA_SOURCE + CUDA_EXTRA,
        name="qwen_multistep_7b_ops_v1",
        extra_functions=("eval_dynamic_bmm", "count_dynamic_bmm", "count_tensor_difference"),
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    ids = []
    for prompt in PROMPT_SETS["experimentalist"]:
        encoded = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                tokenize=True, add_generation_prompt=True)
        if isinstance(encoded, Mapping):
            encoded = encoded["input_ids"]
        ids.append(list(encoded))
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16,
        attn_implementation="eager", low_cpu_mem_usage=True,
    ).eval().cuda()
    layers = model.model.layers
    linear = [(name, module) for name, module in model.named_modules()
              if (name.startswith("model.layers.") or name == "lm_head")
              and isinstance(module, torch.nn.Linear)]
    assert len(linear) == 197
    empty_bias = torch.empty(0, dtype=torch.bfloat16, device="cuda")
    native_softmax = torch.nn.functional.softmax
    flags = {"linear": False, "bmm": False, "softmax": False}

    # ---- compiled substitutions (same as count_qwen_multistep_modal.py) ----
    def linear_hook(module, inputs, native):
        if not flags["linear"]:
            return None
        with torch._C._DisableTorchDispatch():
            flat = inputs[0].reshape(-1, module.in_features).contiguous()
            bias = module.bias.contiguous() if module.bias is not None else empty_bias
            replacement, _ = operators.eval_linear(flat, module.weight.contiguous(), bias)
            return replacement.reshape(native.shape)

    def flatten_matmul(left, right):
        batch_shape = torch.broadcast_shapes(left.shape[:-2], right.shape[:-2])
        lhs = left.expand(*batch_shape, *left.shape[-2:]).reshape(
            -1, left.shape[-2], left.shape[-1]).contiguous()
        rhs = right.expand(*batch_shape, *right.shape[-2:]).reshape(
            -1, right.shape[-2], right.shape[-1]).contiguous()
        return lhs, rhs, (*batch_shape, left.shape[-2], right.shape[-1])

    class BmmMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            with torch._C._DisableTorchDispatch():
                if (flags["bmm"] and func in (torch.ops.aten.bmm.default, torch.ops.aten.matmul.default)
                        and args[0].dtype in (torch.float32, torch.bfloat16)):
                    lhs, rhs, shape = flatten_matmul(args[0], args[1])
                    return operators.eval_dynamic_bmm(lhs, rhs).reshape(shape)
                return func(*args, **kwargs)

    def compiled_softmax(values, dim=None, dtype=None, **kwargs):
        if not flags["softmax"]:
            return native_softmax(values, dim=dim, dtype=dtype, **kwargs)
        return explicit_stable_softmax(values, dim, dtype)

    handles = [module.register_forward_hook(linear_hook) for _, module in linear]
    torch.nn.functional.softmax = compiled_softmax

    # ---- residual stream capture ----
    captured = []

    def layer_hook(module, inputs, output):
        value = output[0] if isinstance(output, tuple) else output
        captured.append(value.detach()[0].float().cpu())

    def embed_hook(module, inputs, output):
        captured.append(output.detach()[0].float().cpu())

    def norm_hook(module, inputs, output):
        captured.append(output.detach()[0].float().cpu())

    capture_handles = [model.model.embed_tokens.register_forward_hook(embed_hook)]
    capture_handles += [layer.register_forward_hook(layer_hook) for layer in layers]
    capture_handles.append(model.model.norm.register_forward_hook(norm_hook))

    def forward(prompt_ids, use_mode):
        captured.clear()
        tokens = torch.tensor([prompt_ids], device="cuda")
        with torch.inference_mode():
            if use_mode:
                with BmmMode():
                    logits = model(tokens, use_cache=False, logits_to_keep=1).logits
            else:
                logits = model(tokens, use_cache=False, logits_to_keep=1).logits
        states = list(captured)
        assert len(states) == len(layers) + 2, len(states)
        return logits[0, -1].double().cpu(), states

    results = {}

    def run_variant(name, *, linear_=False, bmm=False, softmax=False, rr=default_rr, attn="eager"):
        flags.update({"linear": linear_, "bmm": bmm, "softmax": softmax})
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = rr
        model.config._attn_implementation = attn
        try:
            results[name] = [forward(branch, linear_ or bmm or softmax) for branch in ids]
        finally:
            flags.update({"linear": False, "bmm": False, "softmax": False})
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = default_rr
            model.config._attn_implementation = "eager"
        print("variant", name, [int(r[0].argmax()) for r in results[name]], flush=True)

    run_variant("bf16_eager")
    run_variant("bf16_eager_repeat")
    run_variant("bf16_eager_noRR", rr=False)
    run_variant("bf16_sdpa", attn="sdpa")
    run_variant("compiled_all", linear_=True, bmm=True, softmax=True)
    run_variant("compiled_linear_only", linear_=True)
    run_variant("compiled_bmm_only", bmm=True)
    run_variant("compiled_softmax_only", softmax=True)
    run_variant("compiled_bmm_softmax", bmm=True, softmax=True)

    # ---- per-op checks on identical native BF16 inputs ----
    def bf16_ulp(reference):
        magnitude = reference.abs().clamp_min(2.0 ** -126)
        return torch.exp2(torch.floor(torch.log2(magnitude)) - 7)

    def ulp_stats(out, ref):
        err = (out.double() - ref).abs() / bf16_ulp(ref)
        return {"max_ulp": float(err.max()), "mean_ulp": float(err.mean()),
                "frac_gt_1ulp": float((err > 1.0).double().mean()),
                "rel_l2": float((out.double() - ref).norm() / ref.norm().clamp_min(1e-300))}

    linear_inputs = {}

    def capture_input(name):
        def hook(module, inputs):
            linear_inputs[name] = inputs[0].detach().reshape(-1, module.in_features).clone()
        return hook

    pre = [module.register_forward_pre_hook(capture_input(name)) for name, module in linear]
    op_checks = {"linear": [], "bmm": [], "softmax": []}
    bmm_index = [0]
    softmax_index = [0]

    class CheckMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            with torch._C._DisableTorchDispatch():
                output = func(*args, **kwargs)
                if func in (torch.ops.aten.bmm.default, torch.ops.aten.matmul.default):
                    lhs, rhs, shape = flatten_matmul(args[0], args[1])
                    compiled = operators.eval_dynamic_bmm(lhs, rhs).reshape(shape)
                    ref = torch.matmul(args[0].double(), args[1].double())
                    row = {"call": bmm_index[0], "shape_lhs": list(args[0].shape),
                           "shape_rhs": list(args[1].shape), "dtype": str(output.dtype),
                           "out_shape_match": list(compiled.shape) == list(output.shape),
                           "compiled": ulp_stats(compiled, ref) if output.dtype == torch.bfloat16 else
                           {"max_abs": float((compiled.double() - ref).abs().max()),
                            "rel_l2": float((compiled.double() - ref).norm() / ref.norm())},
                           "native": ulp_stats(output, ref) if output.dtype == torch.bfloat16 else
                           {"max_abs": float((output.double() - ref).abs().max()),
                            "rel_l2": float((output.double() - ref).norm() / ref.norm())}}
                    op_checks["bmm"].append(row)
                    bmm_index[0] += 1
                return output

    def checking_softmax(values, dim=None, dtype=None, **kwargs):
        native = native_softmax(values, dim=dim, dtype=dtype, **kwargs)
        with torch._C._DisableTorchDispatch():
            compiled = explicit_stable_softmax(values, dim, dtype)
            ref = native_softmax(values.double(), dim=dim)
            rows_sum_masked = None
            # causality: entries above diagonal must be exactly zero
            if values.dim() == 4 and values.shape[-1] == values.shape[-2]:
                upper = torch.triu(torch.ones_like(compiled, dtype=torch.bool), diagonal=1)
                rows_sum_masked = float(compiled.masked_select(upper).abs().max())
            op_checks["softmax"].append({
                "call": softmax_index[0], "shape": list(values.shape),
                "input_dtype": str(values.dtype), "native_dtype": str(native.dtype),
                "compiled_dtype": str(compiled.dtype),
                "input_min": float(values.float().min()),
                "compiled_max_abs": float((compiled.double() - ref).abs().max()),
                "native_max_abs": float((native.double() - ref).abs().max()),
                "compiled_max_upper_triangle": rows_sum_masked,
            })
            softmax_index[0] += 1
        return native

    torch.nn.functional.softmax = checking_softmax
    try:
        with torch.inference_mode(), CheckMode():
            model(torch.tensor([ids[0]], device="cuda"), use_cache=False, logits_to_keep=1)
    finally:
        torch.nn.functional.softmax = compiled_softmax
    for handle in pre:
        handle.remove()

    with torch.inference_mode():
        for name, module in linear:
            x = linear_inputs[name].contiguous()
            weight = module.weight.contiguous()
            bias = module.bias.contiguous() if module.bias is not None else empty_bias
            ref = x.double() @ weight.double().T
            if module.bias is not None:
                ref = ref + module.bias.double()
            compiled, accumulator = operators.eval_linear(x, weight, bias)
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
            native_rr = torch.nn.functional.linear(x, module.weight, module.bias)
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            native_norr = torch.nn.functional.linear(x, module.weight, module.bias)
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = default_rr
            row = {"module": name, "tokens": x.shape[0], "has_bias": module.bias is not None,
                   "shape_match": list(compiled.shape) == list(native_rr.shape),
                   "compiled_strides": list(compiled.stride()),
                   "compiled": ulp_stats(compiled, ref),
                   "native_rr": ulp_stats(native_rr, ref),
                   "native_noRR": ulp_stats(native_norr, ref),
                   "fp32_accumulator_rel_l2": float((accumulator.double() - ref).norm() / ref.norm()),
                   "ref_absmax": float(ref.abs().max()), "input_absmax": float(x.float().abs().max())}
            if module.bias is not None:
                nobias, _ = operators.eval_linear(x, weight, empty_bias)
                implied = (compiled.double() - nobias.double())
                row["bias_absmax"] = float(module.bias.float().abs().max())
                row["bias_implied_vs_true_rel_l2"] = float(
                    (implied - module.bias.double()).norm() / module.bias.double().norm())
            op_checks["linear"].append(row)
            del ref

    for handle in handles:
        handle.remove()
    torch.nn.functional.softmax = native_softmax

    # ---- FP32 reference model ----
    model.float()
    for name, attn in (("fp32_eager", "eager"), ("fp32_sdpa", "sdpa")):
        model.config._attn_implementation = attn
        results[name] = [forward(branch, False) for branch in ids]
        print("variant", name, [int(r[0].argmax()) for r in results[name]], flush=True)
    model.config._attn_implementation = "eager"
    for handle in capture_handles:
        handle.remove()

    # ---- summaries ----
    names = list(results)

    def rel(a, b):
        return float((a - b).norm() / b.norm().clamp_min(1e-300))

    pairwise = {}
    for left in names:
        for right in names:
            if left >= right:
                continue
            pairwise[f"{left}|{right}"] = [{
                "logit_rel_l2_vs_right": rel(results[left][p][0], results[right][p][0]),
                "argmax": [int(results[left][p][0].argmax()), int(results[right][p][0].argmax())],
                "argmax_agree": int(results[left][p][0].argmax()) == int(results[right][p][0].argmax()),
            } for p in range(2)]

    def layerwise(left, right):
        out = []
        for p in range(2):
            rows = []
            for index, (a, b) in enumerate(zip(results[left][p][1], results[right][p][1])):
                a, b = a.double(), b.double()
                rows.append({
                    "index": index,  # 0 = embeddings, 1..28 = after layer i-1, 29 = final norm
                    "all": rel(a, b), "pos0": rel(a[0], b[0]),
                    "rest": rel(a[1:], b[1:]), "last": rel(a[-1], b[-1]),
                    "per_position_max": float(((a - b).norm(dim=-1) / b.norm(dim=-1)).max()),
                    "argmax_position": int(((a - b).norm(dim=-1) / b.norm(dim=-1)).argmax()),
                })
            out.append(rows)
        return out

    key_pairs = [(v, "fp32_eager") for v in names if v != "fp32_eager"] + [
        ("compiled_all", "bf16_eager"), ("bf16_eager_noRR", "bf16_eager"),
        ("bf16_sdpa", "bf16_eager"), ("compiled_linear_only", "bf16_eager"),
    ]
    layer_table = {f"{a}|{b}": layerwise(a, b) for a, b in key_pairs}
    massive = []
    for p in range(2):
        rows = []
        for index, state in enumerate(results["fp32_eager"][p][1]):
            norms = state.norm(dim=-1)
            rows.append({"index": index, "absmax": float(state.abs().max()),
                         "absmax_position": int(state.abs().max(dim=-1).values.argmax()),
                         "pos0_norm": float(norms[0]), "median_norm": float(norms.median()),
                         "last_norm": float(norms[-1])})
        massive.append(rows)
    top = {name: [[int(i) for i in results[name][p][0].topk(5).indices] for p in range(2)]
           for name in names}
    top_values = {name: [[float(v) for v in results[name][p][0].topk(5).values] for p in range(2)]
                  for name in names}
    return {
        "model": model_id, "revision": revision, "transformers": transformers.__version__,
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "default_bf16_reduced_precision_reduction": bool(default_rr),
        "prompt_tokens": [len(x) for x in ids], "prompt_ids": ids,
        "variants": names, "pairwise": pairwise, "layerwise": layer_table,
        "fp32_activation_profile": massive, "top5": top, "top5_values": top_values,
        "op_checks": op_checks,
    }


@app.function(image=image, gpu="H100", timeout=2400,
              volumes={"/root/.cache/huggingface": hf_volume})
def debug_7b():
    return run_debug()


@app.local_entrypoint()
def main(tag: str = "run1"):
    import time

    start = time.time()
    report = debug_7b.remote()
    report["wall_seconds_including_startup"] = time.time() - start
    output = ROOT / "tmp" / "qwen7b_debug" / f"prefill_debug_{tag}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1) + "\n")
    print(output, "wall", report["wall_seconds_including_startup"])


def run_score_precision():
    """Follow-up: does BF16 rounding of eager attention scores explain the gap?"""
    import inspect
    from collections.abc import Mapping

    import torch
    import transformers.models.qwen2.modeling_qwen2 as qwen2
    from torch.utils._python_dispatch import TorchDispatchMode
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if __package__:
        from .count_qwen38_compiled_modal import _compile
        from .count_qwen38_extended_modal import CPP_EXTRA, CUDA_EXTRA, explicit_stable_softmax
        from .count_qwen_bfloat_modal import CPP_SOURCE, CUDA_SOURCE
    else:
        from count_qwen38_compiled_modal import _compile
        from count_qwen38_extended_modal import CPP_EXTRA, CUDA_EXTRA, explicit_stable_softmax
        from count_qwen_bfloat_modal import CPP_SOURCE, CUDA_SOURCE

    torch.backends.cuda.matmul.allow_tf32 = False
    model_id, revision = MODEL_REVISIONS["7b"]
    operators = _compile(
        CPP_SOURCE + CPP_EXTRA, CUDA_SOURCE + CUDA_EXTRA, name="qwen_multistep_7b_ops_v1",
        extra_functions=("eval_dynamic_bmm", "count_dynamic_bmm", "count_tensor_difference"),
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    ids = []
    for prompt in PROMPT_SETS["experimentalist"]:
        encoded = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                tokenize=True, add_generation_prompt=True)
        if isinstance(encoded, Mapping):
            encoded = encoded["input_ids"]
        ids.append(list(encoded))
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16,
        attn_implementation="eager", low_cpu_mem_usage=True,
    ).eval().cuda()
    eager_source = inspect.getsource(qwen2.eager_attention_forward)
    native_eager = qwen2.eager_attention_forward
    linear = [(name, module) for name, module in model.named_modules()
              if (name.startswith("model.layers.") or name == "lm_head")
              and isinstance(module, torch.nn.Linear)]
    empty_bias = torch.empty(0, dtype=torch.bfloat16, device="cuda")
    native_softmax = torch.nn.functional.softmax
    flags = {"compiled": False}
    score_stats = []

    def linear_hook(module, inputs, native):
        if not flags["compiled"]:
            return None
        with torch._C._DisableTorchDispatch():
            flat = inputs[0].reshape(-1, module.in_features).contiguous()
            bias = module.bias.contiguous() if module.bias is not None else empty_bias
            return operators.eval_linear(flat, module.weight.contiguous(), bias)[0].reshape(native.shape)

    class BmmMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            with torch._C._DisableTorchDispatch():
                if (func in (torch.ops.aten.bmm.default, torch.ops.aten.matmul.default)
                        and args[0].dtype in (torch.float32, torch.bfloat16)):
                    left, right = args[0], args[1]
                    batch = torch.broadcast_shapes(left.shape[:-2], right.shape[:-2])
                    lhs = left.expand(*batch, *left.shape[-2:]).reshape(-1, *left.shape[-2:]).contiguous()
                    rhs = right.expand(*batch, *right.shape[-2:]).reshape(-1, *right.shape[-2:]).contiguous()
                    return operators.eval_dynamic_bmm(lhs, rhs).reshape(*batch, left.shape[-2], right.shape[-1])
                return func(*args, **kwargs)

    def compiled_softmax(values, dim=None, dtype=None, **kwargs):
        if not flags["compiled"]:
            return native_softmax(values, dim=dim, dtype=dtype, **kwargs)
        return explicit_stable_softmax(values, dim, dtype)

    def fp32_score_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        # Identical to eager except QK^T, scaling and mask add are FP32.
        key_states = qwen2.repeat_kv(key, module.num_key_value_groups)
        value_states = qwen2.repeat_kv(value, module.num_key_value_groups)
        scores = torch.matmul(query.float(), key_states.float().transpose(2, 3)) * scaling
        if attention_mask is not None:
            scores = scores + attention_mask[:, :, :, : key_states.shape[-2]].float()
        weights = torch.nn.functional.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        output = torch.matmul(weights, value_states).transpose(1, 2).contiguous()
        return output, weights

    def stats_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        with torch._C._DisableTorchDispatch():
            key_states = qwen2.repeat_kv(key, module.num_key_value_groups)
            exact = torch.matmul(query.double(), key_states.double().transpose(2, 3)) * scaling
            bf16 = (torch.matmul(query, key_states.transpose(2, 3)) * scaling).double()
            causal = torch.tril(torch.ones(exact.shape[-2:], dtype=torch.bool, device=exact.device))
            err = (bf16 - exact).abs()[..., causal]
            score_stats.append({"layer": len(score_stats), "max_abs_scaled_score": float(exact[..., causal].abs().max()),
                                "max_score_range_per_row": float((exact.masked_fill(~causal, -1e300).amax(-1) -
                                                                   exact.masked_fill(~causal, 1e300).amin(-1)).max()),
                                "bf16_score_max_abs_err": float(err.max()),
                                "bf16_score_mean_abs_err": float(err.mean()),
                                "q_absmax": float(query.float().abs().max()),
                                "k_absmax": float(key.float().abs().max())})
        return native_eager(module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs)

    handles = [module.register_forward_hook(linear_hook) for _, module in linear]
    torch.nn.functional.softmax = compiled_softmax
    states = []
    layer_handles = [layer.register_forward_hook(
        lambda m, i, o: states.append((o[0] if isinstance(o, tuple) else o).detach()[0].float().cpu()))
        for layer in model.model.layers]
    results = {}

    def run(name, compiled, attention):
        flags["compiled"] = compiled
        qwen2.eager_attention_forward = attention
        out = []
        try:
            for branch in ids:
                states.clear()
                with torch.inference_mode():
                    tokens = torch.tensor([branch], device="cuda")
                    if compiled:
                        with BmmMode():
                            logits = model(tokens, use_cache=False, logits_to_keep=1).logits
                    else:
                        logits = model(tokens, use_cache=False, logits_to_keep=1).logits
                out.append((logits[0, -1].double().cpu(), list(states)))
        finally:
            flags["compiled"] = False
            qwen2.eager_attention_forward = native_eager
        results[name] = out
        print(name, [int(o[0].argmax()) for o in out], flush=True)

    run("bf16_eager", False, native_eager)
    run("bf16_eager_fp32scores", False, fp32_score_attention)
    run("compiled_all", True, native_eager)
    run("compiled_all_fp32scores", True, fp32_score_attention)
    states_backup = None
    with torch.inference_mode():
        qwen2.eager_attention_forward = stats_attention
        model(torch.tensor([ids[0]], device="cuda"), use_cache=False, logits_to_keep=1)
        qwen2.eager_attention_forward = native_eager
    for handle in handles:
        handle.remove()
    torch.nn.functional.softmax = native_softmax
    model.float()
    run("fp32_eager", False, native_eager)

    def rel(a, b):
        return float((a - b).norm() / b.norm())

    names = list(results)
    pairwise = {f"{a}|{b}": [{"rel_l2": rel(results[a][p][0], results[b][p][0]),
                              "argmax": [int(results[a][p][0].argmax()), int(results[b][p][0].argmax())]}
                             for p in range(2)]
                for i, a in enumerate(names) for b in names[i + 1:]}
    layerwise = {f"{a}|fp32_eager": [[rel(x.double(), y.double()) for x, y in
                                      zip(results[a][p][1], results["fp32_eager"][p][1])] for p in range(2)]
                 for a in names if a != "fp32_eager"}
    layerwise["compiled_all|bf16_eager"] = [[rel(x.double(), y.double()) for x, y in
                                             zip(results["compiled_all"][p][1], results["bf16_eager"][p][1])]
                                            for p in range(2)]
    layerwise["compiled_all_fp32scores|bf16_eager_fp32scores"] = [
        [rel(x.double(), y.double()) for x, y in zip(results["compiled_all_fp32scores"][p][1],
                                                    results["bf16_eager_fp32scores"][p][1])] for p in range(2)]
    return {"eager_attention_source": eager_source, "pairwise": pairwise,
            "layerwise_after_layer": layerwise, "score_stats_prompt0": score_stats,
            "top5": {n: [[int(i) for i in results[n][p][0].topk(5).indices] for p in range(2)] for n in names}}


@app.function(image=image, gpu="H100", timeout=1800,
              volumes={"/root/.cache/huggingface": hf_volume})
def score_precision_7b():
    return run_score_precision()


@app.local_entrypoint()
def scores(tag: str = "run1"):
    import time

    start = time.time()
    report = score_precision_7b.remote()
    report["wall_seconds_including_startup"] = time.time() - start
    output = ROOT / "tmp" / "qwen7b_debug" / f"score_precision_{tag}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1) + "\n")
    print(output, "wall", report["wall_seconds_including_startup"])
