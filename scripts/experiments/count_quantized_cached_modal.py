"""Cached iFairy/QuIP# runs with expanded scalar-dot ancilla counting."""

import json
from pathlib import Path

import modal

if __package__:
    from .generation_protocol import PROMPTS, save_report
    from .count_quip_e8p_all_modal import image as quip_image, SOURCE_REV
else:  # Flat modules mounted in Modal workers.
    from generation_protocol import PROMPTS, save_report
    from count_quip_e8p_all_modal import image as quip_image, SOURCE_REV

ROOT = Path(__file__).resolve().parent.parent.parent
app = modal.App("quantized-cached-scalar-ancillas")
hf_volume = modal.Volume.from_name("hf-cache", create_if_missing=True)
run_volume = modal.Volume.from_name("coherent-scalar-runs", create_if_missing=True)
ifairy_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "g++", "ninja-build")
    .pip_install("torch==2.5.1", "numpy", "ninja", "accelerate", "transformers==4.52.4", "sentencepiece", "protobuf")
    .env({"TORCH_CUDA_ARCH_LIST": "9.0", "MAX_JOBS": "4"})
)
for filename in ("quantized_scalar_runtime.py", "ifairy_phase_runtime.py", "ifairy_int8_runtime.py", "quip_fixed_runtime.py", "generation_protocol.py",
                 "count_quip_e8p_all_modal.py",
                 "count_qwen_bfloat_modal.py", "count_qwen38_extended_modal.py",
                 "count_qwen38_compiled_modal.py"):
    path = str(Path(__file__).with_name(filename))
    ifairy_image = ifairy_image.add_local_file(path, f"/root/{filename}")
    quip_image = quip_image.add_local_file(path, f"/root/{filename}")
ifairy_image = ifairy_image.add_local_dir(str(ROOT / "src"), "/root/compiler_src")
quip_image = quip_image.add_local_dir(str(ROOT / "src"), "/root/compiler_src")

IF_MODELS = {
    "700m": ("PKU-DS-LAB/Fairy-plus-minus-i-700M", "c274e9bb0b9a82fbe0bc20eeedbf4b8a3fcd358b"),
    "1p3b": ("PKU-DS-LAB/Fairy-plus-minus-i-1.3B", "bba174a35830f6a55d32819ba8bfa0a88e039382"),
}


def freeze_ifairy_weights(model):
    """Compile fixed phase-quantized checkpoint weights once, outside inference."""
    import types
    import torch

    for module in model.modules():
        if not hasattr(module, "weight_quantizer") or not hasattr(module, "weight_real"):
            continue
        real, imag = module.weight_real, module.weight_imag
        phase = torch.atan2(imag.float(), real.float())
        rp = (phase >= -torch.pi / 4) & (phase < torch.pi / 4)
        rn = (phase >= 3 * torch.pi / 4) | (phase < -3 * torch.pi / 4)
        ip = (phase >= torch.pi / 4) & (phase < 3 * torch.pi / 4)
        inn = (phase >= -3 * torch.pi / 4) & (phase < -torch.pi / 4)
        scale_r = 1.0 / real[rp | rn].abs().mean().clamp(min=1e-5)
        scale_i = 1.0 / imag[ip | inn].abs().mean().clamp(min=1e-5)
        qr, qi = torch.zeros_like(real), torch.zeros_like(imag)
        qr[rp], qr[rn], qi[ip], qi[inn] = 1., -1., 1., -1.
        pair = (qr / scale_r, qi / scale_i)
        def fixed(self, a, b, pair=pair):
            return pair
        module.weight_quantizer.forward = types.MethodType(fixed, module.weight_quantizer)


def run_count(model_key, tokens=50, run_id="cached-scalar-20260925", phase_shared=False, int8_inplace=False, fixed_inplace=False):
    import copy
    import hashlib
    import sys
    import time
    import types

    import torch
    import transformers
    import torch.nn.functional as functional
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if __package__:
        from .quantized_scalar_runtime import ScalarLedger, compile_operators, hadamard_expanded
        from .ifairy_phase_runtime import compile_phase_plan
        from .ifairy_int8_runtime import compile_int8_plan, complex_int8_forward
        from .quip_fixed_runtime import compile_fixed_plan, fixed_linear
        from .count_qwen38_extended_modal import explicit_stable_softmax
    else:  # Flat modules mounted in Modal workers.
        from quantized_scalar_runtime import ScalarLedger, compile_operators, hadamard_expanded
        from ifairy_phase_runtime import compile_phase_plan
        from ifairy_int8_runtime import compile_int8_plan, complex_int8_forward
        from quip_fixed_runtime import compile_fixed_plan, fixed_linear
        from count_qwen38_extended_modal import explicit_stable_softmax

    started = time.monotonic()
    is_quip = model_key == "quip"
    if (is_quip and (phase_shared or int8_inplace)) or (phase_shared and int8_inplace):
        raise ValueError("choose one iFairy-specific lowering")
    if fixed_inplace and not is_quip:
        raise ValueError("fixed-point E8P lowering requires QuIP#")
    if int8_inplace:
        sys.path.insert(0, "/root/compiler_src")
    ops = compile_operators(half=is_quip)
    if is_quip:
        sys.path.insert(0, "/opt/quip-sharp")
        from model.llama import LlamaForCausalLM
        from lib.linear.quantized_linear import QuantizedLinear
        import quiptools_cuda
        model_id, revision = "relaxml/Llama-2-7b-E8P-2Bit", "22c75336223c885adf2cc95db52958cd6266c5bf"
        model = LlamaForCausalLM.from_pretrained(model_id, revision=revision, torch_dtype="auto", low_cpu_mem_usage=True,
                                               attn_implementation="eager", device_map="cuda:0").eval()
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    else:
        model_id, revision = IF_MODELS[model_key]
        model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, trust_remote_code=True,
                                                    torch_dtype=torch.bfloat16, attn_implementation="eager",
                                                    low_cpu_mem_usage=True).eval().cuda()
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=True)
        with torch.inference_mode():
            freeze_ifairy_weights(model)
    ids = [tokenizer.encode(prompt, add_special_tokens=False) for prompt in PROMPTS]
    assert len(ids[0]) == len(ids[1])
    initial_ids = copy.deepcopy(ids)
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos]) - {None}
    if tokenizer.eos_token_id is not None:
        eos_ids.add(tokenizer.eos_token_id)
    state = {"ledger": None}
    original_linear = functional.linear
    original_softmax = functional.softmax
    originals = []
    phase_plans = {}
    names = {module.weight.data_ptr(): name for name, module in model.named_modules()
             if isinstance(module, torch.nn.Linear)}

    if is_quip:
        # Initialize the fixed E8P codebooks before installing instrumentation.
        with torch.inference_mode():
            model(torch.tensor([ids[0]], device="cuda"), use_cache=True)
        for name, module in model.named_modules():
            if not isinstance(module, QuantizedLinear):
                continue
            with torch.inference_mode():
                fixed = quiptools_cuda.decompress_packed_e8p(
                    module.Qidxs_list[0].view(len(module.SV) // 16, len(module.SU) // 64, 8, 4),
                    module.codebook_class.codebook.grid_packed_abs).contiguous()
            fixed_plan = compile_fixed_plan(fixed) if fixed_inplace else None
            original = module.forward
            originals.append((module, original))
            def forward(self, values, fixed=fixed, name=name, original=original, fixed_plan=fixed_plan):
                if state["ledger"] is None:
                    return original(values)
                x = values.reshape(-1, len(self.SU)).float()
                if self.rescale_WH:
                    x = x / self.scaleWH
                x = x * self.SU
                x = hadamard_expanded(x, self.had_left_T, self.K_left) / self.codebook_class.scale
                # Packed E8P decoding is constant folding, not runtime ancillas.
                if fixed_plan is not None:
                    x = fixed_linear(state["ledger"], x.half(), fixed_plan, name + "/E8P").float()
                else:
                    x = state["ledger"].linear(x.half(), fixed, name=name + "/E8P").float()
                x = hadamard_expanded(x, self.had_right, self.K_right)
                x = x * self.SV * self.codebook_class.scale
                x = x.reshape(*values.shape[:-1], len(self.SV)).to(values.dtype)
                x = x + self.bias if self.has_bias else x
                if hasattr(self, "fuse_sizes"):
                    pieces = torch.split(x, self.fuse_sizes, self.fuse_dim)
                    return tuple(piece * self.fuse_scales[index] for index, piece in enumerate(pieces))
                return x
            module.forward = types.MethodType(forward, module)
    else:
        for name, module in model.named_modules():
            if hasattr(module, "weight_quantizer") and hasattr(module, "weight_real"):
                qr, qi = module.weight_quantizer(module.weight_real, module.weight_imag)
                names[qr.data_ptr()] = name + "/real_weight"
                names[qi.data_ptr()] = name + "/imag_weight"
                if phase_shared:
                    for weights in (qr, qi):
                        phase_plans[weights.data_ptr()] = compile_phase_plan(weights)
                if int8_inplace:
                    if not bool(((qr != 0) ^ (qi != 0)).all()):
                        raise AssertionError("phase weight components must have complementary support")
                    real_plan, imag_plan = compile_int8_plan(qr), compile_int8_plan(qi)
                    original = module.forward
                    originals.append((module, original))
                    def integer_forward(self, real, imag, original=original, name=name,
                                        real_plan=real_plan, imag_plan=imag_plan):
                        if state["ledger"] is None:
                            return original(real, imag)
                        return complex_int8_forward(state["ledger"], real, imag, real_plan, imag_plan, name)
                    module.forward = types.MethodType(integer_forward, module)

    def linear(values, weights, bias=None):
        if state["ledger"] is None:
            return original_linear(values, weights, bias)
        return state["ledger"].linear(values, weights, bias, names.get(weights.data_ptr(), "fixed_linear"))

    def softmax(values, dim=None, dtype=None, **kwargs):
        if state["ledger"] is None:
            return original_softmax(values, dim=dim, dtype=dtype, **kwargs)
        return explicit_stable_softmax(values, dim, dtype)

    functional.linear, functional.softmax = linear, softmax
    compiled_caches, native_caches = [None, None], [None, None]
    steps = []
    def forward(branch, cache, step):
        query = ids[branch] if step == 0 else ids[branch][-1:]
        return model(torch.tensor([query], device="cuda"), past_key_values=cache, use_cache=True)

    directory = Path("/runs") / run_id
    directory.mkdir(parents=True, exist_ok=True)
    try:
        for step in range(tokens):
            with torch.inference_mode():
                baseline = [forward(branch, native_caches[branch], step) for branch in range(2)]
                native_caches = [value.past_key_values for value in baseline]
                ledger = ScalarLedger(ops, model.lm_head.weight, phase_plans)
                state["ledger"] = ledger
                with ledger:
                    a = forward(0, compiled_caches[0], step)
                    ledger.second_branch()
                    b = forward(1, compiled_caches[1], step)
                state["ledger"] = None
                compiled_caches = [a.past_key_values, b.past_key_values]
                outputs = [a.logits[:, -1].float(), b.logits[:, -1].float()]
                refs = [item.logits[:, -1].float() for item in baseline]
                next_ids = [int(output.argmax()) for output in outputs]
                row = ledger.summary()
                row.update(step=step, query_tokens=len(initial_ids[0]) if step == 0 else 1,
                           next_ids=next_ids, native_next_ids=[int(ref.argmax()) for ref in refs],
                           native_logit_relative_l2=[float((output - ref).norm() / ref.norm().clamp_min(1e-30))
                                                     for output, ref in zip(outputs, refs)],
                           eos_emitted=[token in eos_ids for token in next_ids])
                steps.append(row)
                for branch, token in zip(ids, next_ids):
                    branch.append(token)
                print(model_key, "step", step + 1, "differing", row["differing_bits"],
                      "next", next_ids, "seconds", round(time.monotonic() - started, 1), flush=True)
                # Durable per-step evidence survives a disconnected client.
                path = directory / f"{model_key}_step_{step:03d}.json"
                with path.open("x") as stream:
                    json.dump(row, stream)
                run_volume.commit()
    finally:
        state["ledger"] = None
        functional.linear, functional.softmax = original_linear, original_softmax
        for module, original in originals:
            module.forward = original
    report = {
        "model": model_id, "model_revision": revision or getattr(model.config, "_commit_hash", None),
        "quip_source_revision": SOURCE_REV if is_quip else None,
        "torch_version": str(torch.__version__), "transformers_version": str(transformers.__version__),
        "prompt_pair": list(PROMPTS), "prompt_sha256": hashlib.sha256(json.dumps(PROMPTS).encode()).hexdigest(),
        "initial_ids": initial_ids, "cache_mode": True, "steps": steps,
        "max_new_tokens": tokens, "stop_reason": "fixed_length",
        "generated_ids": [branch[len(initial_ids[i]):] for i, branch in enumerate(ids)],
        "generated_text": [tokenizer.decode(branch[len(initial_ids[i]):]) for i, branch in enumerate(ids)],
        "cumulative_retained_bits": sum(row["retained_bits"] for row in steps),
        "cumulative_differing_bits": sum(row["differing_bits"] for row in steps),
        "fixed_inplace": fixed_inplace,
        "fixed_contract": ("Finite FP16 activations encoded exactly into signed 41-bit integers in units 2^-24; E8P coefficients are fixed m/4 with odd |m|<=11; one in-place INT64 accumulator per output, rounded once from units 2^-26 to FP16. Every accumulator is checked by exact radix-split FP64 dots; remaining operations preserve the previous floating implementation." if fixed_inplace else None),
        "phase_shared": phase_shared,
        "int8_inplace": int8_inplace,
        "int8_contract": ("BF16 scale/round/clamp activation quantization followed by signed INT8 encoding; four exact in-place INT32 phase projections; each accumulator is cast exactly to FP32, multiplied by FP32(weight_scale / activation_scale), and rounded to BF16; component combinations remain BF16. All integer outputs checked against exact FP64 dots. This changes rounding relative to the dense dequantized trajectory." if int8_inplace else None),
        "phase_contract": ("Shared x*s, sign-flipped x*s, and signed-zero words per input per real projection; fixed-weight selection is wiring; all ordered sums and BF16 casts preserved; every projection output and FP32 accumulator checked bitwise against dense arithmetic in both branches" if phase_shared else None),
        "arithmetic_contract": ("E8P dots use exact fixed-point sums and one FP16 rounding; remaining static/dynamic dots and Hadamard transforms use the previous floating contract; same nonlinear/reduction result-macro boundary" if fixed_inplace else "iFairy body uses the stated INT8/INT32 contract; remaining static and dynamic dots use FP32 products and ordered sums followed by the original destination cast; same nonlinear/reduction result-macro boundary" if int8_inplace else "FP16/BF16 static and dynamic dots use roundTiesToEven FP32 products and left-associated sums followed by a 16-bit output cast; explicit Hadamard butterflies; same nonlinear/reduction result-macro boundary as Qwen"),
        "scope": "Named scalar dot histories and explicitly listed result macros; fixed weights, prompt, cache inputs, final logits, tokens, and clean operator scratch excluded. No module-output interpolation.",
        "precision_contract": ("Every fixed-point accumulator checked against exact radix-split FP64; every FP16 output checked against the final-rounding bound; every E8P projection compared with legacy ordered FP32 on the same incoming activations. Remaining floating dots retain their sampled bound checks, and native logits are measured on the same generated history." if fixed_inplace else "Every integer accumulator is compared with exact FP64; every scaled integer projection is checked against an FP64 scaling reference and its FP32/BF16 rounding bound. Remaining static dots check four deterministic rows against the ordered-dot bound. Native logits use the same generated token history; legacy projection comparisons use the same incoming quantized activation." if int8_inplace else "Every static dot checks finite output; four deterministic output rows per call must satisfy gamma_K*sum(abs(x*w)) + output-rounding bound against FP64. Logit deviations from native execution on the same compiled token history are measured separately."),
        "seconds": time.monotonic() - started,
    }
    with (directory / f"{model_key}_complete.json").open("x") as stream:
        json.dump(report, stream)
    run_volume.commit()
    return report


@app.function(image=ifairy_image, gpu="H100", timeout=14400,
              volumes={"/root/.cache/huggingface": hf_volume, "/runs": run_volume})
def ifairy(model_key, tokens=50, run_id="cached-scalar-20260925", phase_shared=False, int8_inplace=False):
    return run_count(model_key, tokens, run_id, phase_shared, int8_inplace)


@app.function(image=quip_image, gpu="A100-40GB", timeout=14400,
              volumes={"/root/.cache/huggingface": hf_volume, "/runs": run_volume})
def quip(tokens=50, run_id="cached-scalar-20260925", fixed_inplace=False):
    return run_count("quip", tokens, run_id, fixed_inplace=fixed_inplace)


@app.local_entrypoint()
def main(model_key: str, tokens: int = 50, run_id: str = "cached-scalar-20260925", phase_shared: bool = False, int8_inplace: bool = False, fixed_inplace: bool = False):
    if model_key not in (*IF_MODELS, "quip"):
        raise ValueError("model_key must be 700m, 1p3b, or quip")
    if (phase_shared or int8_inplace) and (model_key == "quip" or run_id == "cached-scalar-20260925"):
        raise ValueError("structured lowering requires an iFairy model and a new run ID")
    if phase_shared and int8_inplace:
        raise ValueError("choose phase sharing or in-place INT8")
    if fixed_inplace and (model_key != "quip" or phase_shared or int8_inplace or run_id == "cached-scalar-20260925"):
        raise ValueError("fixed E8P lowering requires QuIP# and a new run ID")
    report = quip.remote(tokens, run_id, fixed_inplace) if model_key == "quip" else ifairy.remote(model_key, tokens, run_id, phase_shared, int8_inplace)
    print(save_report(ROOT, model_key + "_cached_scalar", report, run_id, compress=True))
    print({key: report[key] for key in ("model", "cumulative_retained_bits", "cumulative_differing_bits", "generated_text")})


@app.function(image=ifairy_image, gpu="H100", timeout=1200)
def gate_audit(half=False):
    import sys
    import torch
    sys.path.insert(0, "/root/compiler_src")
    from qllm_compiler.compiler.mini_float import FloatProgram
    if __package__:
        from .quantized_scalar_runtime import ScalarLedger, compile_operators, hadamard_expanded
    else:  # Flat modules mounted in Modal workers.
        from quantized_scalar_runtime import ScalarLedger, compile_operators, hadamard_expanded

    dtype = torch.float16 if half else torch.bfloat16
    ops = compile_operators(half)
    x = [torch.tensor([[1., -2.]], dtype=dtype, device="cuda"),
         torch.tensor([[2., 3.]], dtype=dtype, device="cuda")]
    weight = torch.tensor([[2., 4.], [-1., .5]], dtype=dtype, device="cuda")
    bias = torch.tensor([1., -1.], dtype=dtype, device="cuda")
    ledger = ScalarLedger(ops, torch.empty(1, device="cuda"))
    results = [ledger.linear(x[0], weight, bias)]
    ledger.second_branch()
    results.append(ledger.linear(x[1], weight, bias))
    program = FloatProgram()
    inputs = [program.input("x0", 16), program.input("x1", 16)]
    promoted = [program.cast(value, 32) if half else program.bfloat_to_float(value) for value in inputs]
    for row, offset in zip(((2., 4.), (-1., .5)), (1., -1.)):
        terms = [program.multiply(value, constant) for value, constant in zip(promoted, row)]
        output = program.add(program.add(*terms), offset)
        program.cast(output, 16) if half else program.float_to_bfloat(output)
    supplied = [{f"x{i}": int(word) & 65535 for i, word in enumerate(value.view(torch.int16).cpu().flatten())} for value in x]
    gates = program.compare_basis_inputs(*supplied)
    summary = ledger.summary()
    assert summary["retained_bits"] == gates["retained_ancilla_qubits"]
    assert summary["differing_bits"] == gates["differing_ancilla_bits"]
    for lane, key in enumerate(("left_hex", "right_hex")):
        expected = [int(row[key], 16) for row in gates["nodes"] if row["opcode"] in ("cast", "float_to_bfloat") and row["bits"] == 16]
        actual = [int(word) & 65535 for word in results[lane].view(torch.int16).cpu().flatten()]
        assert actual == expected, (actual, expected)
    h = torch.tensor([[1., 2., 3., 4.]], device="cuda")
    expected = torch.tensor([[5., -1., -2., 0.]], device="cuda")
    assert torch.equal(hadamard_expanded(h, None, 1), expected)
    final_ledger = ScalarLedger(ops, weight)
    with final_ledger:
        final_ledger.linear(x[0], weight, bias).float()
        final_ledger.second_branch()
        final_ledger.linear(x[1], weight, bias).float()
    final_summary = final_ledger.summary()
    assert final_summary["retained_bits"] == summary["retained_bits"] - 32
    assert len(final_ledger.records) == 1
    # Address-based tags must own their storage: PyTorch otherwise recycles a
    # discarded FP32 logits allocation for attention values in the next branch.
    assert all(value.data_ptr() == address
               for address, value in final_ledger.final_values.items())
    assert len(final_ledger.final_values) == 4
    return {"passed": True, "dtype": str(dtype), "retained_bits": summary["retained_bits"],
            "differing_bits": summary["differing_bits"], "gate_count": gates["gate_count"],
            "final_logit_cast_excluded": True, "output_storage_kept_alive": True}


@app.local_entrypoint()
def validate(run_id: str = "cached-scalar-20260925"):
    reports = [gate_audit.remote(half) for half in (False, True)]
    print(reports)
    print(save_report(ROOT, "quantized_gate_validation", reports, run_id))


@app.function(image=ifairy_image, gpu="H100", timeout=1200)
def phase_gate_audit():
    import sys
    import torch
    sys.path.insert(0, "/root/compiler_src")
    from qllm_compiler.compiler.mini_float import FloatProgram
    from qllm_compiler.compiler.phase_linear import phase_bfloat_linear
    if __package__:
        from .quantized_scalar_runtime import ScalarLedger, compile_operators
        from .ifairy_phase_runtime import compile_phase_plan
    else:  # Flat modules mounted in Modal workers.
        from quantized_scalar_runtime import ScalarLedger, compile_operators
        from ifairy_phase_runtime import compile_phase_plan

    ops = compile_operators()
    x = [torch.tensor([[1.25, -0., -3.5]], dtype=torch.bfloat16, device="cuda"),
         torch.tensor([[-2.75, 0., 1.125]], dtype=torch.bfloat16, device="cuda")]
    weights = torch.tensor([[1., -1., 0.], [-1., 0., 1.], [0., 1., -1.], [0., 0., 0.]],
                           dtype=torch.bfloat16, device="cuda") * .30078125
    bias = torch.tensor([0., -.25, .5, -0.], dtype=torch.bfloat16, device="cuda")
    plan = compile_phase_plan(weights)
    ledger = ScalarLedger(ops, torch.empty(1, device="cuda"), {weights.data_ptr(): plan})
    dense = ScalarLedger(ops, torch.empty(1, device="cuda"))
    results = []
    for index, value in enumerate(x):
        if index:
            ledger.second_branch()
            dense.second_branch()
        results.append(ledger.linear(value, weights, bias))
        native = dense.linear(value, weights, bias)
        assert not ledger.difference(results[-1], native)
    program = FloatProgram()
    inputs = [program.input(f"x{i}", 16) for i in range(3)]
    words = lambda value: (value.view(torch.int16).long() & 65535).cpu().tolist()
    phase_bfloat_linear(program, inputs, words(weights), words(bias))
    supplied = [{f"x{i}": word for i, word in enumerate(words(value)[0])} for value in x]
    gates = program.compare_basis_inputs(*supplied)
    summary, original = ledger.summary(), dense.summary()
    assert summary["retained_bits"] == gates["retained_ancilla_qubits"]
    assert summary["differing_bits"] == gates["differing_ancilla_bits"]
    for lane, key in enumerate(("left_hex", "right_hex")):
        expected = [int(node[key], 16) for node in gates["nodes"] if node["bits"] == 16]
        assert words(results[lane])[0] == expected
    for field in ("sum_bits", "sum_differing_bits", "bias_bits", "bias_differing_bits",
                  "output_bits", "output_differing_bits"):
        assert summary["records"][0][field] == original["records"][0][field]
    assert summary["retained_bits"] < original["retained_bits"]
    return {"passed": True, "retained_bits": summary["retained_bits"],
            "differing_bits": summary["differing_bits"], "gate_count": gates["gate_count"],
            "dense_retained_bits": original["retained_bits"],
            "dense_differing_bits": original["differing_bits"],
            "bitwise_dense_equivalence": True, "signed_zero_and_bias_checked": True}


@app.local_entrypoint()
def validate_phase(run_id: str):
    report = phase_gate_audit.remote()
    print(report)
    print(save_report(ROOT, "ifairy_phase_gate_validation", report, run_id))


@app.function(image=ifairy_image, gpu="H100", timeout=1200)
def int8_gate_audit():
    import sys
    import torch
    sys.path.insert(0, "/root/compiler_src")
    from qllm_compiler.compiler.int8_phase import Int8PhaseProgram, scratch_peak
    if __package__:
        from .quantized_scalar_runtime import ScalarLedger, compile_operators
        from .ifairy_int8_runtime import compile_int8_plan, integer_dot, complex_int8_forward
    else:  # Flat modules mounted in Modal workers.
        from quantized_scalar_runtime import ScalarLedger, compile_operators
        from ifairy_int8_runtime import compile_int8_plan, integer_dot, complex_int8_forward

    ops = compile_operators()
    signs = [[1, -1, 0, 1], [-1, 0, 1, -1], [0, 1, -1, 0], [0, 0, 0, 0]]
    weights = torch.tensor(signs, dtype=torch.bfloat16, device="cuda") * .30078125
    plan = compile_int8_plan(weights)
    supplied = [[-128, 127, 0, -128], [127, -128, -1, 127]]
    inputs = [torch.tensor([values], dtype=torch.int8, device="cuda") for values in supplied]
    ledger = ScalarLedger(ops, torch.empty(1, device="cuda"))
    results = [integer_dot(ledger, inputs[0], plan, "audit")]
    ledger.second_branch()
    results.append(integer_dot(ledger, inputs[1], plan, "audit"))
    gates = Int8PhaseProgram(signs).compare_basis_inputs(*supplied)
    integer_row = ledger.records[0]
    assert integer_row["retained_ancilla_bits"] == gates["retained_ancilla_qubits"]
    assert integer_row["differing_ancilla_bits"] == gates["differing_ancilla_bits"]
    assert integer_row["clean_scratch_peak_bits"] == gates["scratch_peak"] == scratch_peak(32)
    assert [value.int().cpu().flatten().tolist() for value in results] == gates["outputs"]
    assert ledger.records[1]["retained_ancilla_bits"] == 128  # Exact FP32 conversion, separate from INT32.
    cast_difference = sum(((int(a) & 0xffffffff) ^ (int(b) & 0xffffffff)).bit_count()
                          for a, b in zip(results[0].view(torch.int32).cpu().flatten(),
                                          results[1].view(torch.int32).cpu().flatten()))
    assert ledger.records[1]["differing_ancilla_bits"] == cast_difference
    expected_input_diff = sum(((a ^ b) & 255).bit_count() for a, b in zip(*supplied))
    assert int(ops.count_integer_difference(*inputs).sum()) == expected_input_diff

    # Check every INT8 code against an independent exact matrix product.
    exhaustive = torch.arange(-128, 128, device="cuda").to(torch.int8)
    exhaustive = torch.stack((exhaustive, exhaustive.flip(0), exhaustive.roll(1), exhaustive.roll(127)), dim=1).contiguous()
    got = ops.int8_phase_dot(exhaustive, plan["signs"])
    assert torch.equal(got.double(), exhaustive.double() @ plan["signs"].double().T)

    # Exercise quantization, scale records, four projections and component combination together.
    imag_weights = torch.where(weights == 0, torch.full_like(weights, .5), torch.zeros_like(weights))
    imaginary = compile_int8_plan(imag_weights)
    real = [torch.tensor([[1.25, -2., 0., 4.]], dtype=torch.bfloat16, device="cuda"),
            torch.tensor([[-1.5, 3., -.25, 0.]], dtype=torch.bfloat16, device="cuda")]
    imag = [value.flip(-1).contiguous() for value in real]
    full = ScalarLedger(ops, torch.empty(1, device="cuda"))
    outputs = []
    with full:
        for branch in range(2):
            if branch:
                full.second_branch()
            outputs.append(complex_int8_forward(full, real[branch], imag[branch], plan, imaginary, "complex"))
    summary = full.summary()
    assert summary["integer_reference_checks"] == 32
    assert len([row for row in summary["records"] if row["kind"] == "integer_result_macro"]) == 2
    assert len([row for row in summary["records"] if row["kind"] == "int8_inplace_dot"]) == 4
    assert all(torch.isfinite(value).all() for pair in outputs for value in pair)
    for branch in range(2):
        def quant(value):
            scale = 127.0 / value.abs().amax(-1, keepdim=True).clamp(min=1e-5)
            return (value * scale).round().clamp(-128, 127).to(torch.int8), scale
        qr, sr = quant(real[branch])
        qi, si = quant(imag[branch])
        def projection(q, scale, fixed):
            accumulator = (q.double() @ fixed["signs"].double().T).float()
            return (accumulator * (fixed["scale"] / scale.float())).bfloat16()
        expected = (projection(qr, sr, plan) + projection(qi, si, imaginary),
                    projection(qr, sr, imaginary) - projection(qi, si, plan))
        assert all(not full.difference(a, b) for a, b in zip(outputs[branch], expected))
    return {"passed": True, "integer_core": gates,
            "int8_popcount_checked": True, "all_int8_codes_checked": True,
            "complex_forward_checked": True, "complex_retained_bits": summary["retained_bits"],
            "complex_differing_bits": summary["differing_bits"],
            "precision": summary["precision"]}


@app.local_entrypoint()
def validate_int8(run_id: str):
    report = int8_gate_audit.remote()
    print(report)
    print(save_report(ROOT, "ifairy_int8_gate_validation", report, run_id))


@app.function(image=quip_image, gpu="A100-40GB", timeout=1200)
def quip_fixed_audit():
    import struct
    import torch
    if __package__:
        from .quantized_scalar_runtime import ScalarLedger, compile_operators
        from .quip_fixed_runtime import compile_fixed_plan, exact_reference, fixed_linear
    else:  # Flat modules mounted in Modal workers.
        from quantized_scalar_runtime import ScalarLedger, compile_operators
        from quip_fixed_runtime import compile_fixed_plan, exact_reference, fixed_linear
    ops = compile_operators(half=True)
    # Exhaust all finite FP16 encodings, including both signed zeros.
    words = [word for word in range(65536) if (word >> 10) & 31 != 31]
    raw = torch.tensor([word if word < 32768 else word-65536 for word in words],dtype=torch.int16,device="cuda")
    inputs = raw.view(torch.float16)
    encoded = ops.quip_encode(inputs)
    expected = (inputs.double()*2**24).long()
    assert torch.equal(encoded, expected)
    restored = ops.quip_round((encoded*4).contiguous()).view(torch.int16)
    target = raw.clone()
    target[target == -32768] = 0  # exact integer zero has no sign
    assert torch.equal(restored, target)
    # Halfway values and their immediate integer neighbors exercise direct
    # ties-to-even rounding without a potentially double-rounded FP32 cast.
    magnitudes = sorted(set(expected.abs().cpu().tolist()))
    probes = {0, 1, 2, 3, 2**43, 2**57-1}
    for left, right in zip(magnitudes, magnitudes[1:]):
        midpoint = 2*(left+right)
        probes.update((midpoint-1, midpoint, midpoint+1))
    overflow = 65520*2**26
    probes.update((overflow-1, overflow, overflow+1))
    values = sorted(probes | {-value for value in probes})
    def rounded(value):
        try:
            return struct.unpack('<H',struct.pack('<e',value*2.**-26))[0]
        except OverflowError:
            return 0xfc00 if value < 0 else 0x7c00
    actual = ops.quip_round(torch.tensor(values,dtype=torch.int64,device='cuda')).view(torch.int16).cpu().tolist()
    assert [word & 65535 for word in actual] == [rounded(value) for value in values]
    for bits in (41,64):
        a = expected[:1024].contiguous()
        b = -expected[-1024:].contiguous()
        got = ops.quip_integer_difference(a,b,bits).cpu().tolist()
        mask = (1<<bits)-1
        assert got == [((x^y)&mask).bit_count() for x,y in zip(a.cpu().tolist(),b.cpu().tolist())]
    torch.manual_seed(811)
    weight = ((torch.randint(0,12,(16,64),device='cuda')*2-11).float()/4).half()
    plan = compile_fixed_plan(weight)
    x = [torch.randn(2,64,device='cuda').half() for _ in range(2)]
    ledger = ScalarLedger(ops,torch.empty(1,device='cuda'))
    outputs=[]
    for branch in range(2):
        if branch: ledger.second_branch()
        with ledger:
            outputs.append(fixed_linear(ledger,x[branch],plan,'audit/E8P').float())
    summary = ledger.summary()
    assert summary['retained_bits'] == 2*64*41 + 2*16*(64+16+32)
    serial=[]
    for branch in x:
        rows=[]
        integers=(branch.double()*2**24).long().cpu().tolist()
        coefficients=plan['coefficients'].cpu().tolist()
        for row in integers:
            rows.append([sum(a*b for a,b in zip(row,w)) for w in coefficients])
        serial.append(rows)
    expected_diff=sum(((a^b)&((1<<41)-1)).bit_count() for a,b in zip((x[0].double()*2**24).long().flatten().cpu().tolist(),(x[1].double()*2**24).long().flatten().cpu().tolist()))
    for arow,brow in zip(*serial):
        for a,b in zip(arow,brow):
            expected_diff += ((a^b)&((1<<64)-1)).bit_count()
            aw,bw=rounded(a),rounded(b)
            expected_diff += (aw^bw).bit_count()
            def recast(word):
                return struct.unpack('<I',struct.pack('<f',struct.unpack('<e',struct.pack('<H',word))[0]))[0]
            expected_diff += (recast(aw)^recast(bw)).bit_count()
    assert summary['differing_bits'] == expected_diff
    for branch in range(2):
        expected_words=[rounded(value) for row in serial[branch] for value in row]
        assert [v&65535 for v in outputs[branch].half().view(torch.int16).flatten().cpu().tolist()] == expected_words
    extremes=torch.full((2,11008),65504*2**24,dtype=torch.int64,device='cuda')
    extremes[1].neg_()
    coefficients=torch.full((2,11008),11,dtype=torch.int8,device='cuda')
    coefficients[1].neg_()
    accum=ops.quip_accumulate(extremes,coefficients)
    assert torch.equal(accum,exact_reference(extremes,coefficients))
    assert accum[0,0].item()==65504*2**24*11*11008
    return {'finite_fp16_encodings_checked':len(words),'rounding_boundary_values_checked':len(values),
            'integer_popcount_widths':[41,64],'full_width_extreme_dots_checked':4,
            'retained_bits':summary['retained_bits'],'differing_bits':summary['differing_bits'],
            'independent_python_dot_and_popcount_match':True}


@app.local_entrypoint()
def validate_quip_fixed(run_id: str):
    print(save_report(ROOT, 'quip_fixed_gpu_validation', quip_fixed_audit.remote(), run_id))
