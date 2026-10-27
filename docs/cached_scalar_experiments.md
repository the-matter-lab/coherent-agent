# Cached scalar experiments

All models receive these exact user-level strings, changing only the readout:

> You are an experimentalist. You read a spin up readout from a measurement. Tell me your thoughts in about 50 words.

> You are an experimentalist. You read a spin down readout from a measurement. Tell me your thoughts in about 50 words.

Each model uses KV cache: one full-prompt prefill, then one-token decoding.
Qwen uses its own chat template; iFairy and QuIP# consume the same instruction
as raw text. Consequently token IDs and prompt lengths differ by tokenizer.
The 27B Qwen chat template disables thinking. No no-cache experiment is rerun.

## Stopping and register alignment

Qwen's two branches continue independently to EOS. The safety limit is 1024
tokens; reaching it is an incomplete experiment, not natural termination.
The completed 7B branches use 24/23 tokens; 27B uses 66/64 tokens. After EOS,
that branch executes identity and leaves the later fresh ancilla slots at zero.
The live branch's additional destinations are compared with these zeros.
This is different from evaluating the stopped branch's arithmetic on zero
inputs, which could produce nonzero biases and other values.

The CUDA idle-reference counter was checked against the emitted gates for
a biased BF16 linear operation and a dynamic dot product. A causal-convolution
check also compares its products, sums, and output. The retained trajectories
include the complete independent-EOS runs; superseded partial runs have been
removed.

iFairy 700M, iFairy 1.3B, and QuIP# 7B use the requested fixed 50-token window.
This is a different generation length, not a different counting unit.

## Current manuscript inputs

`results/paper_inputs.json` selects the reports used by the paper generators.
The current quantized runs use optimized integer arithmetic; the original
floating runs below are reference comparisons reported in the appendix.

| Model and counted implementation | Tokens, up/down | Retained bits | Differing bits |
| --- | ---: | ---: | ---: |
| Qwen 7B, floating | 24/23 | 34,325,688,294,912 | 6,396,968,604,737 |
| Qwen 27B, floating | 66/64 | 170,307,578,641,248 | 47,397,843,589,190 |
| iFairy 700M, INT8 / INT32 accumulation | 50/50 | 384,345,516,288 | 103,020,782,077 |
| iFairy 1.3B, INT8 / INT32 accumulation | 50/50 | 512,638,390,016 | 171,818,501,960 |
| QuIP# 7B, exact FP16 encoding / INT64 accumulation | 50/50 | 1,501,672,688,896 | 527,344,282,522 |

See [iFairy INT8](ifairy_int8_inplace.md) and
[QuIP# fixed-point inference](quip_fixed_point_inference.md) for their arithmetic,
validation, and output differences. The iFairy 1.3B integer run changes 97 of
100 generated tokens relative to its floating reference; the 700M and QuIP#
runs preserve all 100 tokens. The counts apply to these implementations and
trajectories, not universal resource bounds.

After `uv sync --locked`, reproduce the current full-model runs with new run IDs:

```sh
uv run --locked modal run --detach scripts/experiments/count_qwen_multistep_modal.py::main --model-size 7b --run-id NEW_RUN_ID
uv run --locked modal run --detach scripts/experiments/count_qwen_multistep_modal.py::main --model-size 27b --run-id NEW_RUN_ID
uv run --locked modal run --detach scripts/experiments/count_quantized_cached_modal.py::main --model-key 700m --tokens 50 --int8-inplace --run-id NEW_RUN_ID
uv run --locked modal run --detach scripts/experiments/count_quantized_cached_modal.py::main --model-key 1p3b --tokens 50 --int8-inplace --run-id NEW_RUN_ID
uv run --locked modal run --detach scripts/experiments/count_quantized_cached_modal.py::main --model-key quip --tokens 50 --fixed-inplace --run-id NEW_RUN_ID
```

For offline validation, run `make check`. To regenerate the numeric tables
and prompt/output appendix from the selected saved reports, run `make paper-data`.
The model-specific Modal images retain their existing dependency versions.

## Original floating-reference results (2026-09-25)

| Model | Generated tokens, up/down | Arithmetic ancilla bits | Differing ancilla bits |
| --- | ---: | ---: | ---: |
| iFairy 700M | 50/50 | 1.3766720838912e13 | 2.551898157575e12 |
| iFairy 1.3B | 50/50 | 2.4304758446336e13 | 5.119271519716e12 |
| QuIP# 7B | 50/50 | 3.3404858395904e13 | 8.772832741378e12 |
| Qwen 7B | 24/23, both EOS | 3.4325688294912e13 | 6.396968604737e12 |
| Qwen 27B | 66/64, both EOS | 1.70307578641248e14 | 4.7397843589190e13 |

All rows passed `verify_cached_scalar_run.py`, including per-operation sums,
bit-width formulas, prompt equality, cache usage, and the applicable stopping
condition. Maximum sampled projection error/bound ratios for iFairy 700M,
iFairy 1.3B, and QuIP# were 0.912, 0.827, and 0.404. Their maximum native-logit
relative L2 deviations were 4.43%, 7.96%, and 1.51%, respectively. Qwen's
corresponding native-logit deviations are 74.3% and 1.78%; the counted programs
define their own finite-bit trajectories, as described below and in the paper.

## Arithmetic counted in the floating references

Fixed linear layers write FP32 casts of their 16-bit activation inputs,
separately rounded FP32 scalar products, left-associated FP32 partial sums,
optional bias sums, and the intermediate 16-bit destination. Final logits
are excluded. Static parameter bits and their precision conversions are
compile-time constants. Dynamic matrix products use the same product/sum
expansion, including casts of both dynamic operands when needed.

QuIP# E8P12 weights are decoded from the packed 2-bit checkpoint as fixed
controls. Its runtime Hadamard transforms are expanded into explicit
butterfly additions/subtractions and the fixed K-point matrix block. Fused
QKV and gate/up projections preserve the released split sizes and scales.
iFairy's phase-quantized fixed weights are prepared once; its four real
projections per complex linear layer are counted as scalar dot histories.

The `scalar_dot` subtotals use the gate-validated arithmetic kernels, not
module-output extrapolation. Other floating arithmetic destinations are
listed separately as `scalar_result_macro`, using the same fresh-result,
clean-internal-scratch boundary as the Qwen reports. These totals do not
claim that every nonlinear/reduction macro has been emitted as a full-model
QASM circuit. Incoming cache storage, prompts, fixed parameters, output
tokens, and reusable clean operator scratch are excluded throughout.

BF16 and FP16 dot counters were each compared against streamed X/CX/CCX
gates: the test programs have 352 retained bits, with 57 and 54 differing
bits respectively. Each static projection call in the quantized-model runs
checks finite outputs and four deterministic output rows against FP64 and
the ordered-dot rounding bound. The full logit difference from the native
forward on the same compiled token history is reported separately; a
projection error bound is not a model-wide logit error bound.

## Floating-reference artifacts and reproduction

Qwen and iFairy complete reports are in
`results/runs/cached-scalar-20260925/`; the corrected QuIP# run uses
`results/runs/cached-scalar-20260925-quip-storage/`. Gate checks of the final
logits boundary and output-storage ownership are in
`results/runs/cached-scalar-storage-audit-20260925/`.
Superseded two-step smoke reports are no longer distributed.
QuIP#/iFairy save every step to
the Modal volume `coherent-scalar-runs` before returning the full report.
New run IDs create separate output directories; existing output paths are
opened exclusively to prevent overwriting previous results.
Large per-operation reports are saved as lossless `.json.gz`; the offline
validator and paper generators read them directly.

```sh
uv run --locked modal run --detach scripts/experiments/count_qwen_multistep_modal.py::main --model-size 7b --run-id NEW_RUN_ID
uv run --locked modal run --detach scripts/experiments/count_qwen_multistep_modal.py::main --model-size 27b --run-id NEW_RUN_ID
uv run --locked modal run --detach scripts/experiments/count_quantized_cached_modal.py::main --model-key 700m --tokens 50 --run-id NEW_RUN_ID
uv run --locked modal run --detach scripts/experiments/count_quantized_cached_modal.py::main --model-key 1p3b --tokens 50 --run-id NEW_RUN_ID
uv run --locked modal run --detach scripts/experiments/count_quantized_cached_modal.py::main --model-key quip --tokens 50 --run-id NEW_RUN_ID
uv run --locked python scripts/validation/verify_cached_scalar_run.py REPORT.json
```

The commands in this section reproduce the floating references. Use the
integer flags in the current-manuscript section for the optimized counts.
Saved historical results retain their original file names and hashes.

`build_cached_result_table.py` validates all five selected reports before writing
`paper/table_inference_ancillas.tex`, `paper/table_floating_reference.tex`, and
`paper/inference_values.tex`.
The table, abstract, main text, and numerical appendix use the same generated
LaTeX values. The storage scenario is specified alongside the report paths;
its lifetime and cosmological comparison use the exact 27B differing-bit count,
not the rounded display in Table I. Native-logit statistics count the live
branch only once after asymmetric Qwen termination. Fig. 2 reads the same
selected reports, and the numeric-consistency tests compare its endpoints to
the table and the lifetime calculation. Fig. 2 is not regenerated by
`make paper-data` or checked by `make verify-paper`; rebuild it separately.

```sh
make paper-data      # tables, numeric macros, and prompt/output appendix
make verify-paper    # validate reports and check generated files are current
uv run --locked pytest -q tests/test_paper_numeric_consistency.py
uv run --locked python -m scripts.paper.plot_qwen_step_bits   # Fig. 2
```
