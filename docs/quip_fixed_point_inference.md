# QuIP# full-model fixed-point inference

This experiment replaces the E8P projection dots in the pinned
`relaxml/Llama-2-7b-E8P-2Bit` checkpoint with exact integer accumulation.
The model revision is `22c75336223c885adf2cc95db52958cd6266c5bf`, and the
QuIP# source revision is `1d8f873e9a2a8b86b12bb1064c312c5689b77d98`.

## Arithmetic and retained records

E8P weights are fixed odd integers m divided by four, with |m| <= 11.
Each finite FP16 input x is encoded exactly as X = x * 2^24 in a signed
41-bit word. A dot accumulates sum(X*m) in one signed INT64 word, then rounds
the exact result times 2^-26 directly to FP16, using round to nearest with
ties to even. The following FP32 recast is counted by the existing runtime.

The implementation uses fixed shifts and reversible in-place additions.
Each addition computes an updated sum into a temporary register, swaps it
with the accumulator, then uncomputes the old sum using the preserved input.
Temporary registers return to zero and can be reused. The retained records
per projection are therefore the 41-bit input encodings, 64-bit final
accumulators, and 16-bit rounded outputs. The subsequent 32-bit recasts are
separate records. The original FP16 inputs remain available.

The largest model inner dimension is 11008. Even if every activation has the
largest finite FP16 magnitude, the absolute sum is bounded by
65504 * 2^24 * 11 * 11008 = 133,072,655,359,148,032. This requires 58 signed
bits and fits in INT64. No additional activation quantization is introduced,
but rounding only once can differ from the old ordered FP32 partial sums.

Hadamard transforms, scaling, dynamic attention dots, the output head, and
other floating operations preserve the previous implementation. The report
counts retained arithmetic records, excluding incoming cache storage,
fixed parameters, prompt registers, final logits/tokens, and reusable clean
scratch. It is not a full-model gate count or a physical-qubit estimate.
Other floating operations retain the existing result-macro boundary.

## Validation

Before the full run, the GPU kernels passed:

- All 63,488 finite FP16 encodings, including subnormals and signed zero.
- 190,469 rounding-boundary values, including halfway cases and overflow.
- Independent Python popcounts for the 41-bit and 64-bit representations.
- Four extreme 11008-column integer dots.
- A paired projection ledger checked against Python integer sums, rounding,
  and bitwise differences, including the FP32 recast.

The underlying reversible construction was also executed and inverted for
one complete row of a real captured E8P tile, including conversion and
rounding. See [the tile probe](quip_fixed_point_probe.md). The full inference
uses value-executed ledgers of that arithmetic, not a materialized full-model
OpenQASM circuit.

During full inference, every encoded activation is checked against its exact
FP64 conversion. Every integer accumulator is checked independently by
splitting X into high and low radix-2^24 parts, evaluating two FP64 dots, then
recombining their integer results. All terms and partial sums in these split
dots are exactly representable in FP64. Every rounded output is checked for
finiteness and against the final FP16 rounding bound. Every E8P projection
also runs the old ordered floating dot on the same incoming activation as
a diagnostic. Native logits are compared on the generated token history;
these native forwards are not an independent native greedy trajectory.

The offline comparison validates every ledger formula and total, matches
all E8P projection dimensions and call positions against the original run,
and compares both complete generated token sequences.

## Completed result

The full run completed in 472.7 seconds. Both branches produced 50 tokens,
and every token matches the original floating implementation.

| Retained arithmetic records | Original ordered floating | Fixed-point E8P |
| --- | ---: | ---: |
| Total bits | 33,404,858,395,904 | 1,501,672,688,896 |
| Differing bits | 8,772,832,741,378 | 527,344,282,522 |

The total falls by 95.5046% (22.2451-fold) and the differing count by 93.9889%
(16.6359-fold). This is a measured complete-model comparison, not a tile
extrapolation. The offline validator passed all ledger sums and formulas and
aligned all 6,400 E8P projection calls with the original run. The runtime
checked 209,420,288 integer output values across both branches exactly.

The maximum E8P projection relative L2 difference from the old ordered dot on
the same input is 0.00523821%. The largest final-logit relative deviation from
native execution is 0.582614%, compared with 1.51426% for the original counted
program. Both counted programs agree with native next-token choices in all
100 branch-forwards on their generated histories. The largest arithmetic
error-to-bound ratio is 0.999512. These are task-specific observations, not a
general model accuracy guarantee.

| Remaining record category | Total bits | Differing bits |
| --- | ---: | ---: |
| E8P fixed encodings, accumulators, and FP16 outputs | 10,730,266,624 | 2,864,750,347 |
| Other floating dot histories | 1,413,765,464,064 | 500,707,147,348 |
| Other floating result macros, including FP32 recasts | 77,176,958,208 | 23,772,384,827 |

The remaining floating dots account for 94.1% of retained bits. Their total
includes 419,385,753,600 bits in the output head and 994,379,710,464 in other
floating matrix products. Further reductions would require changing those
operations too. Relative to the completed iFairy 700M INT8 run, this QuIP# 7B
run still has 3.91 times the retained bits and 5.12 times the differing bits.
The models have different sizes, so this is not an architecture-only ranking.

Evidence: `quip_cached_scalar.json.gz`, `comparison.json`,
`quip_fixed_gpu_validation.json`, and `source_sha256.json` in the run folder.
The comparison includes hashes of both input reports. The full-model Modal
run is `ap-bFTgfdxN1M0m8aZD2igR5I`; the GPU audit is
`ap-FKlpRJddmYA9ovLlW6m1Nn`.

## Reproduction

The run uses the same experimentalist spin-up/spin-down prompts as the paper,
28-token prefill and 49 cached single-token steps, producing 50 tokens per
branch. Its artifacts are under `results/runs/quip-fixed-20260927-v1/`.
The original floating report remains unchanged at
`results/runs/cached-scalar-20260925-quip-storage/quip_cached_scalar.json.gz`.

```sh
uv run --locked modal run scripts/experiments/count_quantized_cached_modal.py::validate_quip_fixed \
  --run-id NEW_RUN_ID
uv run --locked modal run scripts/experiments/count_quantized_cached_modal.py::main \
  --model-key quip --tokens 50 --run-id NEW_RUN_ID --fixed-inplace
uv run --locked python scripts/validation/compare_quip_fixed_run.py \
  results/runs/cached-scalar-20260925-quip-storage/quip_cached_scalar.json.gz \
  results/runs/NEW_RUN_ID/quip_cached_scalar.json.gz \
  --output results/runs/NEW_RUN_ID/comparison.json
```
