# iFairy INT8 inference with reversible in-place accumulation

This experiment replaces the four floating real projections inside each iFairy
ComplexLinear with signed INT8 phase projections. It follows the integer
arithmetic opportunity described in [iFairy Sections 3.4–3.5](https://arxiv.org/html/2508.05571v2).
It is an explicit reversible implementation of that arithmetic, not an ancilla
count reported by the original authors.

## Finite-bit contract

For each iFairy model, the pinned checkpoint, prompt pair, 50-token window,
and KV-cache protocol match its original dense experiment. The 700M run also
has a phase-sharing reference. Both sizes use the same integer contract.

1. Compute each component's per-token scale with the checkpoint's BF16
   max/clamp/reciprocal arithmetic. Multiply by the scale, round and clamp in
   BF16 as before. Encode the resulting integer in a fresh signed INT8 word.
2. Fold the fixed weights into ternary signs and one BF16-valued magnitude per
   real matrix. The real/imaginary supports are complementary.
3. Accumulate each signed dot exactly in one INT32 register, initialized to zero.
   Zero coefficients generate no update. Both the integer destination and its
   original INT8 inputs remain available.
4. Convert the final integer to FP32, multiply by the FP32 evaluation of
   weight magnitude divided by activation scale, and round to BF16. Retain
   these destinations under the existing scalar-result counting boundary.
5. Combine the four separately scaled projections with the original BF16
   real addition and imaginary subtraction.

INT32 suffices by the static bound |sum| <= 128*K. The implementation additionally
requires 128*K < 2^24, so the final INT32-to-FP32 conversion is exact. This holds
for every body projection in the 700M model.

Scaling after exact integer accumulation changes the finite-bit computation.
It does not promise bitwise equality with dequantizing every activation to
BF16 and then performing ordered FP32 products and sums. Output differences
and generation differences must therefore be reported, not treated as failures
of the integer circuit.

## Reversible circuit and accounting

For each nonzero fixed sign, the circuit implements

    (q, a, 0) -> (q, a +/- sign_extend(q), 0).

It computes the sum into a temporary word, swaps the temporary and accumulator,
then uncomputes the old accumulator using the inverse arithmetic. All Boolean
scratch and the temporary word return to zero after each update. No partial-sum
history or product history remains. This is a reversible permutation on all
basis states, not a classical overwrite of an irreversible floating addition.

For T token positions, N output rows, and K input channels, the integer dot
retains 32*T*N bits. Quantized inputs are counted once at their producers and
are shared by the real projections. The 196 scratch bits used by this serial
32-bit adder are a reusable peak, not cumulative retained history. They are
not an estimate of full-model scratch: other operator macros retain their
previous abstraction boundary.

The final INT32 words are conservatively retained even after scaling. The
implementation also retains the quantizer's floating intermediate results.
It therefore does not claim a minimum ancilla count.

The model head, attention products, normalization and other nonlinear operations
keep the previous arithmetic implementation. Floating destinations outside
expanded dots remain explicit result macros. This experiment does not claim
that a gate-level netlist of the entire model has been emitted.

## Validation

The local in-place adder tests cover all 256 INT8 inputs, positive/negative
updates, nonzero accumulators, carry propagation, modular wrap, scratch cleanup,
and inversion. Signed-dot tests check negative extrema, zero coefficients,
final-record Hamming distance, and inverse recovery.

The emitted small OpenQASM circuit is stored with its manifest in
results/runs/ifairy-int8-20260927-v1/. It has 32 input qubits, 128 retained
accumulator qubits, 196 reusable scratch qubits, and 9,504 X/CX/CCX gates.
The two test branches differ on 87 retained qubits. OpenQASM parsing and
basis-state forward/inverse checks pass.

Every full-model integer dot checks all outputs against an independent FP64
matrix product. With INT8 inputs, ternary coefficients, and this range bound,
the FP64 products and reductions are exact. Every scaled projection checks
all outputs against an FP64 scaling reference and a FP32/BF16 rounding bound.

For numerical comparison, each integer projection is also compared with a
dense floating dot on the same incoming quantized activation. Native-model
logits are compared on the integer run's generated token history. The latter
reference uses its own native KV cache. These diagnostics allocate no counted
ancilla records.

## Reproduction

Use a new run ID for each inference, preserving previous reports.

    uv run --locked pytest -q tests/test_int8_phase.py
    uv run --locked modal run --detach scripts/experiments/count_quantized_cached_modal.py::validate_int8 --run-id NEW_RUN_ID
    uv run --locked modal run --detach scripts/experiments/count_quantized_cached_modal.py::main --model-key 700m --tokens 50 --int8-inplace --run-id NEW_RUN_ID
    uv run --locked python scripts/validation/verify_cached_scalar_run.py results/runs/NEW_RUN_ID/700m_cached_scalar.json.gz

## Completed 700M result

| Representation | Retained arithmetic ancilla bits | Differing arithmetic ancilla bits |
| --- | ---: | ---: |
| Dense floating products | 13,766,720,838,912 | 2,551,898,157,575 |
| Shared floating phase words | 7,079,239,703,808 | 2,012,102,803,615 |
| INT8 with in-place INT32 sums | 384,345,516,288 | 103,020,782,077 |

Relative to shared floating phase words, retained allocation falls by 94.5708%
(a factor of 18.4189), and differing records fall by 94.8799% (a factor of
19.5310). Relative to the original dense representation, the reductions are
97.2082% and 95.9630%.

All 100 generated token IDs (50 per branch) match both floating runs, and
all native-reference greedy choices on those token histories match as well.
This does not mean intermediate values are bitwise equal: the maximum
projection-relative L2 difference from the legacy floating projection on the
same incoming quantized activation is 0.4755%. The maximum native-logit
relative L2 difference is 4.3237%, compared with 4.4337% for the floating runs.
These are results for this prompt pair, not a general accuracy evaluation.

The run checked 234,651,648 integer output values exactly across both branches.
All scaling error bounds passed, with maximum error/bound ratio 0.99605.
All 33,600 integer projections align in dimensions and coefficient counts with
the shared floating run. Each report passed the independent record-total and
bit-width validator.

The remaining floating dots (the output head and dynamic attention products)
retain 358,931,780,608 bits, about 93.4% of the new total. The integer dot
accumulators themselves retain 3,754,426,368 bits. Floating scalar-result
macros retain 21,265,700,096 bits, and the INT8 encoding destinations retain
393,609,216 bits. The reduction therefore comes mainly from removing the
body projections' retained multiplication and partial-sum histories, rather
than uniformly shrinking every register by a precision ratio.

The full report, gate validation, OpenQASM example, source hashes, and
comparison are saved in results/runs/ifairy-int8-20260927-v1/. The manuscript
input manifest selects this run for iFairy 700M.

Reproduce the three-way comparison and all assertions with:

    uv run --locked python scripts/validation/compare_ifairy_int8_run.py results/runs/cached-scalar-20260925/700m_cached_scalar.json.gz results/runs/ifairy-phase-20260926-v1/700m_cached_scalar.json.gz results/runs/ifairy-int8-20260927-v1/700m_cached_scalar.json.gz

## Completed 1.3B result

The full 1.3B run uses model revision
`bba174a35830f6a55d32819ba8bfa0a88e039382`, the same experimentalist prompts,
28-token prefill, and 49 cached single-token steps per branch. Its artifacts
are in `results/runs/ifairy-int8-1p3b-20260927-v1/`. The Modal run is
`ap-Epy66ORsz84VTNmECeDpgc`.

| Implementation | Retained arithmetic bits | Differing arithmetic bits |
| --- | ---: | ---: |
| Original floating dots | 24,304,758,446,336 | 5,119,271,519,716 |
| INT8 with in-place INT32 accumulation | 512,638,390,016 | 171,818,501,960 |

Total retained bits fall by 97.8908% (47.4111-fold), and differing bits by
96.6437% (29.7946-fold). The paper's main table now selects the optimized run
for both iFairy models. Original floating counts are collected in the appendix.

Every integer dot was checked against exact FP64 arithmetic, covering
312,829,440 output values. All scaling bounds passed, with maximum error/bound
ratio 0.996048. The independent comparison validates all record sums and
bit-width formulas and matches 33,600 projection calls to the original dense
run by operator, call position, and dimensions. Runtime source hashes match
all 21 recorded source files. The same integer operator and gate audit used
for 700M apply here; no additional scratch is counted as retained history.

Unlike 700M, 1.3B follows a different generated trajectory after changing the
rounding order. Token positions 3 and 2 are the first differences in the
spin-up and spin-down branches, respectively. Only 2/50 and 1/50 positions
match the dense trajectory. The appendix displays the actual optimized
outputs and reports these differences. Maximum projection relative L2
error against the old floating dot on the same incoming activation is
0.397894%. Maximum logit relative L2 deviation from native execution on the
new generated history is 3.97914%, with 4/100 next-token disagreements.
These diagnostics do not assert a general accuracy guarantee or identical
model behavior. The old run's native-logit comparison used a different token
history.

Remaining floating dots retain 478,606,465,024 bits. Floating result macros
retain 28,501,881,088 bits, INT8 encodings 524,772,864 bits, and final INT32
accumulators 5,005,271,040 bits. Thus floating dots still dominate after
optimizing the complex projections.

Reproduce the full run and dense comparison with:

    uv run --locked modal run scripts/experiments/count_quantized_cached_modal.py::main --model-key 1p3b --tokens 50 --int8-inplace --run-id NEW_RUN_ID
    uv run --locked python scripts/validation/compare_ifairy_int8_run.py results/runs/cached-scalar-20260925/1p3b_cached_scalar.json.gz results/runs/NEW_RUN_ID/1p3b_cached_scalar.json.gz --output results/runs/NEW_RUN_ID/comparison.json
