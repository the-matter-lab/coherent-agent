# iFairy phase-weight register sharing

The original iFairy paper exploits weights with phases in `{+1, -1, +i, -i}`
to replace complex multiplication with component selection and sign changes
([Section 3.5](https://arxiv.org/html/2508.05571v2)). The released 700M checkpoint
code also applies separate real-axis and imaginary-axis scales. Its four real
projections operate on dequantized BF16 activations and separately round their
outputs before the final real/imaginary addition or subtraction.

The previous cached scalar experiment expanded every matrix element into a
fresh FP32 product, even though each fixed real weight matrix has only three
values: `0`, `+s`, and `-s`. That representation misses a sharing opportunity.

## Implemented representation

For every input position in a real projection, retain its FP32 cast and three
shared words: `x*s`, `-(x*s)`, and `x*(+0)`. Every output row selects its term
from these words using the fixed weight's code. These are compile-time wiring
choices, not outcome-dependent controls. Reading a shared word as the source
of several reversible additions does not require copies of the word.

The negative is a sign-bit operation. The zero product retains its input's
sign, which is necessary for bitwise equivalence when the sum is zero. All
left-associated FP32 additions and BF16 destination casts remain in their
previous order. In particular, scaling is not moved across a sum, and zero
additions are not dropped.

For a projection with `t` input positions, `k` input channels, and `n` output
channels, the old `32*t*n*k` product bits become `3*32*t*k` shared bits. Casts,
sum destinations, bias destinations, and output destinations have the same
allocation boundary as before. Shared words are retained history, not clean
scratch. Their branch differences are computed from their actual values once
per word, rather than counting the same word again for every output row.

This is a conservative use of the phase alphabet within the previous floating
arithmetic contract. It is not the paper's complete INT8 addition-only kernel,
nor a minimum-space reversible implementation. It still keeps all partial sums,
full-width sign/zero words, and separate real projections. An integer accumulator
or fused complex reduction needs its own finite-bit contract and validation.

## Validation and reproduction

`tests/test_phase_linear.py` executes the emitted X/CX/CCX gates, checks dense
outputs including signed zero, checks clean scratch, and runs the inverse to
recover the inputs and zero all history. The GPU gate audit additionally checks
nontrivial scaling, signed zero, bias, retained bits, and differing bits against
the same compiler program. Its test has 832 retained bits and 129 differing
bits, compared with 928 and 132 in the dense representation.

Every phase projection in the full run compares **all** its BF16 output words
and FP32 accumulator words bitwise with the previous dense dot evaluation, in
both branches. This checks representation equivalence separately from the
existing sampled FP64 error-bound audit and native-model logit comparison.

```sh
uv run --locked pytest -q tests/test_phase_linear.py
uv run --locked modal run --detach scripts/experiments/count_quantized_cached_modal.py::validate_phase --run-id NEW_RUN_ID
uv run --locked modal run --detach scripts/experiments/count_quantized_cached_modal.py::main --model-key 700m --tokens 50 --phase-shared --run-id NEW_RUN_ID
uv run --locked python scripts/validation/verify_cached_scalar_run.py results/runs/NEW_RUN_ID/700m_cached_scalar.json.gz
```

Run IDs must be new. The selected manuscript input reports are not overwritten.
The initial optimized run is in `results/runs/ifairy-phase-20260926-v1/`, with
the gate audit and source hashes recorded alongside the inference report.

## Completed 700M comparison

Both branches ran for the same 50-token window with the pinned checkpoint,
prompts, cache protocol, and arithmetic precision of the baseline.

| Quantity | Dense products | Shared phase words | Reduction |
| --- | ---: | ---: | ---: |
| Retained arithmetic ancilla bits | 13,766,720,838,912 | 7,079,239,703,808 | 48.5772% |
| Differing arithmetic ancilla bits | 2,551,898,157,575 | 2,012,102,803,615 | 21.1527% |
| Phase-projection product/bank bits | 6,696,927,756,288 | 9,446,621,184 | 99.8589% |

All generated tokens match the baseline. Across 33,600 aligned phase projection
calls, the casts, partial sums, bias sums, and output records have identical
retained and differing bit counts. All 287,900 other operation records match
exactly. During inference, 234,651,648 projection output positions were checked
in both BF16 and FP32 against dense arithmetic, with zero bit differences.
The comparison accounts for the entire total reduction as replacing the old
per-element product history by the shared bank history.

The differing count falls less than the total allocation because partial sums
already accounted for most branch differences. Those sum records are preserved
by this transformation. The result therefore improves the specified reversible
representation without establishing an architecture-wide lower bound.

A subsequent [INT8 in-place accumulation experiment](ifairy_int8_inplace.md)
tests a different finite-bit arithmetic contract and removes the retained
partial-sum history. Its full 700M comparison is reported separately.

The complete assertions and input-file hashes are in `comparison.json` alongside
the run. Reproduce the comparison with:

```sh
uv run --locked python scripts/validation/compare_ifairy_phase_run.py results/runs/cached-scalar-20260925/700m_cached_scalar.json.gz results/runs/ifairy-phase-20260926-v1/700m_cached_scalar.json.gz
```
