# QuIP# E8P fixed-point feasibility probe

The captured E8P projection supports an integer accumulation strategy similar
to the iFairy experiment. This document records the initial tile experiment. The subsequent complete
QuIP# 7B run and its validated counts are documented in
[full-model fixed-point inference](quip_fixed_point_inference.md).

## Arithmetic contract

Exhaustive decoding of all 65,536 E8P indices with the captured codebook gives
weights of the form m/4, with m in {±1, ±3, ±5, ±7, ±9, ±11}. The decoder is
checked against the pinned official implementation:

https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12.py

Every finite FP16 activation is exactly X times 2^-24, where X fits in a signed
41-bit word. The dot product is therefore exactly (sum X*m) times 2^-26 before
rounding. Fixed coefficients require only signed shifts and additions.
For the captured full-model projection dimensions 4096 and 11008, even the
largest finite FP16 inputs give a worst-case accumulator magnitude of
133,072,655,359,148,032. This needs 58 signed bits, so an INT64 accumulator is
sufficient. No additional activation quantization is introduced.

The prototype preserves each input, creates its 41-bit fixed-point encoding,
and reuses one 64-bit accumulator per output. Each update computes into a
temporary word, swaps, and uncomputes the old value. Clean scratch is reused.
The exact sum is rounded once to FP16 and recast to FP32 at the same destination
boundary used by the existing ledger. This rounding order differs from the
existing ordered FP32 partial sums and need not give identical outputs in
general. Hadamard transforms and scaling outside this dot remain unchanged.

## Measured tile

Input: `results/quip/quip_e8p_model_tile_T5.json`, model
`relaxml/Llama-2-7b-E8P-2Bit`, module `h0/self_attn/qkv_proj`, token position 2,
16 output rows and 64 input columns. The capture uses the older prompts
“the spin up state.” and “the spin down state.”, not the paper's current
50-token inference protocol.

| Retained arithmetic records | Ordered floating dot | Fixed-point dot |
| --- | ---: | ---: |
| Total bits | 67,840 | 4,416 |
| Differing bits | 19,428 | 1,418 |

Both methods include FP16 destinations and FP32 recasts. The fixed-point total
is 64 × 41 + 16 × (64 + 16 + 32). Incoming activation storage, fixed weights,
and reusable clean scratch are excluded from both retained-record totals.
All 32 FP16 outputs across the two branches agree with the floating reference.

One entire output row was also synthesized and executed as X/CX/CCX gates,
including input conversion, every accumulator update, FP16 rounding, and
FP32 recasting. It uses 422,750 gates, retains 2,736 bits (914 differing), and
has a peak of 4,669 clean scratch bits. Scratch is clean after each operation.
The full inverse restores the inputs and clears all added registers.
The scratch peak is an additional circuit resource, not part of the table's
retained-record count.

## Reproduction and limits

Run from the repository root:

```sh
uv run --locked python scripts/validation/probe_quip_fixed_point.py \
  --output results/runs/ifairy-int8-20260927-v1/quip_fixed_point_tile_probe_v2.json
```

The version-2 JSON is the authoritative probe result. The subsequent full QuIP# comparison
implements this path in the cached inference counter, checks every layer's
integer bounds and outputs, recounts the two complete trajectories, and
compares their generated tokens. See the full-model report linked above.
The tile reductions alone cannot be extrapolated directly to the whole
model or to total physical qubits.

The subsequent full-model runtime is implemented in
`scripts/experiments/quip_fixed_runtime.py`. Its GPU arithmetic audit is saved
in `results/runs/quip-fixed-20260927-v1/quip_fixed_gpu_validation.json`: all
63,488 finite FP16 encodings and 190,469 rounding-boundary values passed,
including subnormals, ties to even, and overflow. The audit also checks both
integer popcount widths, four worst-case 11008-column dots, and the complete
retained-record count against independent Python arithmetic.
