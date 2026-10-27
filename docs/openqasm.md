# OpenQASM export and classical gate-level verification

The compiler emits actual OpenQASM 3 containing only standard `x`, `cx`, and
`ccx` gates. There are no opaque arithmetic operations, measurements, resets,
or floating-point runtime instructions. Fixed weights and lookup tables are
compiled into the gates. The input is a quantum token register, so a circuit
works for every valid prompt of the selected length, including superpositions.
Compilation never substitutes the prompt being tested into the circuit.

`--workers N` compiles independent scalar outputs in bounded parallel batches
and assembles them in their original order, with one shared scratch layout.
Compressed chunks are concatenated as standard gzip members.

## Reproduce

Use `uv` from the repository root. The verifier is compiled automatically with
a C++17 compiler and zlib. The model is a small deterministic fixed-point
fixture that runs a complete LLM forward program, including normalization, causal attention,
GELU, residuals, final logits, and argmax.

```sh
uv run --locked python scripts/qasm/compile_nanogpt_qasm.py
uv run --locked pytest -q tests/test_qasm_pipeline.py
```

`--through` deliberately exports only the prefix ending at that named register.
Omitting it exports the complete inference. `--gzip` stores losslessly compressed
standard OpenQASM text, with no change to the gate semantics.

Each circuit has adjacent JSON manifests and verification reports. The manifest
contains the circuit hash, model fingerprint, configuration, every named
ancilla allocation, actual elementary-gate counts, exact scratch peak, and
compilation scope. The verification report binds its results to the circuit
and verifier hashes. `--verify-only` repeats execution of an existing artifact
and rejects a different model or a changed QASM file.

## Circuit construction

`forward_program(..., capture_ir=True)` captures each operation's type, input
registers, output shape and width, and constants. Tensor slices and head
concatenation preserve wire identities and allocate no new qubits. The NumPy
execution path and the shape counter use exactly the same program as before.

For each scalar output, Boolean arithmetic computes the function on temporary
wires, XORs the result into the dedicated output ancillas, and reverses the
temporary computation. The scratch pool is reused for the next scalar. All
named outputs stay available until the full inverse is applied. Consequently,
the existing named-ancilla ledger is preserved; additional gate-level scratch
is counted separately. This is a concrete construction, not a minimum-qubit
claim.

The final state has the form `|x>|a(x)>|0>_scratch`. Clean scratch contributes
to the peak qubit requirement, but contributes no branch difference or overlap
suppression at an inference boundary. The ancillas holding intermediate values
are exactly the named registers of the ledger.

The Boolean arithmetic implements two's-complement 64-bit wraparound, signed
floor division, rounding bias, saturation, unsigned integer square root,
signed comparisons, sums, matrix products, fixed table lookup, and first-index
argmax tie breaking. GELU and exp lookup circuits reuse a Boolean template
during compilation; the exported artifact still contains every elementary gate.
Tables are fixed by the same model quantization code used for classical checks.

The circuit has a defined extension outside valid inference inputs:
out-of-vocabulary addresses give zero token embeddings, division by zero gives
zero, integer square root interprets its word as unsigned, and signed division
overflow wraps. Valid model inference uses in-vocabulary tokens, positive
denominators and nonnegative square-root inputs. These extensions make each
Boolean function total and each XOR embedding unitary on the complete register
space. The tiny fixture has a power-of-two vocabulary, so its exhaustive prompt
test covers the whole input register space.

## Verification of the exported file

`qasm_bit_verify.cpp` independently reads the serialized QASM, including gzip
files. Its parser accepts the compiler's explicit flat subset and rejects
unsupported statements, bad arities, extra text, repeated gate operands,
out-of-range wires, and invalid/missing checkpoint metadata. A test also reads
an actual exported embedding circuit with the reference `openqasm3` parser.
The reference parser is not used to construct a giant in-memory AST of the
full-size circuit; the native verifier checks every line while streaming.

Each `uint64_t` holds up to 64 independent input cases, one bit per case.
`x` XORs the active-lane mask, `cx` XORs the control word into the target,
and `ccx` XORs the AND of its two control words. These are bit operations,
not complex amplitudes. Memory for the computational state is linear in the
number of qubits; a temporary disk tape permits reverse execution of the
actual parsed gates without keeping the whole circuit in RAM.
The tape uses 16 bytes per gate and the verifier supports up to `2^32 - 1`
qubits. It checks the original indices before conversion to its compact format.

At every named-register boundary, the verifier checks:

1. Every output bit matches the existing NumPy integer execution.
2. All reusable scratch is zero.
3. The input token register is unchanged.

It then checks all persistent results together, applies the parsed gates in
reverse order, and checks that the input is restored and every ancilla is zero.
The forward comparison is essential: an incorrect circuit could still cancel
against its own inverse. Tests deliberately introduce a wrong output, dirty
scratch, wire aliasing, an invalid index, a phase gate, and a measurement to
check that the verifier fails.

The gate body accepts an externally prepared prompt. In a standalone QASM run,
insert the desired input preparation after the qubit declaration and before
the inference gates; the verifier supplies the equivalent initial basis bits.
Ancillas and scratch begin at zero.

## What correctness means here

`X`, `CX`, and the standard exact `CCX` are phase-free basis permutations.
Correctness on every computational-basis input therefore implies correctness
on every coherent superposition by linearity, for initially clean ancillas.
The small two-token test covers all 16 basis states of its input register.
Arithmetic unit tests exhaust small word domains, including negative operands,
division boundaries, saturation, lookup padding, and nonzero XOR targets.
A further full-inference integration test covers two layers and two attention
heads. For input spaces larger than 256 sequences, the CLI checks 32 seeded
prompts and labels that coverage as sampled. The argument by linearity uses
the exact phase-free gate set; relative-phase gate substitutions change this
verification contract.

## Executed results

Here `T` is the input context length; each circuit ends with the next-token
argmax. The small fixture is untrained and exercises the complete forward
program with two input tokens. Its OpenQASM text is byte-identical under serial
and parallel compilation (SHA-256
`1c2f4b0db349ce9f2ea26b05c5c07d5d400ea2cde6ad1c9e1aca7fe636c3ee09`).

| Export | Valid inputs checked | Inference ancillas | Reusable scratch peak | Total qubits including input | Elementary gates |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full small fixture, T = 2 | 16 / 16 | 23,451 | 49,531 | 72,986 | 3,736,503 |

The [small-circuit manifest](../output/qasm/tiny_T2.manifest.json) provides the
complete allocation, and its [verification report](../output/qasm/tiny_T2.verification.json)
checks every intermediate value, clean scratch, and the full inverse.
