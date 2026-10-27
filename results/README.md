# Saved results

`paper_inputs.json` selects the five current scalar-inference reports and their
implementation comparisons. `run_manifest.json` records byte sizes and SHA-256
hashes of all distributed result artifacts, including the small-circuit checks
in `output/qasm/`. Hashes certify preservation, not scientific correctness.
Embedded source hashes describe the original runs and remain unchanged.

| Directory | Retained scope |
| --- | --- |
| `runs/` | Current cached scalar runs, floating references, implementation comparisons, and gate audits |
| `qwen/` | Native cached-generation references for the selected Qwen runs |
| `quip/` | Captured E8P model tile used by the fixed-point gate probe |
| `generation/` | Native iFairy/QuIP# outputs and decoded 50-token excerpts |
| `runs/qwen7b-score-precision-20261026/` | Qwen 7B BF16-attention-score diagnostic (prefill only) |

The Qwen branches continue independently to EOS: 24/23 tokens for 7B and 66/64
for 27B. Their differing scalar-history totals are 6,396,968,604,737 and
47,397,843,589,190 bits. iFairy and QuIP# use the optimized integer results.
The dense floating references remain for the appendix comparisons. The iFairy
700M phase-sharing run is kept because the 700M INT8 comparison uses it.
The Qwen 7B score-precision run (`scripts/experiments/probe_qwen7b_score_precision_modal.py`,
`::main` then `::scores`) tests whether BF16 rounding of eager attention scores
explains the prefill native-vs-compiled logit gap. Its source hashes describe the
script under its earlier name as run by `::scores`. Between the two runs, the
`::scores` code was appended to the end of the file; the code that `::main`
runs was not changed.

These are scalar-register ledgers with finite-instance gate checks. Nonlinear result
macros are listed separately; full checkpoint circuits are not emitted.
Large reports use lossless JSON gzip compression.

Run `make verify` to check artifact hashes and the selected scalar results.
With an independent manuscript checkout at `paper/`, `make verify-paper` also
checks its generated data. `make paper-data` regenerates the tables, numerical
macros, and prompt/output appendix there. Some embedded source hashes predate
import-only refactoring of the corresponding files and therefore no longer match
the current sources.
