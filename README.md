# Coherent agent

Code and run records for the paper:

> **Thinking Needs Forgetting: A Quantum Language Model Cannot Afford To**
> Zijian Zhang, Varinia Bernales, and Alán Aspuru-Guzik
> [arXiv:2612.03170](https://arxiv.org/abs/2612.03170) [quant-ph] (2026)

The paper represents language-model inference as a reversible
quantum computation and counts the arithmetic ancilla qubits whose records
differ between the two measurement branches.

This repository contains the reversible arithmetic compiler, the ledgers that
count retained and differing ancilla qubits for Qwen2.5-7B-Instruct,
Qwen3.8-27B, iFairy 700M/1.3B, and QuIP# Llama-2-7B, and the scripts that
regenerate every number, table, and figure in the paper from the saved runs.

## Quick check (no GPU)

```sh
uv sync --locked
make check
```

`make check` runs the offline test suite and verifies the saved run records
against their SHA-256 manifest and the selected results (about one minute on a
laptop). It does not launch any remote jobs.

## Where the paper's numbers come from

| Paper item | Source |
| --- | --- |
| Table I counts, Fig. 2, storage estimate | `results/paper_inputs.json` selects the runs; `scripts/paper/build_cached_result_table.py`, `scripts/paper/plot_qwen_step_bits_v2.py` |
| Table II numerical deviations | the selected reports and comparisons, via `scripts/paper/build_cached_result_table.py` |
| Fig. 1 | `scripts/paper/export_wigner_figure.py` |
| Integer-implementation comparisons, Table III | `results/runs/*/comparison.json`, `scripts/validation/compare_ifairy_int8_run.py`, `scripts/validation/compare_quip_fixed_run.py` |
| Bounds on omitted Qwen ledger terms | `scripts/validation/bound_qwen_ledger_omissions.py` |
| Qwen 7B attention-score diagnostic | `results/runs/qwen7b-score-precision-20261026/`, `scripts/experiments/probe_qwen7b_score_precision_modal.py` |
| Gate-level operator checks | `src/qllm_compiler/compiler/`, `tests/` |
| End-to-end OpenQASM check of the small transformer | `scripts/qasm/compile_nanogpt_qasm.py`, `scripts/qasm/qasm_bit_verify.cpp`, `output/qasm/tiny_T2.*` ([details](docs/openqasm.md)) |
| Prompts and decoded outputs (appendix) | `scripts/paper/build_prompt_output_appendix.py`, `results/generation/`, `results/qwen/` |

`make paper-data` regenerates the manuscript tables and numerical macros into
an optional manuscript checkout at `paper/`; `make verify-paper` checks them.

## Repository layout

| Directory | Contents |
| --- | --- |
| `src/qllm_compiler/` | Reversible integer and floating-point arithmetic, Boolean gates, and OpenQASM backends |
| `scripts/experiments/` | Model runs on [Modal](https://modal.com) GPUs |
| `scripts/validation/` | Offline checks of saved reports and implementation comparisons |
| `scripts/paper/` | Paper tables, figures, and appendix generation |
| `scripts/qasm/` | Circuit compilation and the streaming gate-level verifier |
| `results/` | Saved run records ([index](results/README.md)) |
| `output/qasm/` | Small-circuit manifest and verification report |
| `docs/` | Notes on the cached scalar runs and the integer implementations |
| `tests/` | Offline tests |

## Rerunning the model experiments

The full-model runs use Modal GPU workers with model-specific images and
pinned model revisions; they need a Modal account and Hugging Face access to
the pinned checkpoints. The commands for each run are given in
[cached scalar experiments](docs/cached_scalar_experiments.md),
[iFairy INT8](docs/ifairy_int8_inplace.md), and
[QuIP# fixed point](docs/quip_fixed_point_inference.md). New runs are written
under `results/runs/<run id>/` and can be checked with
`scripts/validation/verify_cached_scalar_run.py`.

Saved reports keep their original run paths and source hashes. Some source
hashes predate import-only refactoring of the corresponding files.

## License

MIT; see [LICENSE](LICENSE). Model weights are not distributed and remain under
their own licenses.
