"""Compare integer and floating trajectories without assuming equal outputs."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from scripts.validation.verify_cached_scalar_run import check_quantized


def summary(report):
    groups = {}
    for step in report["steps"]:
        for row in step["records"]:
            group = groups.setdefault(row["kind"], Counter())
            group["calls"] += 1
            group["retained_bits"] += row["retained_ancilla_bits"]
            group["differing_bits"] += row["differing_ancilla_bits"]
    return {
        "retained_bits": report["cumulative_retained_bits"],
        "differing_bits": report["cumulative_differing_bits"],
        "by_kind": {kind: dict(values) for kind, values in groups.items()},
        "generated_text": report["generated_text"],
        "max_native_logit_relative_l2": max(value for step in report["steps"] for value in step["native_logit_relative_l2"]),
        "native_next_token_matches": sum(a == b for step in report["steps"]
                                         for a, b in zip(step["next_ids"], step["native_next_ids"])),
        "native_next_token_comparisons": 2 * len(report["steps"]),
        "max_precision_error_to_bound": max(step["precision"]["max_error_to_bound"] for step in report["steps"]),
    }


def compare(dense, shared, integer):
    assert integer["int8_inplace"] and not integer["phase_shared"]
    if shared is not None:
        assert shared["phase_shared"] and not shared.get("int8_inplace", False)
    for report in (value for value in (dense, shared, integer) if value is not None):
        check_quantized(report, report["max_new_tokens"])
        for key in ("model", "model_revision", "prompt_pair", "initial_ids", "cache_mode",
                    "max_new_tokens", "stop_reason"):
            assert report[key] == integer[key], key
    projection_calls = checked = peak = 0
    suffixes = {"real_real": ("real_weight", 0), "imag_imag": ("imag_weight", 0),
                "real_imag": ("imag_weight", 1), "imag_real": ("real_weight", 1)}
    reference = shared if shared is not None else dense
    for before, after in zip(reference["steps"], integer["steps"]):
        old_rows = {(row["operator"], row["call"]): row for row in before["records"]
                    if (row["kind"] == "phase_shared_dot" if shared is not None else
                        row["kind"] == "scalar_dot" and row["operator"].endswith(("/real_weight", "/imag_weight")))}
        integer_rows = [row for row in after["records"] if row["kind"] == "int8_inplace_dot"]
        assert len(integer_rows) == len(old_rows)
        for row in integer_rows:
            module, component = row["operator"].rsplit("/", 1)
            old_suffix, call = suffixes[component]
            old = old_rows.pop((module + "/" + old_suffix, call))
            fields = ("tokens", "rows", "columns") + (("coefficient_counts",) if shared is not None else ())
            for key in fields:
                assert row[key] == old[key], (row["operator"], key)
            projection_calls += 1
            peak = max(peak, row["clean_scratch_peak_bits"])
        assert not old_rows
        checked += after["integer_reference_checks"]
    result = {"model": integer["model"], "tokens_per_branch": integer["max_new_tokens"],
              "dense": summary(dense), "int8_inplace": summary(integer),
              "aligned_projection_calls": projection_calls, "exact_integer_outputs_checked": checked,
              "integer_clean_scratch_peak_bits": peak,
              "max_legacy_projection_relative_l2": max(step["integer_legacy_max_projection_relative_l2"]
                                                       for step in integer["steps"]),
              "legacy_projection_differing_bits": sum(step["integer_legacy_differing_bits"] for step in integer["steps"])}
    comparison_key = "token_comparison_to_phase_shared" if shared is not None else "token_comparison_to_dense"
    if shared is not None:
        result["phase_shared"] = summary(shared)
    result[comparison_key] = [
        {"matching_positions": sum(a == b for a, b in zip(old, new)), "total_positions": len(new),
         "first_different_position": next((index + 1 for index, (a, b) in enumerate(zip(old, new)) if a != b), None)}
        for old, new in zip(reference["generated_ids"], integer["generated_ids"])
    ]
    result["reductions"] = {}
    for name in (("dense", "phase_shared") if shared is not None else ("dense",)):
        result["reductions"][name] = {
            field: {"factor": result[name][field] / result["int8_inplace"][field],
                    "percent": 100 * (1 - result["int8_inplace"][field] / result[name][field])}
            for field in ("retained_bits", "differing_bits")
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dense", type=Path)
    parser.add_argument("shared", type=Path, nargs="?", help="Optional phase-shared floating reference")
    parser.add_argument("integer", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = (args.dense, args.shared, args.integer)
    reports = []
    for path in paths:
        if path is None:
            reports.append(None)
            continue
        with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as stream:
            reports.append(json.load(stream))
    result = compare(*reports)
    result["input_sha256"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths if path is not None}
    if args.output:
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
