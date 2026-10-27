"""Verify phase sharing changed only product representation on a cached run."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from scripts.validation.verify_cached_scalar_run import check_quantized


def compare(baseline, shared):
    assert shared["phase_shared"] and not baseline.get("phase_shared", False)
    for key in ("model", "model_revision", "initial_ids", "generated_ids", "generated_text",
                "prompt_pair", "cache_mode", "max_new_tokens", "stop_reason"):
        assert baseline[key] == shared[key], key
    for report in (baseline, shared):
        check_quantized(report, expected_tokens=report["max_new_tokens"])
    unchanged = phase_calls = old_bits = new_bits = old_diff = new_diff = 0
    for old_step, new_step in zip(baseline["steps"], shared["steps"]):
        assert len(old_step["records"]) == len(new_step["records"])
        for old, new in zip(old_step["records"], new_step["records"]):
            if new["kind"] != "phase_shared_dot":
                assert old == new, old["operator"]
                unchanged += 1
                continue
            assert old["kind"] == "scalar_dot"
            assert old["operator"].endswith(("/real_weight", "/imag_weight"))
            phase_calls += 1
            for key in ("operator", "call", "tokens", "rows", "columns", "has_bias"):
                assert old[key] == new[key], (old["operator"], key)
            for component in ("cast", "sum", "bias", "output"):
                for suffix in ("_bits", "_differing_bits"):
                    assert old[component + suffix] == new[component + suffix], (old["operator"], component)
            old_bits += old["product_bits"]
            new_bits += sum(new[kind + "_bits"] for kind in ("product", "sign", "zero"))
            old_diff += old["product_differing_bits"]
            new_diff += sum(new[kind + "_differing_bits"] for kind in ("product", "sign", "zero"))
    assert phase_calls
    result = {"model": shared["model"], "tokens_per_branch": shared["max_new_tokens"],
              "identical_generated_tokens": True, "identical_preserved_histories": True,
              "phase_projection_calls": phase_calls, "unchanged_records": unchanged,
              "bitwise_checked_projection_outputs": sum(step["phase_reference_checks"] for step in shared["steps"]),
              "old_phase_product_bits": old_bits, "shared_bank_bits": new_bits,
              "old_phase_product_differing_bits": old_diff, "shared_bank_differing_bits": new_diff}
    for field, reduction in (("retained", old_bits - new_bits), ("differing", old_diff - new_diff)):
        key = "cumulative_" + field + "_bits"
        assert baseline[key] - shared[key] == reduction
        result[field] = {"baseline": baseline[key], "phase_shared": shared[key],
                         "reduction_percent": 100 * reduction / baseline[key]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("shared", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    reports = []
    for path in (args.baseline, args.shared):
        with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as stream:
            reports.append(json.load(stream))
    result = compare(*reports)
    result["input_sha256"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in (args.baseline, args.shared)}
    if args.output:
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
