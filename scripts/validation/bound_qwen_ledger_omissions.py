"""Bound the Qwen ledger terms that the counting conventions omit.

Product-sum dots (``aten::mul`` immediately followed by ``aten::sum``) keep
their products and final sum but no partial sums. Prefill records are exact;
decode steps keep only per-operator totals, so their omitted partial sums are
bounded by all product outputs. Rotary cosine/sine tables are bounded from the
prefill frequency product. Every omitted bit may differ between the branches.

Usage:
    uv run --locked python -m scripts.validation.bound_qwen_ledger_omissions
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORTS = {
    "7b": "results/runs/cached-scalar-20260925/qwen_7b_experimentalist_cached_multistep.json",
    "27b": "results/runs/cached-scalar-20260925/qwen_27b_experimentalist_cached_multistep.json",
}


def bounds(report):
    retained = report["cumulative_retained_bits"]
    differing = report["cumulative_differing_bits"]
    first, *decode = report["steps"]
    records = first["operator_records"]
    prefill = 0
    for previous, record in zip(records, records[1:]):
        if (record["operator"] != "aten::sum" or previous["operator"] != "aten::mul"
                or previous["dtype_bits"] != record["dtype_bits"]
                or previous["output_bits"] % record["output_bits"]):
            continue
        length = previous["output_bits"] // record["output_bits"]
        if length >= 2:
            prefill += record["output_bits"] * (length - 2)
    decode_bound = sum(step["by_operator"].get("aten::mul", {}).get("output_bits", 0)
                       for step in decode)
    frequencies = next(record for record in records
                       if record["operator"] == "aten::matmul" and record.get("inner") == 1)
    numel = frequencies["product_bits"] // frequencies["dtype_bits"]
    rotary = 2 * 2 * numel * 32 * (1 + len(decode) / first["query_tokens"])
    omitted = prefill + decode_bound
    return {
        "prefill_partial_sums_percent": 100 * prefill / retained,
        "partial_sums_retained_bound_percent": 100 * omitted / retained,
        "partial_sums_differing_bound_percent": 100 * omitted / differing,
        "rotary_retained_bound_percent": 100 * rotary / retained,
    }


def main():
    for name, path in REPORTS.items():
        report = json.loads((ROOT / path).read_text())
        print(name, json.dumps(bounds(report), indent=2))


if __name__ == "__main__":
    main()
