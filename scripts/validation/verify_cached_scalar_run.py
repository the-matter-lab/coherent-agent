"""Audit shared prompts, cached scalar counts, and independent EOS stopping."""

import argparse
from collections import Counter
import json
import gzip
from math import prod
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
from scripts.experiments.generation_protocol import PROMPTS, advance_branches, execution_branches
from scripts.validation.verify_qwen_multistep_report import check_fixed, check_conv, check_operator


def check_qwen(report):
    assert report["cache_mode"] and report["counted"]
    assert tuple(report["prompt_pair"]) == PROMPTS
    assert report["stop_reason"] == "both_eos"
    assert report["branch_finished"] == [True, True]
    ids = [list(branch) for branch in report["initial_ids"]]
    finished = [False, False]
    total = differing = 0
    for index, row in enumerate(report["steps"]):
        assert row["step"] == index
        assert row["query_tokens"] == (report["initial_tokens"] if index == 0 else 1)
        lanes = execution_branches(finished)
        assert lanes and row["execution_branches"] == lanes
        assert row["idle_reference"] == (lanes[0] == lanes[1])
        assert row["branch_token_ids"] == ids
        assert row["context_tokens"] == len(ids[lanes[0]])
        assert row["eos_emitted"] == [token in report["eos_ids"] for token in row["next_ids"]]
        assert len(row["fixed_linear"]) == (197 if "2.5" in report["model"] else 497)
        assert len(row["fixed_conv"]) == (0 if "2.5" in report["model"] else 48)
        for item in row["fixed_linear"]:
            check_fixed(item, head=item["module"] == "lm_head")
        for item in row["fixed_conv"]:
            check_conv(item)
        for kind, field in (("retained", "retained_ancilla_bits"), ("differing", "differing_ancilla_bits")):
            assert row[f"fixed_{kind}_bits"] == sum(item[field] for item in row["fixed_linear"] + row["fixed_conv"])
        aggregate = row["by_operator"]
        if "operator_records" in row:
            expected = {}
            for item in row["operator_records"]:
                check_operator(item)
                counted = expected.setdefault(item["operator"], Counter(calls=0))
                counted["calls"] += 1
                counted.update({key: value for key, value in item.items() if key.endswith("_bits")})
            assert aggregate == dict(expected)
        for label, suffix in (("retained", "_bits"), ("differing", "_differing_bits")):
            assert row[f"other_{label}_bits"] == sum(item.get(kind + suffix, 0) for item in aggregate.values()
                                                      for kind in ("cast", "product", "sum", "output"))
            assert row[label + "_bits"] == row[f"fixed_{label}_bits"] + row[f"other_{label}_bits"]
        assert 0 <= row["differing_bits"] <= row["retained_bits"]
        advance_branches(ids, finished, lanes, row["next_ids"], report["eos_ids"])
        total += row["retained_bits"]
        differing += row["differing_bits"]
    assert finished == [True, True]
    outputs = [branch[len(report["initial_ids"][i]):] for i, branch in enumerate(ids)]
    assert outputs == report["generated_ids"]
    assert [len(branch) for branch in outputs] == report["branch_generated_lengths"]
    assert total == report["cumulative_retained_bits"]
    assert differing == report["cumulative_differing_bits"]
    return {"model": report["model"], "tokens": report["branch_generated_lengths"],
            "retained_bits": total, "differing_bits": differing, "both_eos": True}


def check_quantized(report, expected_tokens=50):
    assert report["cache_mode"] and tuple(report["prompt_pair"]) == PROMPTS
    assert len(report["steps"]) == expected_tokens
    assert all(len(branch) == expected_tokens for branch in report["generated_ids"])
    total = differing = 0
    for index, row in enumerate(report["steps"]):
        assert row["step"] == index
        assert row["query_tokens"] == (len(report["initial_ids"][0]) if index == 0 else 1)
        assert row["next_ids"] == [branch[index] for branch in report["generated_ids"]]
        assert row["precision"]["all_finite"] and row["precision"]["max_error_to_bound"] <= 1.0001
        for item in row["records"]:
            assert 0 <= item["differing_ancilla_bits"] <= item["retained_ancilla_bits"]
            if item["kind"] in ("scalar_dot", "phase_shared_dot"):
                if "tokens" in item:
                    t, n, k = item["tokens"], item["rows"], item["columns"]
                    assert item["cast_bits"] == t * k * 32
                    if item["kind"] == "phase_shared_dot":
                        assert report["phase_shared"]
                        assert len(item["coefficient_counts"]) == 3
                        assert sum(item["coefficient_counts"]) == n * k
                        assert item["scale"] > 0
                        assert item["product_bits"] == item["sign_bits"] == item["zero_bits"] == t * k * 32
                    else:
                        assert item["product_bits"] == t * n * k * 32
                    assert item["sum_bits"] == t * n * (k - 1) * 32
                    assert item["bias_bits"] == (t * n * 32 if item["has_bias"] else 0)
                    assert item["output_bits"] == (0 if item["operator"] == "lm_head" else t * n * 16)
                    fields = ("cast", "product", "sum", "bias", "output")
                    if item["kind"] == "phase_shared_dot":
                        fields += ("sign", "zero")
                else:
                    b, m, n, k = (item[key] for key in ("batch", "rows", "columns", "inner"))
                    assert item["cast_bits"] == (b * (m * k + k * n) * 32 if item["dtype_bits"] == 16 else 0)
                    assert item["product_bits"] == b * m * n * k * 32
                    assert item["sum_bits"] == b * m * n * (k - 1) * 32
                    assert item["output_bits"] == (b * m * n * 16 if item["dtype_bits"] == 16 else 0)
                    fields = ("cast", "product", "sum", "output")
                assert item["retained_ancilla_bits"] == sum(item[kind + "_bits"] for kind in fields)
                assert item["differing_ancilla_bits"] == sum(item[kind + "_differing_bits"] for kind in fields)
                assert all(0 <= item[kind + "_differing_bits"] <= item[kind + "_bits"] for kind in fields)
            elif item["kind"] == "fixed_inplace_dot":
                assert report["fixed_inplace"]
                assert "E8P" in report["model"] and item["operator"].endswith("/E8P")
                t, n, k = (item[key] for key in ("tokens", "rows", "columns"))
                assert item["input_encoding_bits"] == 41 and item["accumulator_bits"] == 64
                assert item["absolute_sum_bound"] == 65504 * 2**24 * 11 * k < 2**63
                assert item["encoding_bits"] == t * k * 41
                assert item["accumulation_bits"] == t * n * 64
                assert item["output_bits"] == t * n * 16
                fields = ("encoding", "accumulation", "output")
                assert item["retained_ancilla_bits"] == sum(item[field + "_bits"] for field in fields)
                assert item["differing_ancilla_bits"] == sum(item[field + "_differing_bits"] for field in fields)
                assert all(0 <= item[field + "_differing_bits"] <= item[field + "_bits"] for field in fields)
            elif item["kind"] == "int8_inplace_dot":
                assert report["int8_inplace"] and not report["phase_shared"]
                t, n, k = (item[key] for key in ("tokens", "rows", "columns"))
                assert item["accumulator_bits"] == 32
                assert item["absolute_sum_bound"] == 128 * k < 2**24
                assert item["retained_ancilla_bits"] == t * n * 32
                assert len(item["coefficient_counts"]) == 3
                assert all(v >= 0 for v in item["coefficient_counts"])
                assert sum(item["coefficient_counts"]) == n * k
                assert item["integer_updates"] == t * sum(item["coefficient_counts"][:2])
                assert item["clean_scratch_peak_bits"] > 0
            else:
                assert item["kind"] in ("scalar_result_macro", "integer_result_macro")
                if item["kind"] == "integer_result_macro":
                    assert report["int8_inplace"] and item["dtype_bits"] == 8
                assert item["retained_ancilla_bits"] == prod(item["shape"]) * item["dtype_bits"]
        assert row["retained_bits"] == sum(item["retained_ancilla_bits"] for item in row["records"])
        assert row["differing_bits"] == sum(item["differing_ancilla_bits"] for item in row["records"])
        if report.get("phase_shared"):
            phase_rows = [item for item in row["records"] if item["kind"] == "phase_shared_dot"]
            assert phase_rows
            assert row["phase_reference_checks"] == 2 * sum(item["tokens"] * item["rows"] for item in phase_rows)
        if report.get("int8_inplace") or report.get("fixed_inplace"):
            expected_kind = "fixed_inplace_dot" if report.get("fixed_inplace") else "int8_inplace_dot"
            integer_rows = [item for item in row["records"] if item["kind"] == expected_kind]
            assert integer_rows
            assert row["integer_reference_checks"] == 2 * sum(item["tokens"] * item["rows"] for item in integer_rows)
        total += row["retained_bits"]
        differing += row["differing_bits"]
    assert total == report["cumulative_retained_bits"]
    assert differing == report["cumulative_differing_bits"]
    return {"model": report["model"], "tokens": expected_tokens,
            "retained_bits": total, "differing_bits": differing}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--tokens", type=int, default=50)
    args = parser.parse_args()
    for path in args.reports:
        with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as stream:
            report = json.load(stream)
        result = check_qwen(report) if "Qwen/" in report["model"] else check_quantized(report, args.tokens)
        print(json.dumps(result))


if __name__ == "__main__":
    main()
