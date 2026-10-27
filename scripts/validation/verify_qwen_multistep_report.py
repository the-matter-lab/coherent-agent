"""Independently audit paired Qwen generation ledgers and stopping traces."""

import json
from collections import Counter
from math import prod
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "7b": ("Qwen/Qwen2.5-7B-Instruct", 37, 197, 0),
    "27b": ("Qwen/Qwen3.8-27B", 20, 497, 48),
}


def check_fields(row, fields):
    for field in fields:
        assert 0 <= row[field + "_differing_bits"] <= row[field + "_bits"]


def check_fixed(row, *, head=False):
    tokens, columns, rows = (row[key] for key in ("tokens", "columns", "rows"))
    assert min(tokens, columns, rows) > 0
    assert row["cast_bits"] == tokens * columns * 32
    assert row["product_bits"] == tokens * rows * columns * 32
    assert row["sum_bits"] == tokens * rows * (columns - 1) * 32
    assert row["bias_bits"] == (tokens * rows * 32 if row["has_bias"] else 0)
    assert row["module_output_bits"] == (0 if head else tokens * rows * 16)
    fields = ("cast", "product", "sum", "bias", "module_output")
    check_fields(row, fields)
    assert row["retained_ancilla_bits"] == sum(row[field + "_bits"] for field in fields)
    assert row["differing_ancilla_bits"] == sum(
        row[field + "_differing_bits"] for field in fields
    )


def check_conv(row):
    tokens, channels, width = (row[key] for key in
                               ("tokens", "channels", "kernel_width"))
    assert min(tokens, channels, width) > 0
    assert row["cast_bits"] == tokens * channels * 32
    assert row["product_bits"] == tokens * channels * width * 32
    assert row["sum_bits"] == tokens * channels * (width - 1) * 32
    assert row["preactivation_bits"] == tokens * channels * 16
    fields = ("cast", "product", "sum", "preactivation")
    check_fields(row, fields)
    assert row["retained_ancilla_bits"] == sum(row[field + "_bits"] for field in fields)
    assert row["differing_ancilla_bits"] == sum(
        row[field + "_differing_bits"] for field in fields
    )


def check_operator(row):
    if row["operator"] in ("aten::matmul", "aten::bmm"):
        batch, rows, columns, inner = (row[key] for key in
                                       ("batch", "rows", "columns", "inner"))
        width = row["dtype_bits"]
        assert min(batch, rows, columns, inner) > 0 and width in (16, 32)
        assert row["cast_bits"] == (
            (batch * rows * inner + batch * inner * columns) * 32 if width == 16 else 0
        )
        assert row["product_bits"] == batch * rows * columns * inner * 32
        assert row["sum_bits"] == batch * rows * columns * (inner - 1) * 32
        assert row["output_bits"] == (batch * rows * columns * 16 if width == 16 else 0)
        check_fields(row, ("cast", "product", "sum", "output"))
    else:
        assert row["kind"] in ("cast", "macro")
        assert row["dtype_bits"] in (16, 32)
        assert row["output_bits"] == prod(row["shape"]) * row["dtype_bits"]
        check_fields(row, ("output",))


def check_report(report, model_size):
    name, prompt_tokens, n_linear, n_conv = MODELS[model_size]
    assert report["model"] == name
    assert report["initial_tokens"] == prompt_tokens
    assert report["generation_mode"] == "greedy full-context recomputation; use_cache=False"
    assert report["counted"] is True
    assert report["stop_reason"] == "both_eos"
    assert len(report["initial_ids"]) == 2
    assert all(len(ids) == prompt_tokens for ids in report["initial_ids"])
    assert len(report["steps"]) == 6
    cumulative_retained = cumulative_differing = 0
    for number, step in enumerate(report["steps"]):
        assert step["step"] == number
        assert step["context_tokens"] == prompt_tokens + number
        assert step["branch_token_ids"] == [
            report["initial_ids"][branch] + report["generated_ids"][branch][:number]
            for branch in range(2)
        ]
        assert step["next_ids"] == step["native_next_ids"]
        assert step["next_ids"] == [report["generated_ids"][branch][number]
                                    for branch in range(2)]
        assert step["eos_emitted"] == [number == 5] * 2
        assert all(token in report["eos_ids"] for token in step["next_ids"]) == (number == 5)
        assert len(step["fixed_linear"]) == n_linear
        assert len(step["fixed_conv"]) == n_conv
        assert len({row["module"] for row in step["fixed_linear"]}) == n_linear
        assert len({row["module"] for row in step["fixed_conv"]}) == n_conv
        assert step["prefix_reused_modules"]["linear"] <= n_linear - 1
        assert step["prefix_reused_modules"]["conv"] <= n_conv
        for row in step["fixed_linear"]:
            assert row["tokens"] == (1 if row["module"] == "lm_head" else prompt_tokens + number)
            check_fixed(row, head=row["module"] == "lm_head")
        for row in step["fixed_conv"]:
            assert row["tokens"] == prompt_tokens + number
            check_conv(row)
        fixed = step["fixed_linear"] + step["fixed_conv"]
        assert step["fixed_retained_bits"] == sum(row["retained_ancilla_bits"] for row in fixed)
        assert step["fixed_differing_bits"] == sum(row["differing_ancilla_bits"] for row in fixed)
        aggregates = {}
        totals = Counter()
        for row in step["operator_records"]:
            check_operator(row)
            aggregate = aggregates.setdefault(row["operator"], Counter())
            aggregate["calls"] += 1
            for field, value in row.items():
                if field.endswith("_bits"):
                    aggregate[field] += value
                    totals[field] += value
        assert step["event_count"] == len(step["operator_records"])
        assert step["by_operator"] == {key: dict(value) for key, value in aggregates.items()}
        assert step["other_retained_bits"] == sum(totals[field] for field in
                                                   ("cast_bits", "product_bits", "sum_bits", "output_bits"))
        assert step["other_differing_bits"] == sum(totals[field] for field in
                                                    ("cast_differing_bits", "product_differing_bits",
                                                     "sum_differing_bits", "output_differing_bits"))
        assert step["retained_bits"] == step["fixed_retained_bits"] + step["other_retained_bits"]
        assert step["differing_bits"] == step["fixed_differing_bits"] + step["other_differing_bits"]
        assert 0 < step["differing_bits"] <= step["retained_bits"]
        cumulative_retained += step["retained_bits"]
        cumulative_differing += step["differing_bits"]
    assert report["cumulative_retained_bits"] == cumulative_retained
    assert report["cumulative_differing_bits"] == cumulative_differing
    return {"steps": len(report["steps"]), "retained_bits": cumulative_retained,
            "differing_bits": cumulative_differing}


def check_experimentalist_report(report, model_size, native_probe, preview):
    name, _, n_linear, n_conv = MODELS[model_size]
    branches = native_probe[model_size]["pairs"]["experimentalist_chat"]["branches"]
    assert report["model"] == name
    assert report["prompt_style"] == "experimentalist"
    assert report["prompt_pair"] == [branch["prompt"] for branch in branches]
    assert report["initial_ids"] == [branch["prompt_ids"] for branch in branches]
    assert report["compact"] is True and report["counted"] is True
    assert report["stop_reason"] in ("asymmetric_eos", "both_eos")
    assert report["stop_reason"] == preview["stop_reason"]
    assert report["generated_ids"] == preview["generated_ids"]
    assert report["generated_text"] == preview["generated_text"]
    assert len(report["steps"]) == len(preview["steps"])
    assert len(report["steps"]) < report["max_new_tokens"]
    assert all(branch["eos_step"] is not None for branch in branches)
    retained = differing = 0
    mismatches = 0
    for index, step in enumerate(report["steps"]):
        assert step["step"] == index
        assert step["context_tokens"] == report["initial_tokens"] + index
        assert step["branch_token_ids"] == [
            report["initial_ids"][branch] + report["generated_ids"][branch][:index]
            for branch in range(2)
        ]
        assert step["next_ids"] == [report["generated_ids"][branch][index]
                                    for branch in range(2)]
        assert step["next_ids"] == preview["steps"][index]["next_ids"]
        assert step["native_next_ids"] == preview["steps"][index]["native_next_ids"]
        assert step["eos_emitted"] == [token in report["eos_ids"] for token in step["next_ids"]]
        assert any(step["eos_emitted"]) == (index == len(report["steps"]) - 1)
        mismatches += sum(left != right for left, right in
                          zip(step["next_ids"], step["native_next_ids"]))
        assert len(step["fixed_linear"]) == n_linear
        assert len(step["fixed_conv"]) == n_conv
        for row in step["fixed_linear"]:
            assert row["tokens"] == (1 if row["module"] == "lm_head" else step["context_tokens"])
            check_fixed(row, head=row["module"] == "lm_head")
        for row in step["fixed_conv"]:
            assert row["tokens"] == step["context_tokens"]
            check_conv(row)
        fixed = step["fixed_linear"] + step["fixed_conv"]
        assert step["fixed_retained_bits"] == sum(row["retained_ancilla_bits"] for row in fixed)
        assert step["fixed_differing_bits"] == sum(row["differing_ancilla_bits"] for row in fixed)
        by_operator = step["by_operator"]
        assert step["event_count"] == sum(row["calls"] for row in by_operator.values())
        for field, total_field in (("", "other_retained_bits"), ("_differing", "other_differing_bits")):
            expected = sum(row.get(kind + field + "_bits", 0)
                           for row in by_operator.values()
                           for kind in ("cast", "product", "sum", "output"))
            assert step[total_field] == expected
        if index == 0:
            aggregates = {}
            for row in step["operator_records"]:
                check_operator(row)
                aggregate = aggregates.setdefault(row["operator"], Counter())
                aggregate["calls"] += 1
                for field, value in row.items():
                    if field.endswith("_bits"):
                        aggregate[field] += value
            assert by_operator == {key: dict(value) for key, value in aggregates.items()}
            assert step["event_count"] == len(step["operator_records"])
        else:
            assert "operator_records" not in step
        assert step["retained_bits"] == step["fixed_retained_bits"] + step["other_retained_bits"]
        assert step["differing_bits"] == step["fixed_differing_bits"] + step["other_differing_bits"]
        assert 0 < step["differing_bits"] <= step["retained_bits"]
        retained += step["retained_bits"]
        differing += step["differing_bits"]
    assert report["cumulative_retained_bits"] == retained
    assert report["cumulative_differing_bits"] == differing
    final_eos = report["steps"][-1]["eos_emitted"]
    assert report["stop_reason"] == ("both_eos" if all(final_eos) else "asymmetric_eos")
    return {"paired_steps": len(report["steps"]), "retained_bits": retained,
            "differing_bits": differing, "next_token_mismatches": mismatches}


def check_cached_report(report, model_size, native_probe, preview):
    name, _, n_linear, n_conv = MODELS[model_size]
    branches = native_probe["branches"]
    assert report["model"] == native_probe["model"] == name
    assert report["cache_mode"] is True and report["counted"] is True
    assert report["generation_mode"] == "greedy prefill followed by cached single-token decode; use_cache=True"
    assert report["prompt_style"] == "experimentalist"
    assert report["prompt_pair"] == [branch["prompt"] for branch in branches]
    assert report["initial_ids"] == [branch["prompt_ids"] for branch in branches]
    assert report["stop_reason"] == preview["stop_reason"]
    assert report["generated_ids"] == preview["generated_ids"]
    assert report["generated_text"] == preview["generated_text"]
    assert len(report["steps"]) == len(preview["steps"])
    assert 1 < len(report["steps"]) <= report["max_new_tokens"]
    retained = differing = mismatches = 0
    for index, step in enumerate(report["steps"]):
        query_tokens = report["initial_tokens"] if index == 0 else 1
        assert step["step"] == index
        assert step["query_tokens"] == preview["steps"][index]["query_tokens"] == query_tokens
        assert step["context_tokens"] == report["initial_tokens"] + index
        assert step["branch_token_ids"] == [
            report["initial_ids"][branch] + report["generated_ids"][branch][:index]
            for branch in range(2)
        ]
        assert step["next_ids"] == preview["steps"][index]["next_ids"]
        assert step["native_next_ids"] == preview["steps"][index]["native_next_ids"]
        assert step["eos_emitted"] == [token in report["eos_ids"] for token in step["next_ids"]]
        mismatches += sum(a != b for a, b in zip(step["next_ids"], step["native_next_ids"]))
        assert len(step["fixed_linear"]) == n_linear
        assert len(step["fixed_conv"]) == n_conv
        for row in step["fixed_linear"]:
            assert row["tokens"] == (1 if row["module"] == "lm_head" else query_tokens)
            check_fixed(row, head=row["module"] == "lm_head")
        for row in step["fixed_conv"]:
            assert row["tokens"] == query_tokens
            check_conv(row)
        fixed = step["fixed_linear"] + step["fixed_conv"]
        assert step["fixed_retained_bits"] == sum(row["retained_ancilla_bits"] for row in fixed)
        assert step["fixed_differing_bits"] == sum(row["differing_ancilla_bits"] for row in fixed)
        by_operator = step["by_operator"]
        assert step["event_count"] == sum(row["calls"] for row in by_operator.values())
        assert step["other_retained_bits"] == sum(
            row.get(kind + "_bits", 0) for row in by_operator.values()
            for kind in ("cast", "product", "sum", "output")
        )
        assert step["other_differing_bits"] == sum(
            row.get(kind + "_differing_bits", 0) for row in by_operator.values()
            for kind in ("cast", "product", "sum", "output")
        )
        if index == 0:
            aggregates = {}
            for row in step["operator_records"]:
                check_operator(row)
                aggregate = aggregates.setdefault(row["operator"], Counter())
                aggregate["calls"] += 1
                for field, value in row.items():
                    if field.endswith("_bits"):
                        aggregate[field] += value
            assert by_operator == {key: dict(value) for key, value in aggregates.items()}
        else:
            assert "operator_records" not in step
        assert step["retained_bits"] == step["fixed_retained_bits"] + step["other_retained_bits"]
        assert step["differing_bits"] == step["fixed_differing_bits"] + step["other_differing_bits"]
        assert 0 < step["differing_bits"] <= step["retained_bits"]
        retained += step["retained_bits"]
        differing += step["differing_bits"]
    assert report["cumulative_retained_bits"] == retained
    assert report["cumulative_differing_bits"] == differing
    if report["stop_reason"] != "max_new_tokens":
        final_eos = report["steps"][-1]["eos_emitted"]
        assert report["stop_reason"] == ("both_eos" if all(final_eos) else "asymmetric_eos")
        assert not any(any(step["eos_emitted"]) for step in report["steps"][:-1])
    return {"paired_steps": len(report["steps"]), "retained_bits": retained,
            "differing_bits": differing, "next_token_mismatches": mismatches}


if __name__ == "__main__":
    # The superseded six-step reports are no longer distributed.
    from scripts.validation.verify_cached_scalar_run import check_qwen

    inputs = json.loads((ROOT / "results/paper_inputs.json").read_text())
    print(json.dumps({size: check_qwen(json.loads((ROOT / path).read_text()))
                      for size, path in inputs["qwen"].items()}, indent=2))
