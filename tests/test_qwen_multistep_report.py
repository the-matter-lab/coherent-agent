"""Reject corrupt scalar ledgers in the selected, naturally stopped Qwen runs."""

import json
from pathlib import Path

import pytest

from scripts.validation.verify_cached_scalar_run import check_qwen

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def report():
    inputs = json.loads((ROOT / "results/paper_inputs.json").read_text())
    return json.loads((ROOT / inputs["qwen"]["7b"]).read_text())


def test_rejects_incorrect_total(report):
    report["cumulative_differing_bits"] += 1
    with pytest.raises(AssertionError):
        check_qwen(report)


def test_missing_projection_rejected(report):
    report["steps"][0]["fixed_linear"].pop()
    with pytest.raises(AssertionError):
        check_qwen(report)


def test_bad_per_event_bit_count_rejected(report):
    row = next(row for row in report["steps"][0]["operator_records"]
               if row["operator"] in ("aten::matmul", "aten::bmm"))
    row["product_bits"] += 32
    with pytest.raises(AssertionError):
        check_qwen(report)


def test_premature_stop_rejected(report):
    report["steps"].pop()
    with pytest.raises(AssertionError):
        check_qwen(report)
