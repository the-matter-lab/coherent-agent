"""The Appendix A bounds on omitted Qwen ledger terms follow from the reports."""

import json

from scripts.validation.bound_qwen_ledger_omissions import REPORTS, ROOT, bounds


def load(name):
    return bounds(json.loads((ROOT / REPORTS[name]).read_text()))


def test_paper_bounds_on_omitted_terms():
    small, large = load("7b"), load("27b")
    assert small["prefill_partial_sums_percent"] == 0
    assert round(large["partial_sums_retained_bound_percent"], 2) <= 0.21
    assert round(large["partial_sums_differing_bound_percent"], 1) <= 0.8
    assert max(small["rotary_retained_bound_percent"],
               large["rotary_retained_bound_percent"]) < 1e-5
