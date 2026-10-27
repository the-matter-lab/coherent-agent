import json
import gzip
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
from scripts.experiments import generation_protocol as protocol


@pytest.mark.parametrize("first", [0, 1])
def test_asymmetric_eos_keeps_other_branch_running(first):
    ids, finished = [[100], [200]], [False, False]
    pair = [7, 8]
    pair[first] = 2
    protocol.advance_branches(ids, finished, [0, 1], pair, {2})
    frozen = list(ids[first])
    lanes = protocol.execution_branches(finished)
    assert lanes == [1 - first, 1 - first]
    protocol.advance_branches(ids, finished, lanes, [9, 9], {2})
    assert ids[first] == frozen
    assert ids[1 - first][-2:] == [pair[1 - first], 9]
    protocol.advance_branches(ids, finished, lanes, [2, 2], {2})
    assert finished == [True, True]
    assert protocol.execution_branches(finished) == []
    assert ids[first] == frozen


def test_existing_report_is_not_overwritten(tmp_path):
    target = protocol.save_report(tmp_path, "run", {"original": True}, "test")
    with pytest.raises(FileExistsError):
        protocol.save_report(tmp_path, "run", {"original": False}, "test")
    assert json.loads(target.read_text()) == {"original": True}


def test_compressed_reports_preserve_values_and_refuse_overwrite(tmp_path):
    report = {"differing_bits": 47_397_843_589_190}
    target = protocol.save_report(tmp_path, "run", report, "test", compress=True)
    with gzip.open(target, "rt") as stream:
        assert json.load(stream) == report
    with pytest.raises(FileExistsError):
        protocol.save_report(tmp_path, "run", {}, "test", compress=True)


def test_shared_prompt_matches_saved_experiments():
    source = json.loads((ROOT / "results/generation/shared_experimentalist_cached_native.json").read_text())
    for model in source.values():
        assert tuple(branch["prompt"] for branch in model["branches"]) == protocol.PROMPTS
    inputs = json.loads((ROOT / "results/paper_inputs.json").read_text())
    for size in ("7b", "27b"):
        report = json.loads((ROOT / inputs["qwen"][size]).read_text())
        assert tuple(report["prompt_pair"]) == protocol.PROMPTS


@pytest.mark.parametrize("size,lengths", [("7b", [24, 23]), ("27b", [66, 64])])
def test_completed_qwen_runs_and_idle_tail(size, lengths):
    from scripts.validation.verify_cached_scalar_run import check_qwen
    inputs = json.loads((ROOT / "results/paper_inputs.json").read_text())
    report = json.loads((ROOT / inputs["qwen"][size]).read_text())
    assert check_qwen(report)["tokens"] == lengths
    assert not any(row["idle_reference"] for row in report["steps"][:min(lengths)])
    assert all(row["idle_reference"] for row in report["steps"][min(lengths):])
