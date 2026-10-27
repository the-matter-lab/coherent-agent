"""Cross-check the paper, its table, and figure against the selected runs."""

import math
import re

import pytest

from scripts.paper import build_cached_result_table as table
from scripts.paper.plot_qwen_step_bits import load_series


def manuscript_text():
    paper = table.ROOT / "paper"
    if not (paper / "main.tex").exists():
        pytest.skip("optional independent manuscript checkout is absent")
    text = (paper / "main.tex").read_text()
    for name in ("appendix_compiler.tex", "appendix_coherence_necessity.tex"):
        text = text.replace(r"\input{" + name + "}", (paper / name).read_text())
    return text


@pytest.fixture(scope="module")
def generated():
    return table.artifacts()


@pytest.fixture(scope="module")
def numbers(generated):
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}",
                           generated[table.VALUES_OUTPUT]))


def test_generated_numbers_match_all_five_reports(generated, numbers):
    expected = {
        "QwenSeven": ("24/23", r"3.43\times10^{13}", r"6.40\times10^{12}"),
        "QwenTwentySeven": ("66/64", r"1.70\times10^{14}", r"4.74\times10^{13}"),
        "IFairySmall": ("50/50", r"3.84\times10^{11}", r"1.03\times10^{11}"),
        "IFairyLarge": ("50/50", r"5.13\times10^{11}", r"1.72\times10^{11}"),
        "Quip": ("50/50", r"1.50\times10^{12}", r"5.27\times10^{11}"),
    }
    rows = [line for line in generated[table.OUTPUT].splitlines() if " & " in line]
    assert len(rows) == len(expected)
    for row, (prefix, values) in zip(rows, expected.items(), strict=True):
        for suffix, expected_value in zip(("Tokens", "Total", "Differing"), values):
            assert numbers[prefix + suffix] == expected_value
            assert "\\" + prefix + suffix in row


def test_plot_endpoints_and_lifetime_use_the_table_runs(numbers):
    for size, prefix in (("7b", "QwenSeven"), ("27b", "QwenTwentySeven")):
        steps, total, differing = load_series(size)
        assert steps[-1] == max(map(int, numbers[prefix + "Tokens"].split("/")))
        assert table.scientific(total[-1]) == numbers[prefix + "Total"]
        assert table.scientific(differing[-1]) == numbers[prefix + "Differing"]
    # Independent calculation from the exact 27B figure endpoint, not its
    # rounded Table I display value.
    lifetime = differing[-1] * 3600 / (-2 * math.log(0.9))
    years = lifetime / 31557600
    assert table.scientific(lifetime) == numbers["QwenLifetimeSeconds"]
    assert math.isclose(years, 25_659_561_713.89458, rel_tol=1e-12)
    assert numbers["QwenLifetimeBillionYears"] == "26"
    assert numbers["LifetimeUniverseRatio"] == "1.9"
    assert numbers["UniverseCrossoverMinutes"] == "32"


def test_manuscript_reuses_generated_values(numbers):
    manuscript = manuscript_text()
    assert r"\input{inference_values.tex}" in manuscript
    # REVTeX's primitive input avoids an extra row from LaTeX file hooks.
    assert (r"\input{table_inference_ancillas.tex}" in manuscript
            or r"\csname @@input\endcsname table_inference_ancillas.tex" in manuscript)
    for prefix in ("QwenSeven", "QwenTwentySeven"):
        for suffix in ("Differing", "Tokens", "PromptTokens", "MismatchCount",
                       "LogitErrorPercent", "BranchForwards"):
            assert "\\" + prefix + suffix in manuscript
    for name in ("QwenLifetimeSeconds", "QwenLifetimeBillionYears",
                 "LifetimeUniverseRatio", "UniverseCrossoverMinutes"):
        assert "\\" + name in manuscript
    # Counts in the prose must not acquire a second, hand-copied value.
    assert not re.search(r"[0-9]+\.[0-9]+\\times10\^\{1[234]\}", manuscript)
    assert not re.search(r"\b(?:24/23|66/64)\b", manuscript)
    assert "no-cache" not in manuscript and "uncached" not in manuscript
    assert numbers["QwenSevenBranchForwards"] == "47"
    assert numbers["QwenTwentySevenBranchForwards"] == "130"


def test_missing_model_cannot_silently_shorten_the_table(tmp_path, monkeypatch):
    import json

    manifest = json.loads((table.ROOT / "results/paper_inputs.json").read_text())
    del manifest["quantized"]["QuIP# 7B"]
    (tmp_path / "results").mkdir()
    (tmp_path / "results/paper_inputs.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(table, "ROOT", tmp_path)
    with pytest.raises(AssertionError):
        table.artifacts()


def test_original_quantized_float_counts_are_in_the_appendix(generated, numbers):
    expected = {
        "IFairySmall": (r"1.38\times10^{13}", r"2.55\times10^{12}"),
        "IFairyLarge": (r"2.43\times10^{13}", r"5.12\times10^{12}"),
        "Quip": (r"3.34\times10^{13}", r"8.77\times10^{12}"),
    }
    rows = [line for line in generated[table.FLOATING_OUTPUT].splitlines() if " & " in line]
    assert len(rows) == len(expected)
    for row, (prefix, values) in zip(rows, expected.items(), strict=True):
        for suffix, value in zip(("DenseTotal", "DenseDiffering"), values):
            assert numbers[prefix + suffix] == value
            assert "\\" + prefix + suffix in row
    manuscript = manuscript_text()
    main_text, appendix = manuscript.split(r"\appendix", 1)
    assert r"\input{table_floating_reference.tex}" not in main_text
    assert r"\input{table_floating_reference.tex}" in appendix
    assert numbers["IFairySmallChangedTokenCount"] == "0"
    assert numbers["IFairyLargeChangedTokenCount"] == "97"
    assert r"\IFairyLargeChangedTokenCount" in appendix


def test_integerized_dot_shares_are_generated(numbers):
    expected = {
        "IFairySmall": (r"93\%", r"1.0\%"),
        "IFairyLarge": (r"93\%", r"1.0\%"),
        "Quip": (r"94\%", r"0.7\%"),
    }
    manuscript = manuscript_text()
    for prefix, values in expected.items():
        for suffix, value in zip(("FloatDotPercent", "IntegerDotPercent"), values):
            assert numbers[prefix + suffix] == value
            assert "\\" + prefix + suffix in manuscript
    # The shares must not reappear as hand-copied numbers.
    assert not re.search(r"\b9[34]\\%", manuscript)


def test_checked_in_manuscript_artifacts(generated):
    manuscript_text()
    for path, expected in generated.items():
        assert path.read_text() == expected


def test_prompt_output_appendix_renders_selected_runs():
    from scripts.paper import build_prompt_output_appendix as appendix

    assert appendix.render().strip()


def test_prompt_output_appendix_matches_selected_runs():
    manuscript_text()
    from scripts.paper import build_prompt_output_appendix as appendix

    assert appendix.OUTPUT.read_text() == appendix.render()
