"""Exercise installed imports and the flat module layout used by Modal."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run_python(args, cwd):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    return subprocess.run(
        [sys.executable, *args], cwd=cwd, env=env, check=True,
        capture_output=True, text=True,
    )


@pytest.mark.parametrize("module", [
    "compare_ifairy_int8_run", "compare_ifairy_phase_run", "compare_quip_fixed_run",
])
@pytest.mark.parametrize("invocation", ["module", "file"])
def test_comparison_cli_outside_repository(module, invocation, tmp_path):
    args = (["-m", f"scripts.validation.{module}"] if invocation == "module"
            else [str(ROOT / "scripts/validation" / f"{module}.py")])
    assert "usage:" in run_python([*args, "--help"], tmp_path).stdout


@pytest.mark.parametrize("flat", [False, True])
def test_experiment_imports_without_launching_jobs(flat, tmp_path):
    modules = ["count_qwen_multistep_modal", "count_quantized_cached_modal",
               "quantized_scalar_runtime", "probe_qwen7b_score_precision_modal"]
    prefix = "" if flat else "scripts.experiments."
    code = "import importlib, sys\n"
    if flat:
        code += f"sys.path.insert(0, {str(ROOT / 'scripts/experiments')!r})\n"
    for name in modules:
        code += f"importlib.import_module({prefix + name!r})\n"
    run_python(["-c", code], tmp_path)
