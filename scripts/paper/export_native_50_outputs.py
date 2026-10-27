"""Decode the first 50 tokens of the independent native iFairy/QuIP# runs.

uv run --with 'transformers==4.52.4' --with sentencepiece --with protobuf \
    python scripts/paper/export_native_50_outputs.py
"""

import json
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "results/generation/shared_experimentalist_cached_native.json"
OUTPUT = ROOT / "results/generation/shared_experimentalist_native_50_outputs.json"


def main():
    reports = json.loads(NATIVE.read_text())
    decoded = {}
    for name, report in reports.items():
        options = {"trust_remote_code": True}
        if name.startswith("iFairy"):
            options["revision"] = report["revision"]
        tokenizer = AutoTokenizer.from_pretrained(report["model"], **options)
        branches = []
        for branch in report["branches"]:
            ids = branch["generated_ids"][:50]
            if len(ids) != 50:
                raise AssertionError(f"{name} has fewer than 50 native tokens")
            branches.append({"generated_ids": ids, "generated_text": tokenizer.decode(ids)})
        decoded[name] = {"model": report["model"], "prompt_pair": [
            branch["prompt"] for branch in report["branches"]], "branches": branches}
    OUTPUT.write_text(json.dumps(decoded, indent=2, ensure_ascii=False) + "\n")
    print(OUTPUT)


if __name__ == "__main__":
    main()
