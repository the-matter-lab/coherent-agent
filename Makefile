.PHONY: setup test verify check verify-paper paper-data

setup:
	uv sync --locked

test:
	uv run --locked pytest -q

verify:
	uv run --locked python -m scripts.validation.verify_result_manifest
	uv run --locked python -m scripts.paper.build_cached_result_table --validate

verify-paper: verify
	uv run --locked python -m scripts.paper.build_prompt_output_appendix --check
	uv run --locked python -m scripts.paper.build_cached_result_table --check
	uv run --locked pytest -q tests/test_paper_numeric_consistency.py

check: test verify

paper-data:
	uv run --locked python -m scripts.paper.build_cached_result_table
	uv run --locked python -m scripts.paper.build_prompt_output_appendix
