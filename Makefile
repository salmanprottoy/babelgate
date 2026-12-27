.PHONY: sync lint typecheck test check gate0-smoke fertility-audit curate-offline ci-local clean

PYTHON_VERSION ?= 3.12
UV ?= uv

sync:
	$(UV) sync --python $(PYTHON_VERSION)

lint:
	$(UV) run ruff check .

typecheck:
	$(UV) run mypy src

test:
	$(UV) run pytest -v

check: lint typecheck test

gate0-smoke:
	$(UV) run python -m babelgate.data.gate0_preflight --offline-smoke --output artifacts/gate_records/m0_offline_preflight.json

fertility-audit:
	$(UV) run python -m babelgate.data.tokenizer_fertility --offline-fixture

curate-offline:
	$(UV) run python -m babelgate.data.curate_datasets --mode offline-fixture --output-report /tmp/gate0_offline_curation.json

ci-local: check gate0-smoke fertility-audit curate-offline

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist
	find src tests -type d -name __pycache__ -exec rm -rf {} +
