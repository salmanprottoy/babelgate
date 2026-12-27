.PHONY: sync lint typecheck test check gate0-smoke fertility-audit curate-offline model-card model-card-check helm-lint ci-local clean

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

model-card:
	$(UV) run python -m babelgate.reporting.build_model_card --output docs/MODEL_CARD.md

model-card-check:
	$(UV) run python -m babelgate.reporting.build_model_card --check --output docs/MODEL_CARD.md

helm-lint:
	helm lint infra/helm/babelgate-vllm
	helm lint infra/helm/babelgate-vllm --set serviceMonitor.enabled=true

ci-local: check gate0-smoke fertility-audit curate-offline model-card-check helm-lint

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist
	find src tests -type d -name __pycache__ -exec rm -rf {} +
