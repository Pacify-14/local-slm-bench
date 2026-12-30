.PHONY: test lint up-airgap down-airgap bench-local dry-run kaggle-push kaggle-pull

PYTHON ?= uv run python
PYTEST ?= uv run pytest
RUFF ?= uv run ruff

test:
	$(PYTEST) -v

lint:
	$(RUFF) check src tests

dry-run:
	$(PYTHON) -m slm_bench.benchmark --dry-run

up-airgap:
	docker compose up --build -d

down-airgap:
	docker compose down

bench-local:
	$(PYTHON) -m slm_bench.benchmark \
		--dataset data/eval_dataset.jsonl \
		--output-json docs/data/benchmark_results.json \
		--output-csv docs/data/benchmark_summary.csv

kaggle-push:
	kaggle kernels push -p kaggle

kaggle-pull:
	kaggle kernels output -p docs/data pacify14/local-slm-bench
