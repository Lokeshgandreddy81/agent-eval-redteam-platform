.PHONY: install lint test eval gate benchmark api clean

PYTHON ?= uv run python
PYTEST ?= uv run pytest
RUFF ?= uv run ruff

install:
	uv sync --extra dev

lint:
	$(RUFF) check .
	$(RUFF) format --check .

format:
	$(RUFF) format .
	$(RUFF) check --fix .

test:
	$(PYTEST)

eval:
	$(PYTHON) -m evals.runner --suite all --output benchmarks/results/latest_eval.json

gate:
	$(PYTHON) -m evals.gate \
		--baseline benchmarks/results/baseline_eval.json \
		--candidate benchmarks/results/latest_eval.json \
		--max-regressions 0 \
		--max-cost-spike-pct 15

benchmark:
	$(PYTHON) -m evals.runner --suite all --output benchmarks/results/baseline_eval.json
	$(PYTHON) -m evals.runner --suite regressions --output benchmarks/results/regressions_25_report.json
	$(PYTHON) -m judge.eval_judge --mode heuristic --output benchmarks/results/judge_eval_heuristic.json

api:
	uv run uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

clean:
	rm -rf .pytest_cache .ruff_cache __pycache__ */__pycache__ */*/__pycache__
