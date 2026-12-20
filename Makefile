.PHONY: install install-dev test lint format smoke causaldynamics-help timegraph-help clean

install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"

test:
	python -m pytest

lint:
	ruff check .

format:
	ruff format .

smoke:
	python -m ig_dynotears.experiments.smoke

causaldynamics-help:
	python -m ig_dynotears.experiments.run_causaldynamics --help

timegraph-help:
	python -m ig_dynotears.experiments.run_timegraph --help

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage build dist src/*.egg-info
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
