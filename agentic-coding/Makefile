.PHONY: install install-dev lint test build run clean

install:
	uv pip install -e .

install-dev:
	uv pip install -e ".[dev]"

lint:
	uv run ruff check . && uv run ty check .

test:
	uv run pytest

build:
	uv run python -m build

run:
	uv run python -m agentic_coding $(ARGS)

clean:
	rm -rf build/ dist/ *.egg-info
