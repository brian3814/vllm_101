# Single entry point for the project. Run `make help` for the list.
.DEFAULT_GOAL := help
SHELL := /bin/bash
# ROS (sourced in ~/.bashrc) sets PYTHONPATH to its Python 3.14 packages; keep it out of the venv
unexport PYTHONPATH

.PHONY: help setup setup-ci test lint fmt verify smoke

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-10s\033[0m %s\n",$$1,$$2}'

setup: ## Install everything (incl. vLLM + CUDA torch) and git hooks
	uv sync --all-packages
	pre-commit install

setup-ci: ## Install only what CI needs (no vLLM / torch)
	uv sync --frozen

test: ## Run unit tests
	uv run --no-sync pytest

lint: ## Lint and check formatting
	uv run --no-sync ruff check .
	uv run --no-sync ruff format --check .

fmt: ## Auto-fix lint issues and format
	uv run --no-sync ruff check --fix .
	uv run --no-sync ruff format .

verify: ## Check GPU, torch, vLLM, docker GPU and CLI tools
	uv run --no-sync llm-verify

smoke: ## Start vLLM with Qwen3-0.6B, send one chat request, stop it
	./experiments/smoke-vllm.sh
