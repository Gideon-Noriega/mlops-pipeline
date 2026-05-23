.PHONY: help install install-dev lint typecheck test test-unit test-integration format clean docker-up docker-down train serve monitor

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install production dependencies
	pip install -e .

install-dev: ## Install development dependencies
	pip install -e ".[dev]"

lint: ## Run linter
	ruff check src/ tests/ dags/
	ruff format --check src/ tests/ dags/

format: ## Auto-format code
	ruff format src/ tests/ dags/
	ruff check --fix src/ tests/ dags/

typecheck: ## Run type checker
	mypy src/

test: ## Run all tests
	pytest --cov=src --cov-report=term-missing

test-unit: ## Run unit tests only
	pytest -m unit --cov=src --cov-report=term-missing

test-integration: ## Run integration tests (requires services)
	pytest -m integration

clean: ## Remove build artifacts
	rm -rf build/ dist/ *.egg-info .mypy_cache .pytest_cache htmlcov .coverage
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

docker-up: ## Start all services
	docker compose up -d

docker-down: ## Stop all services
	docker compose down

train: ## Run training pipeline
	python -m src.pipelines.training_pipeline

serve: ## Start model server locally
	uvicorn src.serving.app:app --host 0.0.0.0 --port 8000 --reload

monitor: ## Run drift detection
	python -m src.monitoring.drift_detection
