.PHONY: help install install-backend install-frontend ml-train ml-test ml-benchmark check \
        backend-lint backend-test frontend-lint frontend-test dev seed clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

install: ## Install backend + frontend deps (uses uv; Python 3.12)
	cd backend && uv sync --dev
	cd frontend && npm install

backend-lint: ## Ruff + mypy
	cd backend && uv run ruff check . && uv run ruff format --check . && uv run mypy app

backend-test: ## Pytest with coverage gate (80%)
	cd backend && uv run pytest --cov=app --cov-report=term-missing --cov-fail-under=80

ml-train: ## Train the valuation model (writes ml/models/latest.joblib)
	cd ml && uv run --project ../backend train.py

ml-test: ## ML unit tests
	cd ml && uv run --project ../backend -m pytest test_ml.py test_artifact_contract.py test_benchmark_real.py -v

ml-benchmark: ## Cross-validate the approach on real listings (writes ml/real_benchmark.json)
	cd ml && uv run --project ../backend python benchmark_real.py

frontend-lint: ## ESLint + Prettier + typecheck
	cd frontend && npm run lint && npm run check:format && npm run typecheck

frontend-test: ## Vitest suite
	cd frontend && npm run test -- --run

frontend-build: ## Production build
	cd frontend && npm run build

check: backend-lint backend-test ml-test frontend-lint frontend-test frontend-build ## Run the same gates as CI

dev: ## Local dev: backend (uvicorn) + frontend (vite)
	$(MAKE) -j2 dev-backend dev-frontend

dev-backend:
	cd backend && uv run uvicorn app.main:app --reload --port 8000

dev-frontend:
	cd frontend && npm run dev

seed: ## Seed demo user + sample quotes into the configured database
	cd backend && uv run python -m app.seed

clean:
	rm -rf frontend/dist frontend/node_modules/.vite backend/.pytest_cache backend/.mypy_cache backend/.ruff_cache
