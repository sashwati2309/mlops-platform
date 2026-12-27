# Driftwise — developer commands. Run `make` to list them.
#
# Every target delegates to scripts/dev.sh, so `make up` and `scripts/dev.sh up`
# behave the same; Windows users run the same commands with scripts/dev.ps1.

SHELL := /usr/bin/env bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help
MAKEFLAGS += --no-print-directory

DEV := ./scripts/dev.sh
# Optional: `make logs SERVICE=api`, `make clean YES=1`, `make smoke SMOKE_ARGS="--base-url https://..."`
SERVICE ?=
YES ?=
SMOKE_ARGS ?=

.PHONY: help up demo mcp notebooks down clean logs ps build smoke setup dev dev-demo dev-mock \
        test test-backend test-client test-frontend test-infra lint format doctor

help: ## Show this help
	@awk 'BEGIN { FS = ":.*## "; printf "\nUsage: make \033[36m<target>\033[0m [VAR=value]\n" } \
	  /^##@/ { printf "\n\033[1m%s\033[0m\n", substr($$0, 5) } \
	  /^[a-zA-Z0-9_-]+:.*## / { printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2 }' $(MAKEFILE_LIST)
	@printf "\nWindows: .\\\\scripts\\\\dev.ps1 <target>   ·   Docs: README.md, docs/configuration.md\n\n"

##@ Docker stack

up: ## Build and start the full stack, wait until healthy
	@$(DEV) up

demo: ## Start the stack with demo data and live simulated traffic
	@$(DEV) demo

mcp: ## Add the MCP server for AI tools to the running stack
	@$(DEV) mcp

notebooks: ## Add the JupyterLab workspace to the running stack (optional)
	@$(DEV) notebooks

down: ## Stop the stack (data is kept)
	@$(DEV) down

clean: ## Stop the stack and DELETE all data (asks first; YES=1 to skip)
	@$(DEV) clean $(if $(YES),--yes,)

logs: ## Follow logs (SERVICE=api for one service)
	@$(DEV) logs $(SERVICE)

ps: ## Show service status
	@$(DEV) ps

build: ## Build the Docker images
	@$(DEV) build

smoke: ## Smoke-test the running stack (SMOKE_ARGS="--base-url URL")
	@$(DEV) smoke $(SMOKE_ARGS)

##@ Local development (no Docker)

setup: ## Create backend/.venv and install backend + frontend dependencies
	@$(DEV) setup

dev: ## API with in-process worker (SQLite) + Vite dev server
	@$(DEV) dev

dev-demo: ## Same as dev, with demo models, history and drift seeded
	@$(DEV) dev-demo

dev-mock: ## Frontend only, with the mock API (no backend needed)
	@$(DEV) dev-mock

##@ Quality

test: ## Run backend, client and frontend tests
	@$(DEV) test

test-backend: ## Run backend tests (pytest + coverage)
	@$(DEV) test-backend

test-client: ## Run the Python client's tests against the real API
	@$(DEV) test-client

test-frontend: ## Run frontend tests (vitest + coverage)
	@$(DEV) test-frontend

test-infra: ## Validate compose files, lint scripts, test the bucket init
	@$(DEV) test-infra

lint: ## ruff, mypy, eslint, tsc and prettier checks
	@$(DEV) lint

format: ## Auto-format backend and frontend code
	@$(DEV) format

doctor: ## Check prerequisites (docker, python, node)
	@$(DEV) doctor
