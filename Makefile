# docdigitize: run `make help` for the list.
SHELL := /bin/bash
UV := uv --directory backend
PORT ?= 8000

.PHONY: help install models api web build serve test test-models lint eval eval-fresh iam iam-val teaser check clean

help:  ## this list
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-12s %s\n", $$1, $$2}'

install:  ## Python env (uv, Python 3.12) + web dependencies
	$(UV) sync --extra dev --python 3.12
	npm --prefix client install

models:  ## download + verify the CRNN weights (PP-OCRv6/EasyOCR fetch their own on first run)
	$(UV) run python ../scripts/download_models.py

api:  ## backend with reload on :$(PORT) (docs at /docs)
	$(UV) run uvicorn docdigitize.api:app --reload --port $(PORT)

web:  ## studio dev server on :5173 (proxies /api to :$(PORT))
	VITE_API_TARGET=http://127.0.0.1:$(PORT) npm --prefix client run dev

build:  ## production build of the studio into client/dist
	npm --prefix client run build

serve: build  ## one process: API + built studio on :$(PORT)
	$(UV) run uvicorn docdigitize.api:app --port $(PORT)

test:  ## fast tests: pytest (fake engines, no models), then vitest for client/src/lib
	$(UV) run pytest
	npm --prefix client test

test-models:  ## real engines on the bundled samples (~1 min)
	$(UV) run pytest -m models

lint:  ## ruff + eslint + tsc
	$(UV) run ruff check docdigitize tests ../eval
	npm --prefix client run lint
	npm --prefix client run typecheck

iam:  ## fetch the 100-line IAM test subset into eval/data (never committed)
	$(UV) run python ../eval/fetch_iam_lines.py --n 100

iam-val:  ## fetch the 976 IAM validation lines, the only ones settings are tuned on (never committed)
	$(UV) run python ../eval/fetch_iam_lines.py --split validation

eval:  ## reproduce eval/RESULTS.md and the project page numbers (uses the OCR cache)
	$(UV) run python ../eval/run_eval.py

eval-fresh:  ## same, re-running OCR on every item
	$(UV) run python ../eval/run_eval.py --fresh

teaser:  ## regenerate Figure 1 on the project page from a real run
	$(UV) run python ../eval/make_teaser.py

check: lint test build  ## everything CI runs

clean:
	rm -rf backend/.runs eval/cache client/dist
