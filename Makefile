# Sepsis Explainable Risk - local, $0. No target starts a paid resource.
# `make deploy-aws` is the only target touching AWS and it goes through CloudFormation
# so that `make teardown` removes everything.

PYTHON ?= python
PIP    ?= pip
IMAGE  ?= ser-local
REGION ?= us-east-1
STACK  ?= sepsis-explainable-risk
VERSION ?= dev

.DEFAULT_GOAL := help
.PHONY: help install install-cpu lint typecheck fmt test test-cov coverage pipeline cohort \
        features train calibrate fairness utility explain report run-api docker-build docker-test \
        verify-clean clean teardown deploy-aws package-lambda notebook

help: ## Show this help
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
	  | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-18s\033[0m %s\n",$$1,$$2}'

install: ## Install package plus full optional deps (torch, lightgbm, shap, onnx)
	$(PIP) install -e ".[all]"

install-cpu: ## Install with CPU-only torch wheel (recommended; no GPU needed)
	$(PIP) install torch --index-url https://download.pytorch.org/whl/cpu
	$(PIP) install -e ".[dev,boosting,explain]"

lint: ## Ruff
	ruff check src tests scripts

fmt: ## Ruff autofix plus import sorting
	ruff check --fix src tests scripts
	ruff format src tests scripts

typecheck: ## mypy, non-fatal on optional stubs
	mypy src/sepsis_risk || true

test: ## Unit tests on synthetic data (no dataset, no network, no GPU)
	PYTHONPATH=src $(PYTHON) -m pytest -q

test-cov: ## Tests with coverage gate
	PYTHONPATH=src $(PYTHON) -m pytest -q --cov=sepsis_risk --cov-report=term-missing --cov-fail-under=65

coverage: test-cov ## Alias used by CI

pipeline: ## Full reproducible run: cohort -> features -> train -> calibrate -> evaluate
	PYTHONPATH=src $(PYTHON) scripts/build_cohort.py
	PYTHONPATH=src $(PYTHON) scripts/train.py --version $(VERSION)
	PYTHONPATH=src $(PYTHON) scripts/evaluate.py --version $(VERSION)

cohort: ## Build the patient-hour matrix only
	PYTHONPATH=src $(PYTHON) scripts/build_cohort.py

features: ## Dump the feature dictionary and row counts
	PYTHONPATH=src $(PYTHON) scripts/build_cohort.py --features-only

train: ## Fit baselines and the GRU, then calibrate
	PYTHONPATH=src $(PYTHON) scripts/train.py --version $(VERSION)

calibrate: ## Refit calibration only from stored scores
	PYTHONPATH=src $(PYTHON) scripts/train.py --version $(VERSION) --calibrate-only

fairness: ## Subgroup fairness report -> docs/fairness-report.md
	PYTHONPATH=src $(PYTHON) scripts/evaluate.py --version $(VERSION) --fairness-only

utility: ## Decision curve plus alert-burden sweep
	PYTHONPATH=src $(PYTHON) scripts/evaluate.py --version $(VERSION) --utility-only

explain: ## Reason-code sanity checks and attribution stability
	PYTHONPATH=src $(PYTHON) scripts/evaluate.py --version $(VERSION) --explain-only

report: ## Echo the machine-readable metrics the README and resume cite
	@$(PYTHON) -c "import json,pathlib,sys;p=pathlib.Path('artifacts/$(VERSION)/evaluation.json');print(json.dumps(json.loads(p.read_text()),indent=2) if p.exists() else 'missing: run make pipeline')"

run-api: ## Serve the decision-support API locally on 127.0.0.1:8000
	UVICORN_SERVE_LOG_LEVEL=info PYTHONPATH=src uvicorn sepsis_risk.api:app --host 127.0.0.1 --port 8000

docker-build: ## Build the API image
	docker build --target api -t $(IMAGE):api .

docker-test: ## Run the test suite inside the training image
	docker compose --profile test run --rm test

verify-clean: ## Fail if any raw clinical table could leak into the repo
	@$(PYTHON) -c "import pathlib,sys;b=['data/raw','artifacts'];hits=[str(p) for d in b for p in pathlib.Path(d).rglob('*') if p.suffix in {'.csv','.parquet','.gz','.dcm'}] if pathlib.Path(d).exists() else [];print(hits);sys.exit(1 if hits else 0)" \
	  && git ls-files | grep -Ei 'data/raw/|\.parquet$$|\.csv$$' && (echo "raw data tracked" && exit 1) || (echo "clean"; exit 0)

clean: ## Remove caches and derived artifacts (never touches data/raw)
	rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

package-lambda: ## Build the Lambda deployment zip from the API image
	docker build --target api -t $(IMAGE):lambda .
	docker run --rm -v $(PWD)/dist:/out $(IMAGE):lambda \
	  sh -c "pip install --no-cache-dir --target /out/python onnxruntime && cd /out && zip -qr ../ser.zip ."

deploy-aws: package-lambda ## Deploy API Gateway + Lambda + SQS + DynamoDB via CloudFormation
	aws cloudformation deploy --region $(REGION) --template-file infra/stack.yaml \
	  --stack-name $(STACK) --capabilities CAPABILITY_IAM \
	  --parameter-overrides DeploymentBucket=$(SER_DEPLOYMENT_BUCKET) CodeKey=lambda/ser.zip

teardown: ## Delete the stack so nothing accrues cost
	aws cloudformation delete-stack --region $(REGION) --stack-name $(STACK)
	docker compose down --remove-orphans

notebook: ## Start Jupyter for cohort exploration
	JUPYTER_PORT=8888 $(PYTHON) -m jupyter lab --no-browser --port=8888
