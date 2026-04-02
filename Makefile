.PHONY: install up down run-godmod run-meta-explorer train-qlora test lint format clean build-docs

PYTHON := python3
PIP := pip3
DOCKER_COMPOSE := docker compose
PROJECT := taskforce

# ─── Setup ────────────────────────────────────────────────────────────────────
install:
	$(PIP) install -e ".[dev]"
	$(PYTHON) -m spacy download en_core_web_sm 2>/dev/null || true
	@echo "Installing llama.cpp Python bindings..."
	$(PIP) install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
	@echo "Setup complete."

install-ci:
	$(PIP) install -e ".[dev]" --no-cache-dir

# ─── Stack Management ─────────────────────────────────────────────────────────
up:
	$(DOCKER_COMPOSE) -f infrastructure/docker/docker-compose.yml up -d

down:
	$(DOCKER_COMPOSE) -f infrastructure/docker/docker-compose.yml down

logs:
	$(DOCKER_COMPOSE) -f infrastructure/docker/docker-compose.yml logs -f

restart:
	$(MAKE) down && $(MAKE) up

# ─── Agent Runners ────────────────────────────────────────────────────────────
run-godmod:
	$(PYTHON) -m agents.godmod.main

run-elder-pinius:
	$(PYTHON) -m agents.elder_pinius.main

run-autogpt:
	$(PYTHON) -m agents.autogpt_cpu.main

run-openclaw:
	$(PYTHON) -m agents.openclaw.main

run-superagi:
	$(PYTHON) -m agents.superagi_cpu.main

run-meta-explorer:
	$(PYTHON) -m agents.meta_explorer.main

# ─── Training ─────────────────────────────────────────────────────────────────
train-qlora:
	$(PYTHON) training/qlora/train.py \
		--model $(MODEL) \
		--dataset $(DATASET) \
		--output outputs/$(MODEL)-finetuned \
		--cpu-only

train-distill:
	$(PYTHON) training/distillation/distill.py \
		--teacher $(TEACHER) \
		--student $(STUDENT) \
		--dataset $(DATASET)

train-deepspeed:
	$(PYTHON) training/deepspeed_cpu/train_ds.py \
		--config training/deepspeed_cpu/configs/ds_cpu_stage1.json

# ─── Memory / Vector DB ───────────────────────────────────────────────────────
start-chroma:
	$(PYTHON) -m memory.vectordb.chroma_server

build-index:
	$(PYTHON) memory/retrieval/build_index.py --source $(SOURCE)

# ─── Model Management ─────────────────────────────────────────────────────────
download-models:
	$(PYTHON) scripts/download_models.py --config models/configs/default_models.yaml

quantize:
	$(PYTHON) models/quantization/quantize.py --model $(MODEL) --bits $(BITS)

# ─── Quality ──────────────────────────────────────────────────────────────────
test:
	$(PYTHON) -m pytest tests/ -v --tb=short -x

test-unit:
	$(PYTHON) -m pytest tests/unit/ -v

test-integration:
	$(PYTHON) -m pytest tests/integration/ -v --timeout=120

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m mypy agents/ models/ orchestration/ --ignore-missing-imports

format:
	$(PYTHON) -m ruff format .
	$(PYTHON) -m isort .

# ─── Docs ─────────────────────────────────────────────────────────────────────
build-docs:
	mkdocs build --config-file docs/mkdocs.yml

serve-docs:
	mkdocs serve --config-file docs/mkdocs.yml

# ─── Monitoring ───────────────────────────────────────────────────────────────
start-monitoring:
	$(DOCKER_COMPOSE) -f monitoring/docker-compose.monitoring.yml up -d

# ─── Cleanup ──────────────────────────────────────────────────────────────────
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	find . -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache/ dist/ build/ .mypy_cache/ .ruff_cache/

clean-models:
	rm -rf models/weights/*.gguf models/weights/*.bin 2>/dev/null || true

# ─── CI helpers ───────────────────────────────────────────────────────────────
ci:
	$(MAKE) lint
	$(MAKE) test-unit
