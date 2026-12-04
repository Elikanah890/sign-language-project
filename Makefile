PY ?= ./venv/bin/python
PIP ?= ./venv/bin/pip
FRONTEND ?= frontend

.PHONY: help setup audit review bench extract extract-full train train-full eval export export-full gallery gallery-full retrieve retrieval-eval serve stop status frontend test test-py test-web pipeline pipeline-full clean-cache

help:
	@echo "TSL Vision targets:"
	@echo "  make setup      create venv, install Python + frontend deps"
	@echo "  make audit      dataset audit -> artifacts/*.csv + quality report"
	@echo "  make review     visual signer/duplicate review sheets"
	@echo "  make bench      benchmark landmark extraction on 50 clips"
	@echo "  make extract    extract 169-dim multi-variant features (legacy)"
	@echo "  make extract-full  extract full-body 543-landmark features (6,975 signs)"
	@echo "  make train-full    train full-vocabulary P-K/ArcFace encoder"
	@echo "  make gallery-full  build 6,975-sign FAISS gallery"
	@echo "  make export-full   export full ONNX + metadata"
	@echo "  make train      train the classifier"
	@echo "  make eval       evaluate + calibrate rejection thresholds"
	@echo "  make export     export ONNX (fp32 + int8) and model_meta.json"
	@echo "  make gallery    build the served retrieval gallery"
	@echo "  make retrieve   build the visual retrieval index (dictionary lookup)"
	@echo "  make retrieval-eval  honest retrieval evaluation -> docs/RETRIEVAL.md"
	@echo "  make serve      run FastAPI on 127.0.0.1:8000"
	@echo "  make stop       stop local servers on :8000 and :5173"
	@echo "  make status     show which dev ports are listening"
	@echo "  make frontend   run Vite dev server on 127.0.0.1:5173"
	@echo "  make test       run Python + frontend tests"
	@echo "  make pipeline   audit -> extract -> train -> eval -> export"

setup:
	python3 -m venv venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	cd $(FRONTEND) && npm install

audit:
	$(PY) -m src.data.audit

review:
	$(PY) scripts/make_review_sheets.py

bench:
	$(PY) scripts/benchmark_extraction.py --n 50

extract:
	$(PY) -m src.features.extract --subset multi_take

extract-full:
	$(PY) -m src.features.full_extract

train:
	$(PY) -m src.train

train-full:
	$(PY) -m src.train_full

eval:
	$(PY) -m src.evaluate

export:
	$(PY) -m src.export_onnx --quantize

export-full:
	$(PY) -m src.export_full_onnx

gallery:
	$(PY) -m src.gallery

gallery-full:
	$(PY) -m src.build_full_gallery

retrieve:
	$(PY) -m src.retrieval build --subset all

retrieval-eval:
	$(PY) -m src.evaluate_retrieval

serve:
	@if (ss -ltn 2>/dev/null || true) | grep -q ":8000"; then \
		echo "Port 8000 is already in use. Run 'make stop' or use the running backend."; \
		exit 1; \
	fi
	$(PY) -m uvicorn src.serving.main:app --host 127.0.0.1 --port 8000

stop:
	bash scripts/stop_servers.sh

# Switch which model the backend serves (50-word v1 vs full-vocabulary v2).
serve-full:
	@if (ss -ltn 2>/dev/null || true) | grep -q ":8000"; then \
		echo "Port 8000 is already in use. Run 'make stop' first (or use the running backend)."; \
		exit 1; \
	fi
	@cp configs/default.yaml /tmp/opencode/config.bak
	@python3 -c "import re,sys; s=open('configs/default.yaml').read(); s=s.replace('models_dir: artifacts/models\n','models_dir: artifacts/models_full\n'); open('configs/default.yaml','w').write(s)"
	@$(PY) -m uvicorn src.serving.main:app --host 127.0.0.1 --port 8000

serve-50:
	@if (ss -ltn 2>/dev/null || true) | grep -q ":8000"; then \
		echo "Port 8000 is already in use. Run 'make stop' first (or use the running backend)."; \
		exit 1; \
	fi
	@python3 -c "import re,sys; s=open('configs/default.yaml').read(); s=s.replace('models_dir: artifacts/models_full\n','models_dir: artifacts/models\n'); open('configs/default.yaml','w').write(s)"
	@$(PY) -m uvicorn src.serving.main:app --host 127.0.0.1 --port 8000

status:
	@(ss -ltnp 2>/dev/null || true) | grep -E ':8000|:5173' || echo "no dev servers listening on :8000/:5173"

frontend:
	cd $(FRONTEND) && npm run dev

test: test-py test-web

test-py:
	$(PY) -m pytest

test-web:
	cd $(FRONTEND) && npm test && npm run typecheck

pipeline: audit extract train gallery export eval retrieval-eval
pipeline-full: audit extract-full train-full gallery-full export-full

clean-cache:
	rm -rf artifacts/landmarks_norm/* artifacts/models_smoke
