# NumGuard — every target runs offline unless noted.
UV ?= $(shell command -v uv 2>/dev/null || echo $(HOME)/Library/Python/3.15/bin/uv)
RUN = $(UV) run
KMARKET ?= $(HOME)/dev/kmarket

.PHONY: setup lint typecheck test check-keys models ingest dbt spans verify-freeze label-app reproduce clean

setup:            ## install env + pre-commit hook
	$(UV) sync --python 3.12 --all-extras
	$(RUN) pre-commit install || true

lint:
	$(RUN) ruff check src tests scripts
	$(RUN) ruff format --check src tests

typecheck:
	$(RUN) mypy

test:
	$(RUN) pytest --cov --cov-report=term

check-keys:       ## prints which key NAMES are set in .env (never values)
	$(RUN) python scripts/check_keys.py

models:           ## (network, free) list models each key can reach → configs/models.yaml
	$(RUN) python scripts/discover_models.py

ingest:           ## read-only copy of Seoul Tape files → data/raw/*.parquet + manifest
	$(RUN) python scripts/ingest.py --kmarket $(KMARKET)

SPANS_OUT ?= data/interim_new
spans:            ## parse + align numeric spans → $(SPANS_OUT) (refuses to replace an existing build)
	$(RUN) python scripts/build_spans.py --embed --out $(SPANS_OUT)

verify-freeze:    ## the frozen evaluation build and engine code are unchanged
	$(RUN) python scripts/verify_freeze.py

dbt:
	cd dbt && $(RUN) dbt build --profiles-dir . --target dev

label-app:
	$(RUN) uvicorn labeling.app:app --host 127.0.0.1 --port 8765

reproduce: verify-freeze  ## recompute evaluation results from the frozen data, no API calls
	NUMGUARD_OFFLINE=1 $(RUN) python scripts/build_features.py
	NUMGUARD_OFFLINE=1 $(RUN) python scripts/evaluate_batch.py --batch batch1
	NUMGUARD_OFFLINE=1 $(RUN) python scripts/evaluate_reference.py --batch batch2_main
	NUMGUARD_OFFLINE=1 $(RUN) python scripts/evaluate_reference.py --batch batch2_heldout
	NUMGUARD_OFFLINE=1 $(RUN) python scripts/analyze_errors.py
	NUMGUARD_OFFLINE=1 $(RUN) python scripts/make_figures.py

clean:            ## dbt build output only (data/ holds frozen inputs)
	rm -rf dbt/target
