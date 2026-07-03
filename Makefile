PY := backend/.venv/bin/python
KALDUN := backend/.venv/bin/kaldun

.PHONY: setup demo world train backtest board serve-api serve-ui test lint nightly weekly clean

setup:            ## venv + backend deps + frontend deps
	python3 -m venv backend/.venv
	backend/.venv/bin/pip install -e './backend[dev,llm]'
	cd frontend && npm install

world:            ## build the world: panel + news + buckets + as-of tensor + auto-questions
	$(KALDUN) ingest
	$(KALDUN) build-tensor
	$(KALDUN) gen-questions

train:            ## train v0 (fusion + GRU + heads), fit calibration
	$(KALDUN) train
	$(KALDUN) calibrate

backtest:         ## frozen-eval backtest vs baselines
	$(KALDUN) backtest

board:            ## seed pinned questions + mine the rest, write forecasts to the ledger
	$(KALDUN) seed-board
	$(KALDUN) refresh-board

demo: world train backtest board  ## full pipeline, then: make serve-api & make serve-ui
	@echo "Demo data ready. Run 'make serve-api' and 'make serve-ui'."

serve-api:
	$(KALDUN) serve

serve-ui:
	cd frontend && npm run dev

test:
	cd backend && .venv/bin/python -m pytest

lint:
	cd backend && .venv/bin/python -m ruff check kaldun tests

nightly:          ## ingest -> encode -> advance states (cheap, always on)
	$(KALDUN) nightly

weekly:           ## fine-tune + recalibrate + re-score frozen eval; deploy on no-regression
	$(KALDUN) weekly

clean:
	rm -rf data/artifacts data/kaldun.db data/eval
