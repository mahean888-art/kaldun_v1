# Kaldun

**A world-model forecasting engine.** One latent state summarizes the world; every question — and
every counterfactual — is answered by rolling that state into the future. Edits pass through the
same evidence pipeline as real news, so all forecasts move together, coherently.

```
question → evidence → state → forecast → edit assumption → recompute
```

## The loop, concretely

| Spec component | Where it lives |
|---|---|
| Multimodal encoder (numeric panel ‖ news buckets → fused `o_t`) | `backend/kaldun/encoder/`, `data/` |
| Latent world state `z_t = GRU(z_{t−1}, o_t)`, ~2,600 daily states stored | `backend/kaldun/model/core.py`, DB `world_states` |
| Forecaster: stochastic rollouts + observation & proposition heads | `backend/kaldun/model/` |
| Causal timeline via occlusion attribution (measured Δp per input) | `backend/kaldun/attribution/` |
| Counterfactual editor (text → synthetic evidence; numeric clamps) | `backend/kaldun/counterfactual/` |
| Chat / board / question miner | `backend/kaldun/boardops.py`, `questions/`, `frontend/` |
| Continuous loop: nightly ingest, weekly gated fine-tune, ledger | `backend/kaldun/jobs/`, `ledger/` |

## Quickstart (offline sandbox mode)

```bash
make setup     # venv + backend deps + frontend deps
make demo      # ingest → tensor → questions → train v0 → backtest+calibrate → board
make serve-api # FastAPI on :8000
make serve-ui  # Next.js on :3000
```

Then open http://localhost:3000 — the board answers the six pinned questions, each card opens to a
fan chart + attributed timeline, and typing *"assume the ceasefire fails"* recomputes every card
from the edited state.

By default the demo runs on a **seeded synthetic world** with an explicit causal graph
(geopolitics → oil → gasoline → CPI → Fed path) and a ground-truth event log — chosen because it
makes attribution and edit-coherence *testable* (see `backend/tests/`). Every row is flagged
`source=synthetic`.

## Live mode (production path)

The same codebase ingests real data — set:

```bash
KALDUN_PANEL_SOURCE=live KALDUN_NEWS_SOURCE=live      # ALFRED/EIA/yfinance + GDELT/RSS
KALDUN_TEXT_BACKEND=sentence-transformers              # bge-small/large (pip install '.[live]')
ANTHROPIC_API_KEY=...                                  # optional: LLM parsing/narration
KALDUN_DB_URL=postgresql+psycopg://...                 # docker-compose ships Postgres+Timescale
```

`docker-compose up` runs Postgres/Timescale + Redis + API + scheduler + UI. GitHub Actions
workflows run the nightly/weekly loops (`.github/workflows/`).

## Receipts

- `kaldun backtest` — frozen-eval Brier/log-loss vs climatology and random-walk baselines,
  isotonic calibration per horizon, CRPS spot-check. Served at `/calibration`.
- Every probability shown is written to the ledger with its state snapshot, model version and
  evidence cutoff, and graded on resolution. Served at `/ledger`.

## Tests

```bash
make test   # includes: as-of leakage, vintage discipline, CRN rollout determinism,
            # attribution-recovers-planted-drivers, cross-question edit coherence
```

See `docs/CAPACITY.md` for what is at full capacity today vs. what scaling adds (spec §6).
