# The demo, in five moves

Prereq: `make setup && make demo` (one-time, ~5 minutes on a laptop CPU), then
`make serve-api` and `make serve-ui` in two terminals. Open http://localhost:3000.

## 1 — Open the board
Today's questions, already answered. Six pinned questions sit on one causal chain —
OPEC/geopolitics → oil & shipping → gasoline → CPI → Fed path → recession risk — plus
miner-selected propositions ranked by belief-state impact. Every probability was decoded
from the same latent state `z_t` minutes ago and written to the ledger.

## 2 — Open the gasoline card
`/q/gas-3p70-by-july-31`. Probability with band, the panel history and the model's sampled
futures (fan), and the **causal timeline**: the evidence items from the last 30 days ranked by
measured Δp — each node shows exactly how much the forecast moves when that input is removed
(occlusion, common random numbers). The strait-crisis headlines carry the risk premium.

## 3 — Type the edit
Back on the board, type **“assume the ceasefire fails”**. The editor converts the sentence into
synthetic evidence, embeds it with the same encoder as real news, injects it into the evidence
pathway, re-rolls the state, and **re-decodes every card**. Brent futures shift up; the gasoline
card falls; July CPI > 4.2% rises; the Fed-hike card firms. One edit, many coherent moves — the
thing per-question models cannot do. Try the numeric form too: **“brent at 120 for 3 months”**.

## 4 — Open Calibration
`/calibration`. Reliability diagram and Brier scores on frozen, strictly as-of eval splits —
reported against climatology and random-walk baselines, per horizon. v0 is expected to sit near
the classical baselines; the differentiators are the loop, the coherence, and the receipts.

## 5 — Open the Ledger
`/ledger`. Every number the system has ever shown: question, state snapshot, model version,
evidence cutoff, probability — graded when resolution lands. *Every number here gets graded.*

---

**Reproduce the captures:** with both servers up,
`backend/.venv/bin/python -m pip install playwright && backend/.venv/bin/python scripts/demo_walkthrough.py`.

**Advance the world a day** (nightly loop, simulated clock in sandbox mode):
`backend/.venv/bin/kaldun nightly` — ingests, advances states, grades due questions, re-forecasts
the board. `kaldun weekly` fine-tunes and redeploys only if the frozen-eval gate passes.
