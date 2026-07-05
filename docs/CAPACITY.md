# Capacity analysis — what runs at full capacity today, and what scaling adds

Honest inventory of the v0 demo against the build spec, with measured numbers from this build.
Layout mirrors spec §6 ("what scaling constitutes — additive, never a rebuild").

## Measured, this build (single CPU container, no GPU)

| Quantity | Value |
|---|---|
| Panel | 42 series, 10y business-day grid, 89,738 vintage-stamped rows |
| News | 3,800+ articles, 8 topic buckets (zero-shot anchors; 94% agreement with generator ground truth on signal topics) |
| States | 2,610 daily states stored, z ∈ R¹²⁸, diffable |
| Model | 384,505 params (fusion MLP + GRU + 2 heads) — spec range 10⁵–10⁶ |
| Training | ~90 s for ~25 epochs on 4 CPU cores (spec: minutes–hours on one GPU) |
| Auto-question corpus | 11,256 generated, 11,032 resolved (spec target: 5k+) |
| Rollouts | 500 paths × ~130 business days ≈ 2–4 s per board refresh on CPU |
| Brier (frozen test, calibrated) | **0.205** vs climatology 0.114, random walk 0.130 |
| Proposition head (val) | Brier **0.163** / log-loss 0.53 (coin-flip = 0.25/0.69) |
| CRPS, 30-day Brent ensemble | **6.21 vs random-walk 7.90 — beats the baseline** |
| Board | 6 pinned + 8 mined questions; every forecast in the ledger with state id, model version, evidence cutoff |

The spec's honest expectation held: v0 sits near classical baselines on threshold accuracy
(behind climatology, ahead of random walk on CRPS), and the demo's differentiators — one state,
edits through the evidence pipeline, attributed timelines, receipts — are all live.

## At full capacity now (the loop is real end-to-end)

- **question → evidence → state → forecast → edit → recompute**, all seven components, one code path
  for CLI, API, jobs, and UI.
- Strict as-of discipline with ALFRED-style vintages — machine-verified (tensor rebuilt at an earlier
  cutoff is byte-identical on the overlap; unpublished CPI provably invisible).
- Counterfactuals are conditioning through the evidence pipeline: text → synthetic headline in the
  wire's own vocabulary → same encoder → same bucket assignment → injected at future steps →
  re-fused; numeric clamps pin real series and propagate through re-fusion (Brent-at-120 lifts the
  CPI and rate-path cards). Common random numbers make every delta signal, not sampling noise.
- Occlusion attribution with measured Δp per bucket/block/article; timelines narrated strictly from
  retrieved items (LLM adapter when a key is present, grounded templates otherwise).
- Continuous loop: `kaldun nightly` advances the world (simulated clock in sandbox, live feeds in
  production); `kaldun weekly` fine-tunes and deploys only behind a frozen-eval no-regression gate;
  ledger grades resolutions with Brier backfill.
- Receipts UI: calibration reliability plot, per-horizon Brier vs baselines, full forecast ledger.

## Known v0 limits (all hit during this build; each maps to a spec §6 scaling item)

1. **Text pathway strength.** The sandbox hashing encoder separates topics well but carries weak
   *semantic direction* — "ceasefire fails" vs "ceasefire holds" differ mostly through news-flow
   intensity, so edit polarity is thinner than edit presence. Two structural findings from this
   build carry to production: (a) if numerics fully reveal the latent driver same-day, training lets
   the news pathway go deaf — publication lags on risk indices plus cross-modal dropout fixed it;
   (b) the corpus must contain de-escalation vocabulary or easing edits are out-of-distribution.
   → §6.1: sentence-transformers (one config line, shipped), then unfreeze/fine-tune.
2. **Step processes under a Gaussian head.** Policy-rate and membership series need discrete-move
   modeling; v0 uses decode-grid quantization, a σ cap on step series, and median-smoothed move
   counting — serviceable guardrails, not the real thing. → §6.2: RSSM/state-space with
   discrete-event heads.
3. **Long-horizon dispersion.** Level decoding needed forecast-origin anchoring (residual decoding
   drift-spiraled without deeper multi-step training); isotonic calibration on ~1k validation points
   is plateau-heavy and is blended toward identity (shrink 0.65, annealed as the resolved-question
   ledger grows). → §6.4: rollout-level proper-score training (future-as-label) directly optimizes
   the quantity the board displays.
4. **Tail saturation.** Where the model is (over)confident, question deltas compress even when the
   decoded paths move — visible as small pp-moves on saturated cards while the fan overlay shifts.
   Same root as (3).
5. **Board data is synthetic here** (network-blocked sandbox): causal DGP with a ground-truth event
   log — which is what makes attribution-recovers-truth and edit-coherence *testable* in CI. The
   live connectors (ALFRED, EIA, yfinance, GDELT, RSS) ship in the same code path
   (`KALDUN_PANEL_SOURCE=live`), untested against the real endpoints from inside this sandbox.
6. **Ops swaps for the sandbox** (all config-reversible, prod files shipped): SQLite ↔
   Postgres+Timescale via `KALDUN_DB_URL`; in-process cache ↔ Redis; plain torch loop (Lightning
   unnecessary at 4×10⁵ params); slim JSON run-tracking (MLflow optional); market comparisons are
   seeded snapshots of the referenced Polymarket/Kalshi markets, refreshable from market APIs in
   live mode.

## What scaling adds, in the spec's order — nothing requires a rebuild

1. **Encoder** — flip `KALDUN_TEXT_BACKEND=sentence-transformers` (bge-small → bge-large on a GPU
   box); later unfreeze. Audio/video encoders enter the same fusion concatenation.
2. **State** — larger z, full RSSM (posterior/prior + KL) replacing the anchored closed-loop GRU;
   hourly steps. Fixes limits (2)–(4) at the root.
3. **Domains** — each new domain = a panel block + news buckets + auto-question templates feeding
   the *same* state (the registry, bucket anchors, and question templates are all data, not code).
4. **Training** — rollout-level outcome rewards on decoded forecasts; conditional rewards on
   assumption-supplied histories. The ledger already stores everything those losses need.
5. **Loop hardening** — the no-regression gate exists; add drift detection, contamination hygiene,
   canary deploys as cadence rises.
6. **Moat** — the four compounding assets are all being written from day one here: as-of evidence
   store, resolved-question corpus, state history, graded ledger.
