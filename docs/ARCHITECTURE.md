# Architecture

```
                       ┌────────────────────────────────────────────────────────┐
 GDELT/RSS ──────┐     │                     nightly loop                       │
 (synthetic wire)│     ▼                                                        │
   articles ─ embed ─ buckets ─┐                                                │
                               ├─ fusion MLP ─▶ o_t ─▶ GRU ─▶ z_t ── stored ────┤
 ALFRED/EIA/yfinance ─┐        │   (trained)            (latent world state)    │
 (synthetic panel) ───┴ as-of ─┘                            │                   │
                      tensor                    ┌───────────┴──────────┐        │
                                                ▼                      ▼        │
                                       stochastic rollouts      proposition     │
                                       ẑ→x̂→re-fuse→ẑ (CRN)        head          │
                                                │                      │        │
                              ┌─────────────────┼──────────────┐       │        │
                              ▼                 ▼              ▼       ▼        │
                        observation      threshold counting  fan   free-text    │
                        decoding         over sampled paths charts  answers     │
                              │                 │                               │
                    occlusion Δp        isotonic calibration                    │
                    (timeline)          (per horizon, val-fit)                  │
                              └────────────┬───┘                                │
                                           ▼                                    │
                                    board + ledger ◀── weekly gated fine-tune ──┘
                                           ▲
              counterfactual editor ───────┘
              text → synthetic evidence → same encoder → injected into rollouts
              numeric → clamps inside rollouts
```

## Design decisions worth knowing

**Closed-loop rollouts through the real encoder.** A rollout step decodes x̂ ~ N(μ(z), σ(z)),
optionally applies clamps/injections, re-fuses through the same fusion MLP, and steps the same
GRU cell. This makes counterfactual conditioning first-class: numeric clamps and injected
evidence enter exactly where real observations do.

**No-news future + bucket dropout.** Rollouts assume no *new* news (bucket slots zero) unless a
scenario injects some. Training applies random bucket dropout, which makes (a) no-news rollouts
and (b) occlusion-masked inputs in-distribution by construction. Modeling the news process itself
is a scaling item (spec §6: full RSSM).

**Common random numbers everywhere.** Board, attribution and scenarios share the rollout seed, so
a Δp is the effect of the masked/injected input, not sampling noise.

**Publication-lag semantics on both sides.** Features only see rows with `published_at ≤ t`
(ALFRED-style vintages). Rolled paths are forecasts of the *published* series, so rules carry
`path_lag_days` — a July CPI window is evaluated on paths ~13 days later, when the print exists.

**The proposition head is a readout.** It takes (z, question embedding, horizon, structured
numerics). The structured numerics — threshold gap in h-day-volatility units, direction — carry
what hashing text embeddings cannot (numbers); with real sentence-transformer embeddings the same
interface holds. Board threshold questions use rollout counting as primary; the head answers
free-text.

**Zero-shot bucket anchors.** Articles are assigned to topic buckets by cosine to anchor
embeddings built from each topic's vocabulary — the "clustering + zero-shot labels" of the spec,
robust to templated wire copy. Verified against the synthetic generator's ground-truth labels
(94% on signal topics).

**One database.** SQLAlchemy models run unchanged on SQLite (sandbox) and Postgres+Timescale
(docker-compose). Embeddings are float32 blobs; pgvector migration notes in `infra/postgres-init.sql`.

## Repo map

See README table. Everything the UI shows goes through `boardops.py` → `engine.py`; the CLI and
jobs reuse the same functions — one code path.
