"""The demo board: six pinned questions on one shared causal chain.

OPEC/geopolitics -> oil & shipping risk -> gasoline -> CPI -> Fed path -> recession risk.
Market comparison values are seeded snapshots of the referenced Polymarket/Kalshi
markets (labeled as such in the UI); in live mode they refresh from market APIs.
"""

from __future__ import annotations

from datetime import date

from kaldun.questions.schema import ResolutionRule

PINNED: list[dict] = [
    {
        "id": "fed-hold-july-2026",
        "text": "Will the Fed leave rates unchanged at the July 2026 meeting?",
        "category": "Policy",
        "kind": "threshold",
        "rule": ResolutionRule(
            series_id="fed_funds_target", agg="abs_change",
            window_start=date(2026, 7, 24), window_end=date(2026, 7, 31),
            comparator="<", threshold=0.125,
        ),
        "horizon_date": date(2026, 7, 31),
        "market_prob": 0.72,
        "market_source": "Polymarket · Fed decision in July (seeded snapshot)",
    },
    {
        "id": "cpi-july-above-4p2",
        "text": "Will July 2026 CPI (YoY) print above 4.2%?",
        "category": "Macro",
        "kind": "threshold",
        "rule": ResolutionRule(
            series_id="cpi_headline_yoy", agg="value_at",
            window_start=date(2026, 7, 1), window_end=date(2026, 7, 31),
            comparator=">", threshold=4.2, path_lag_days=13,
        ),
        "horizon_date": date(2026, 8, 13),  # publication of the July print
        "market_prob": 0.45,
        "market_source": "Polymarket · July inflation (seeded snapshot)",
    },
    {
        "id": "gas-3p70-by-july-31",
        "text": "Will U.S. retail gasoline hit $3.70/gal or lower by July 31, 2026?",
        "category": "Energy",
        "kind": "threshold",
        "rule": ResolutionRule(
            series_id="gasoline_retail", agg="min_in_window",
            window_start=date(2026, 7, 3), window_end=date(2026, 7, 31),
            comparator="<=", threshold=3.70,
        ),
        "horizon_date": date(2026, 7, 31),
        "market_prob": 0.50,
        "market_source": "Polymarket · gas price by end of July (seeded snapshot)",
    },
    {
        "id": "fed-hike-in-2026",
        "text": "Will the Fed hike at least once before Dec 31, 2026?",
        "category": "Policy",
        "kind": "threshold",
        "rule": ResolutionRule(
            series_id="fed_funds_target", agg="hike_count",
            window_start=date(2026, 1, 1), window_end=date(2026, 12, 31),
            comparator=">=", threshold=1.0,
        ),
        "horizon_date": date(2026, 12, 31),
        "market_prob": 0.30,
        "market_source": "Polymarket · Fed rate hike in 2026 (seeded snapshot)",
    },
    {
        "id": "us-recession-2026",
        "text": "Will the U.S. enter a recession in 2026?",
        "category": "Regime",
        "kind": "threshold",
        "rule": ResolutionRule(
            series_id="gdp_nowcast", agg="consec_neg_quarters",
            window_start=date(2026, 1, 1), window_end=date(2026, 12, 31),
            comparator=">=", threshold=1.0, path_lag_days=3,
        ),
        "horizon_date": date(2026, 12, 31),
        "market_prob": 0.17,
        "market_source": "Kalshi · US recession in 2026 (seeded snapshot)",
    },
    {
        "id": "opec-exit-2026",
        "text": "Will another country leave OPEC in 2026?",
        "category": "Energy",
        "kind": "threshold",
        "rule": ResolutionRule(
            series_id="opec_members", agg="membership_drop",
            window_start=date(2026, 1, 1), window_end=date(2026, 12, 31),
            comparator=">=", threshold=0.5,
        ),
        "horizon_date": date(2026, 12, 31),
        "market_prob": 0.12,
        "market_source": "Polymarket · OPEC membership (seeded snapshot)",
    },
]
