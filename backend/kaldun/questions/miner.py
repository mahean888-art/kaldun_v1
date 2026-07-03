"""Question miner (spec §1.6): fill the board to 12-15 daily propositions,
ranked by expected belief-state impact — roll both resolutions of a candidate
(partition the shared rollout set by its outcome) and measure how far the
pinned board questions move between the two conditional worlds.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from kaldun.data.asof import AsOfTensor
from kaldun.data.panel.registry import REGISTRY_BY_ID
from kaldun.questions.schema import ResolutionRule

MINE_SERIES = [
    "brent_spot", "gasoline_retail", "cpi_headline_yoy", "fed_funds_target",
    "ust_10y", "dxy", "ovx", "unemployment", "sp500", "eia_crude_inv",
]
MINE_HORIZONS = [30, 90]


@dataclass
class MinedQuestion:
    id: str
    text: str
    category: str
    rule: ResolutionRule
    horizon_date: date
    impact: float
    p_yes: float


_CATEGORY = {"energy": "Energy", "risk": "Energy", "macro": "Macro", "policy": "Policy", "market": "Macro"}


def candidate_rules(tensor: AsOfTensor, today: date, vol: dict, rng: np.random.Generator) -> list[dict]:
    sidx = {s: i for i, s in enumerate(tensor.series_ids)}
    ti = tensor.index_of(today)
    out = []
    for s in MINE_SERIES:
        cur = float(tensor.levels[ti, sidx[s]])
        for h in MINE_HORIZONS:
            for delta, comparator in [(0.5, ">"), (-0.5, "<=")]:
                thr = cur + delta * vol.get((s, h), abs(cur) * 0.03 + 1e-3)
                end = today + timedelta(days=h)
                spec = REGISTRY_BY_ID[s]
                word = "be above" if comparator == ">" else "be at or below"
                thr_s = f"{thr:,.2f}" if abs(thr) < 100 else f"{thr:,.0f}"
                out.append(
                    {
                        "id": f"mined-{s.replace('_', '-')}-{h}d-{'up' if delta > 0 else 'dn'}",
                        "text": f"Will {spec.name} {word} {thr_s} {spec.unit} on {end.isoformat()}?",
                        "category": _CATEGORY[spec.block],
                        "rule": ResolutionRule(
                            series_id=s, agg="value_at",
                            window_start=today + timedelta(days=1), window_end=end,
                            comparator=comparator, threshold=thr,
                            path_lag_days=13 if spec.freq == "M" else (5 if spec.freq == "W" else 0),
                        ),
                        "horizon_date": end,
                    }
                )
    rng.shuffle(out)
    return out


def rank_by_belief_impact(
    candidates: list[dict],
    candidate_outcomes: dict[str, np.ndarray],  # candidate id -> bool per shared rollout path
    pinned_outcomes: dict[str, np.ndarray],  # pinned question id -> bool per shared rollout path
    top_n: int = 8,
) -> list[MinedQuestion]:
    """Impact = sum over pinned questions of |P(pinned | cand YES) - P(pinned | cand NO)|."""
    mined: list[MinedQuestion] = []
    for c in candidates:
        yes = candidate_outcomes[c["id"]]
        n_yes = int(yes.sum())
        n = len(yes)
        p_yes = n_yes / max(n, 1)
        if p_yes < 0.08 or p_yes > 0.92:  # near-certain candidates carry no tension
            continue
        impact = 0.0
        for outcomes in pinned_outcomes.values():
            p_if_yes = float(outcomes[yes].mean()) if n_yes else 0.0
            p_if_no = float(outcomes[~yes].mean()) if n_yes < n else 0.0
            impact += abs(p_if_yes - p_if_no)
        mined.append(
            MinedQuestion(
                id=c["id"], text=c["text"], category=c["category"], rule=c["rule"],
                horizon_date=c["horizon_date"], impact=round(impact, 4), p_yes=p_yes,
            )
        )
    mined.sort(key=lambda m: -m.impact)
    return mined[:top_n]
