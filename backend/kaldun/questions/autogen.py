"""Auto-generated threshold corpus (spec §2.1): the resolved-question bottleneck, solved.

For historical origin dates x panel variables x thresholds x horizons, generate
"will X exceed T by D?" and resolve it from the panel itself. States are built
strictly as-of, so the corpus is leak-proof by construction. Thresholds are set
at the origin's *published* value +/- fractions of the train-window h-day change
volatility, so questions are genuinely uncertain at ask time.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from kaldun.config import Settings
from kaldun.data.asof import AsOfTensor
from kaldun.data.panel.registry import REGISTRY_BY_ID

KEY_SERIES = [
    "brent_spot", "gasoline_retail", "cpi_headline_yoy", "cpi_core_yoy",
    "fed_funds_target", "ust_10y", "spread_2s10s", "dxy",
    "unemployment", "ovx", "eia_crude_inv", "sp500",
]
HORIZONS = [7, 30, 90, 180]  # calendar days
DELTAS = [-1.0, -0.4, 0.4, 1.0]  # in units of h-day change volatility

_PHRASES = [
    ("Will {name} be above {thr} {unit} on {date}?", ">"),
    ("Will {name} exceed {thr} {unit} by {date}?", ">"),
    ("Will {name} be at or below {thr} {unit} on {date}?", "<="),
    ("Will {name} stay under {thr} {unit} through {date}?", "<="),
]


def _fmt(v: float) -> str:
    return f"{v:,.2f}" if abs(v) < 100 else f"{v:,.0f}"


def generate_questions(settings: Settings, tensor: AsOfTensor, truth: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(settings.seed + 2)
    sidx = {s: i for i, s in enumerate(tensor.series_ids)}
    start = 260  # need a year of history behind each origin
    origins = list(range(start, len(tensor.dates) - 5, 5))

    # h-day change volatility per (series, horizon), train window only
    train_mask = tensor.dates <= pd.Timestamp(settings.train_end)
    vol: dict[tuple[str, int], float] = {}
    for s in KEY_SERIES:
        tv = truth[s].reindex(tensor.dates).ffill().to_numpy()
        for h in HORIZONS:
            hb = max(1, int(h * 5 / 7))  # calendar -> business days
            d = tv[hb:] - tv[:-hb]
            d = d[train_mask[hb:]]
            vol[(s, h)] = float(np.nanstd(d)) or 1e-3

    truth_grid = truth.reindex(pd.date_range(truth.index[0], truth.index[-1])).ffill()

    rows = []
    qn = 0
    for oi in origins:
        odate = tensor.dates[oi].date()
        for s in KEY_SERIES:
            for h in rng.choice(HORIZONS, size=2, replace=False):
                h = int(h)
                target = odate + timedelta(days=h)
                if pd.Timestamp(target) > truth_grid.index[-1]:
                    continue
                cur = float(tensor.levels[oi, sidx[s]])
                delta = float(rng.choice(DELTAS))
                thr = cur + delta * vol[(s, h)]
                phrase, comparator = _PHRASES[int(rng.integers(0, len(_PHRASES)))]
                spec = REGISTRY_BY_ID[s]
                text = phrase.format(name=spec.name, thr=_fmt(thr), unit=spec.unit, date=target.isoformat())
                realized = float(truth_grid.loc[pd.Timestamp(target), s])
                outcome = realized > thr if comparator == ">" else realized <= thr
                resolved = target <= settings.asof_date
                qn += 1
                rows.append(
                    {
                        "qid": f"auto_{qn:06d}", "origin_date": odate, "series_id": s,
                        "horizon_days": h, "threshold": thr, "comparator": comparator,
                        "text": text, "outcome": bool(outcome), "resolved": bool(resolved),
                        "origin_idx": oi,
                        # structured numerics for the proposition head: text embeddings
                        # carry semantics, these carry the part text can't (the number)
                        "thr_gap": float(np.clip(delta, -4.0, 4.0)),
                        "direction": 1.0 if comparator == ">" else -1.0,
                    }
                )

    df = pd.DataFrame(rows)
    df.to_parquet(settings.artifacts_dir / "questions_auto.parquet")
    return df
