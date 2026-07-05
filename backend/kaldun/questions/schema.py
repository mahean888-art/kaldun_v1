"""Resolution rules: a small, auditable DSL binding questions to panel variables.

Two evaluators, strictly separated:
  * eval_on_truth  — grades against realized history (the ledger's judge)
  * eval_on_paths  — counts sampled rollout paths where the condition holds
                     (spec §1.3: threshold questions answered by counting rollouts)

path_lag_days encodes publication lag on the model side: the model forecasts the
*published* series, so a July CPI window is evaluated on paths ~13 days later,
when the July print becomes visible. Truth grading uses observation dates.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
from pydantic import BaseModel

AGGS = [
    "value_at",  # series value on window_end
    "min_in_window", "max_in_window",
    "abs_change",  # |v(window_end) - v(window_start)|
    "hike_count", "cut_count",  # weekly-resampled steps larger than half a 25bp move
    "consec_neg_quarters",  # two consecutive calendar quarters with mean < 0 (recession rule)
    "membership_drop",  # value_at(window_start) - min_in_window
]

STEP = 0.125  # half of a 25bp policy step — separates real moves from decoder noise


class ResolutionRule(BaseModel):
    series_id: str
    agg: str
    window_start: date
    window_end: date
    comparator: str  # ">" | ">=" | "<" | "<="
    threshold: float
    path_lag_days: int = 0  # publication lag applied when evaluating on rolled paths

    def describe(self) -> str:
        return (
            f"{self.agg}({self.series_id}, {self.window_start}..{self.window_end}) "
            f"{self.comparator} {self.threshold}"
        )


def _step_smooth(v: np.ndarray) -> np.ndarray:
    """Rolling median before counting discrete policy moves: a true 25bp step survives
    an 11-day median unchanged, mean-zero decoder noise does not. Applied identically
    to realized history and rolled paths, so both evaluators share semantics."""
    if len(v) < 5:
        return v
    return pd.Series(v).rolling(11, center=True, min_periods=1).median().to_numpy()


def _cmp(v: float | np.ndarray, comparator: str, thr: float):
    if comparator == ">":
        return v > thr
    if comparator == ">=":
        return v >= thr
    if comparator == "<":
        return v < thr
    if comparator == "<=":
        return v <= thr
    raise ValueError(f"unknown comparator {comparator}")


def _aggregate(values: np.ndarray, dates: pd.DatetimeIndex, rule: ResolutionRule,
               ws: pd.Timestamp, we: pd.Timestamp) -> float:
    m = (dates >= ws) & (dates <= we)
    if not m.any():
        return float("nan")
    v = values[np.asarray(m)]
    dd = dates[np.asarray(m)]
    if rule.agg == "value_at":
        return float(v[-1])
    if rule.agg == "min_in_window":
        return float(np.min(v))
    if rule.agg == "max_in_window":
        return float(np.max(v))
    if rule.agg == "abs_change":
        vs = _step_smooth(v)
        return float(abs(vs[-1] - vs[0]))
    if rule.agg in ("hike_count", "cut_count"):
        wk = pd.Series(_step_smooth(v), index=dd).resample("W-FRI").last().dropna().to_numpy()
        dv = np.diff(wk)
        return float((dv > STEP).sum() if rule.agg == "hike_count" else (dv < -STEP).sum())
    if rule.agg == "consec_neg_quarters":
        qs = pd.Series(v, index=dd).resample("QE").mean().to_numpy()
        pairs = [int(a and b) for a, b in zip(qs < 0, qs[1:] < 0, strict=False)]
        return float(max(pairs, default=0))
    if rule.agg == "membership_drop":
        return float(v[0] - np.min(v))
    raise ValueError(f"unknown agg {rule.agg}")


def eval_on_truth(rule: ResolutionRule, truth: pd.DataFrame, today: date) -> bool | None:
    """None while the window hasn't completed (question still open)."""
    if today < rule.window_end:
        return None
    vals = truth[rule.series_id].to_numpy()
    agg = _aggregate(vals, truth.index, rule, pd.Timestamp(rule.window_start), pd.Timestamp(rule.window_end))
    if not np.isfinite(agg):
        return None
    return bool(_cmp(agg, rule.comparator, rule.threshold))


def eval_on_paths(
    rule: ResolutionRule,
    history_vals: np.ndarray,  # published history for rule.series_id (aligned to history_dates)
    history_dates: pd.DatetimeIndex,
    path_vals: np.ndarray,  # (P, H) decoded future levels for rule.series_id
    path_dates: pd.DatetimeIndex,
) -> np.ndarray:
    """Boolean outcome per sampled path; the published-history prefix is shared."""
    lag = timedelta(days=rule.path_lag_days)
    ws = pd.Timestamp(rule.window_start + lag)
    we = pd.Timestamp(rule.window_end + lag)

    hist_m = np.asarray((history_dates >= ws) & (history_dates <= we))
    fut_m = np.asarray((path_dates >= ws) & (path_dates <= we))
    dates = history_dates[hist_m].append(path_dates[fut_m])
    hist = history_vals[hist_m]

    out = np.zeros(path_vals.shape[0], dtype=bool)
    for p in range(path_vals.shape[0]):
        series = np.concatenate([hist, path_vals[p, fut_m]])
        agg = _aggregate(series, dates, rule, ws, we)
        out[p] = bool(np.isfinite(agg)) and bool(_cmp(agg, rule.comparator, rule.threshold))
    return out
