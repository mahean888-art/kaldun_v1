"""Backtest + calibration (spec §1.7/§2): rollout-count probabilities over
validation/test origins, isotonic calibration per horizon bucket (fit on
validation only), frozen-eval metrics against classical baselines, reliability
bins for the calibration plot, and a CRPS spot-check via properscoring.
"""

from __future__ import annotations

import json
from datetime import timedelta

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.isotonic import IsotonicRegression

from kaldun.config import Settings
from kaldun.data.asof import AsOfTensor
from kaldun.data.ingest import load_tensor_artifact, load_truth
from kaldun.data.panel.registry import REGISTRY_BY_ID
from kaldun.model.baselines import ThresholdBaselines
from kaldun.model.core import WorldModel, load_model
from kaldun.model.rollout import RolloutSpec, rollout

HORIZON_BUCKETS = [(0, 14, "2w"), (15, 45, "1m"), (46, 120, "3m"), (121, 400, "6m+")]


def bucket_of(h: int) -> str:
    for lo, hi, name in HORIZON_BUCKETS:
        if lo <= h <= hi:
            return name
    return HORIZON_BUCKETS[-1][2]


def _series_path_lag(series_id: str) -> int:
    freq = REGISTRY_BY_ID[series_id].freq
    return 13 if freq == "M" else (5 if freq == "W" else 0)


def backtest(settings: Settings, model: WorldModel, tensor: AsOfTensor, n_paths: int = 160) -> pd.DataFrame:
    qdf = pd.read_parquet(settings.artifacts_dir / "questions_auto.parquet")
    qdf = qdf[qdf.resolved & (pd.DatetimeIndex(qdf.origin_date) > pd.Timestamp(settings.train_end))]
    base = ThresholdBaselines(tensor, settings.train_end)

    X = torch.from_numpy(tensor.X)
    Bemb = torch.from_numpy(tensor.bucket_emb)
    Bn = torch.from_numpy(tensor.bucket_n)
    with torch.no_grad():
        Z = model.filter_sequence(X, Bemb, Bn)

    sidx = {s: i for i, s in enumerate(tensor.series_ids)}
    rows = []
    for oi, grp in qdf.groupby("origin_idx"):
        oi = int(oi)
        max_target = max(
            pd.Timestamp(r.origin_date) + timedelta(days=int(r.horizon_days) + _series_path_lag(r.series_id))
            for r in grp.itertuples()
        )
        horizon_bd = int(np.busday_count(tensor.dates[oi].date(), max_target.date())) + 3
        res = rollout(
            model, tensor, Z[oi], oi,
            RolloutSpec(horizon_bdays=horizon_bd, n_paths=n_paths, seed=settings.seed + oi),
        )
        for r in grp.itertuples():
            target = pd.Timestamp(r.origin_date) + timedelta(
                days=int(r.horizon_days) + _series_path_lag(r.series_id)
            )
            hi = min(int(res.dates.searchsorted(target)), len(res.dates) - 1)
            vals = res.levels[r.series_id][:, hi]
            hits = vals > r.threshold if r.comparator == ">" else vals <= r.threshold
            p_raw = float((hits.sum() + 1) / (n_paths + 2))
            cur = float(tensor.levels[oi, sidx[r.series_id]])
            rows.append(
                {
                    "qid": r.qid, "origin_date": r.origin_date, "series_id": r.series_id,
                    "horizon_days": int(r.horizon_days), "hbucket": bucket_of(int(r.horizon_days)),
                    "p_raw": p_raw,
                    "p_clim": base.climatology(r.series_id, cur, int(r.horizon_days), r.comparator, r.threshold),
                    "p_rw": base.rw_gauss(r.series_id, cur, int(r.horizon_days), r.comparator, r.threshold),
                    "outcome": bool(r.outcome),
                    "split": "test" if pd.Timestamp(r.origin_date) > pd.Timestamp(settings.val_end) else "val",
                }
            )
    return pd.DataFrame(rows)


def fit_calibrators(bt: pd.DataFrame) -> dict[str, IsotonicRegression]:
    cals: dict[str, IsotonicRegression] = {}
    val = bt[bt.split == "val"]
    for _, _, name in HORIZON_BUCKETS:
        sub = val[val.hbucket == name]
        if len(sub) >= 30:
            iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
            iso.fit(sub.p_raw.to_numpy(), sub.outcome.astype(float).to_numpy())
            cals[name] = iso
    return cals


SHRINK = 0.65  # blend toward identity: with ~1k validation points the isotonic fit is
# plateau-heavy and collapses distinct rollout counts onto single steps, destroying the
# board's resolution; the blend keeps monotone correction while preserving movement.
# Shrinks toward 0 as the resolved-question ledger grows (continuous loop).


def apply_calibration(cals: dict, p_raw: float, horizon_days: int) -> float:
    iso = cals.get(bucket_of(horizon_days))
    if iso is None:
        return float(p_raw)
    mapped = float(iso.predict([p_raw])[0])
    return float(np.clip((1 - SHRINK) * mapped + SHRINK * p_raw, 0.01, 0.99))


def _brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(((p - y) ** 2).mean())


def _logloss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def build_report(bt: pd.DataFrame, cals: dict) -> dict:
    bt = bt.copy()
    bt["p_cal"] = [apply_calibration(cals, p, h) for p, h in zip(bt.p_raw, bt.horizon_days, strict=True)]
    report: dict = {"splits": {}}
    for split in ("val", "test"):
        sub = bt[bt.split == split]
        y = sub.outcome.astype(float).to_numpy()
        entry = {
            "n": int(len(sub)),
            "brier_raw": round(_brier(sub.p_raw.to_numpy(), y), 4),
            "brier_cal": round(_brier(sub.p_cal.to_numpy(), y), 4),
            "brier_climatology": round(_brier(sub.p_clim.to_numpy(), y), 4),
            "brier_random_walk": round(_brier(sub.p_rw.to_numpy(), y), 4),
            "logloss_cal": round(_logloss(sub.p_cal.to_numpy(), y), 4),
            "base_rate": round(float(y.mean()), 4),
            "by_horizon": {},
        }
        for _, _, name in HORIZON_BUCKETS:
            hsub = sub[sub.hbucket == name]
            if len(hsub) < 10:
                continue
            hy = hsub.outcome.astype(float).to_numpy()
            entry["by_horizon"][name] = {
                "n": int(len(hsub)),
                "brier_cal": round(_brier(hsub.p_cal.to_numpy(), hy), 4),
                "brier_climatology": round(_brier(hsub.p_clim.to_numpy(), hy), 4),
                "brier_random_walk": round(_brier(hsub.p_rw.to_numpy(), hy), 4),
            }
        report["splits"][split] = entry

    # reliability bins (the calibration plot): val+test, calibrated probabilities
    bins = np.linspace(0, 1, 11)
    which = np.digitize(bt.p_cal, bins[1:-1])
    rel = []
    for b in range(10):
        m = which == b
        if m.sum() >= 5:
            rel.append(
                {
                    "bin_mid": round(float((bins[b] + bins[b + 1]) / 2), 2),
                    "p_mean": round(float(bt.p_cal[m].mean()), 4),
                    "obs_rate": round(float(bt.outcome[m].mean()), 4),
                    "n": int(m.sum()),
                }
            )
    report["reliability"] = rel
    return report


def crps_spot_check(settings: Settings, model: WorldModel, tensor: AsOfTensor, truth: pd.DataFrame) -> dict:
    """CRPS of the 30-day Brent ensemble on test origins (properscoring)."""
    import properscoring as ps

    X = torch.from_numpy(tensor.X)
    with torch.no_grad():
        Z = model.filter_sequence(X, torch.from_numpy(tensor.bucket_emb), torch.from_numpy(tensor.bucket_n))
    test_start = tensor.dates.searchsorted(pd.Timestamp(settings.val_end)) + 1
    origins = list(range(int(test_start), len(tensor.dates) - 30, 10))
    scores, rw_scores = [], []
    truth_b = truth["brent_spot"].reindex(pd.date_range(truth.index[0], truth.index[-1])).ffill()
    for oi in origins:
        res = rollout(model, tensor, Z[oi], oi,
                      RolloutSpec(horizon_bdays=22, n_paths=128, seed=settings.seed + 7 * oi))
        target_day = res.dates[-1]
        realized = float(truth_b.loc[target_day])
        ens = res.levels["brent_spot"][:, -1]
        scores.append(float(ps.crps_ensemble(realized, ens)))
        cur = float(tensor.levels[oi, tensor.series_ids.index("brent_spot")])
        rw_scores.append(abs(realized - cur))  # CRPS of a point forecast = MAE
    return {
        "n_origins": len(origins),
        "crps_model_brent_30d": round(float(np.mean(scores)), 3),
        "mae_random_walk_brent_30d": round(float(np.mean(rw_scores)), 3),
    }


def run_backtest(settings: Settings) -> dict:
    tensor = load_tensor_artifact(settings)
    model, version, _ = load_model(settings.artifacts_dir / "model_v0.pt")
    truth = load_truth(settings)

    bt = backtest(settings, model, tensor)
    cals = fit_calibrators(bt)
    report = build_report(bt, cals)
    report["crps"] = crps_spot_check(settings, model, tensor, truth)
    report["model_version"] = version

    # frozen eval set, versioned (spec: eval sets in versioned parquet)
    bt.to_parquet(settings.eval_dir / f"backtest_{version}.parquet")
    joblib.dump(cals, settings.artifacts_dir / "calibrators.joblib")
    (settings.artifacts_dir / "calibration_report.json").write_text(json.dumps(report, indent=1))
    return report
