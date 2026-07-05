"""The leak-proofing tests: features at day t must be identical no matter how much
future data exists, and vintage series must not be visible before publication."""

from datetime import timedelta

import numpy as np
import pandas as pd

from kaldun.data.asof import build_asof_tensor
from kaldun.data.ingest import load_bucket_days_from_db, load_panel_from_db


def test_features_invariant_to_future_data(world):
    """Rebuilding the tensor at an earlier cutoff yields byte-identical features
    on the overlapping window — nothing published later leaks backward."""
    s = world.settings
    panel = load_panel_from_db()
    bucket_days, names = load_bucket_days_from_db()
    early_cutoff = s.asof_date - timedelta(days=90)

    t_early = build_asof_tensor(
        panel=panel, bucket_days=bucket_days, bucket_names=names,
        world_start=s.world_start, cutoff=early_cutoff,
        train_end=s.train_end, embed_dim=s.embed_dim,
    )
    t_full = world.tensor
    n = len(t_early.dates)
    assert (t_full.dates[:n] == t_early.dates).all()
    np.testing.assert_array_equal(t_early.X, t_full.X[:n])
    np.testing.assert_array_equal(t_early.levels, t_full.levels[:n])
    np.testing.assert_array_equal(t_early.bucket_emb, t_full.bucket_emb[:n])


def test_monthly_vintage_lag(world):
    """Between a month's end and its publication day, features must still show the
    prior month's print (ALFRED-style discipline)."""
    panel = load_panel_from_db()
    cpi = panel[panel.series_id == "cpi_headline_yoy"].sort_values("obs_date")
    cpi = cpi[cpi.published_at <= world.settings.asof_date]  # the DB also holds the
    # generator's hidden future (grading only); probe within the published world
    row = cpi.iloc[-8]  # a fully-published month, away from edges
    obs_end, published = row.obs_date, row.published_at
    probe = obs_end + timedelta(days=3)  # after month end, before the ~13th pub day
    assert probe < published

    t = world.tensor
    i = t.index_of(probe)
    j = t.series_ids.index("cpi_headline_yoy")
    visible = t.levels[i, j]
    prev_value = cpi[cpi.obs_date < obs_end].iloc[-1].value
    assert visible == prev_value, "unpublished CPI print leaked into features"
    i_pub = t.index_of(published + timedelta(days=1))
    assert t.levels[i_pub, j] == row.value


def test_norm_stats_fit_on_train_only(world):
    t = world.tensor
    train_mask = np.asarray(t.dates <= pd.Timestamp(world.settings.train_end))
    j = t.series_ids.index("brent_spot")
    lv = np.log(t.levels[:, j])
    np.testing.assert_allclose(t.norm["lvl_mean"][j], lv[train_mask].mean(), rtol=1e-6)


def test_no_future_dates_in_tensor(world):
    assert world.tensor.dates[-1].date() <= world.settings.asof_date


def test_autogen_outcomes_resolved_only_in_past(world):
    qdf = world.qdf
    resolved = qdf[qdf.resolved]
    horizon = pd.to_datetime(resolved.origin_date) + pd.to_timedelta(resolved.horizon_days, unit="D")
    assert (horizon.dt.date <= world.settings.asof_date).all()
