"""Causal-world sanity: the generator's graph must have the signs the demo relies on."""

import numpy as np
import pandas as pd


def test_ranges_sane(world):
    t = world.truth
    asof = t.loc[: pd.Timestamp(world.settings.asof_date)].iloc[-1]
    assert 40 < asof["brent_spot"] < 140
    assert 2.0 < asof["gasoline_retail"] < 5.5
    assert 0 < asof["cpi_headline_yoy"] < 8
    assert 0 <= asof["fed_funds_target"] < 8


def test_geopolitics_moves_oil(world):
    import json

    events = json.loads((world.settings.artifacts_dir / "events.json").read_text())
    geo = [e for e in events if e["kind"] == "geo" and e["magnitude"] > 0.5]
    assert geo, "world must contain geopolitical shocks"
    t = world.truth
    moves = []
    for e in geo:
        d = pd.Timestamp(e["date"])
        if d - pd.Timedelta(days=30) < t.index[0] or d + pd.Timedelta(days=15) > t.index[-1]:
            continue
        before = t.loc[: d - pd.Timedelta(days=3), "brent_spot"].iloc[-1]
        after = t.loc[d + pd.Timedelta(days=10):, "brent_spot"].iloc[0]
        moves.append(after / before - 1)
    assert np.mean(moves) > 0.01, f"geo shocks should lift Brent on average, got {moves}"


def test_gasoline_follows_brent(world):
    t = world.truth
    corr = t["gasoline_retail"].corr(t["brent_spot"].rolling(10).mean())
    assert corr > 0.9


def test_cpi_energy_passthrough(world):
    t = world.truth
    gas_yoy = t["gasoline_retail"].pct_change(252)
    corr = t["cpi_energy_yoy"].corr(gas_yoy * 100)
    assert corr > 0.6  # tanh pass-through saturates at 2020-21 base-effect extremes


def test_news_tied_to_events(world):
    from sqlalchemy import select

    from kaldun.db import NewsItem, session_scope

    with session_scope() as s:
        n_ev = len(s.execute(select(NewsItem).where(NewsItem.event_id.isnot(None))).scalars().all())
    assert n_ev > 30, "event-driven articles must exist for attribution to find"
