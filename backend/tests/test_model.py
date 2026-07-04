"""Rollout engine invariants: shapes, common-random-number determinism, clamps."""

import numpy as np

from kaldun.model.rollout import Clamp, Injection, RolloutSpec, rollout


def _roll(world, seed=123, **kw):
    e = world.engine
    spec = RolloutSpec(horizon_bdays=40, n_paths=64, seed=seed, **kw)
    return rollout(e.model, e.tensor, e.Z[e.current_idx], e.current_idx, spec)


def test_shapes(world):
    r = _roll(world)
    assert r.levels["brent_spot"].shape == (64, 40)
    assert len(r.dates) == 40
    assert set(r.levels) == set(world.tensor.series_ids)


def test_crn_determinism(world):
    a = _roll(world, seed=7)
    b = _roll(world, seed=7)
    np.testing.assert_array_equal(a.levels["brent_spot"], b.levels["brent_spot"])
    c = _roll(world, seed=8)
    assert not np.array_equal(a.levels["brent_spot"], c.levels["brent_spot"])


def test_levels_finite_and_sane(world):
    r = _roll(world)
    b = r.levels["brent_spot"]
    assert np.isfinite(b).all()
    assert (b > 5).all() and (b < 500).all()


def test_clamp_pins_series(world):
    r = _roll(world, clamps=[Clamp(series_id="brent_spot", value=120.0, start_offset=1, end_offset=20)])
    b = r.levels["brent_spot"]
    np.testing.assert_allclose(b[:, :20], 120.0, rtol=1e-4)
    assert not np.allclose(b[:, 30:], 120.0, rtol=1e-3)  # free after the clamp window


def test_clamp_propagates_downstream(world):
    """The clamp must condition the state: pinned-high Brent lifts gasoline vs baseline."""
    base = _roll(world, seed=11)
    high = _roll(world, seed=11, clamps=[Clamp(series_id="brent_spot", value=130.0, end_offset=40)])
    assert high.levels["gasoline_retail"][:, -5:].mean() > base.levels["gasoline_retail"][:, -5:].mean()


def test_injection_moves_paths_via_crn(world):
    """Injected evidence with the same seed: any difference is the injection."""
    e = world.engine
    from kaldun.boardops import load_bucket_model
    from kaldun.data.news.synthetic import headline_for_edit
    from kaldun.encoder.text import get_text_encoder

    headline, _ = headline_for_edit("ceasefire", +1)
    emb = get_text_encoder(e.settings).encode([headline])[0]
    bm = load_bucket_model(e)
    bucket = int(bm.assign(emb.reshape(1, -1))[0])
    base = _roll(world, seed=21)
    inj = _roll(world, seed=21,
                injections=[Injection(bucket_id=bucket, embedding=emb, count=4.0, end_offset=10)])
    assert not np.allclose(base.levels["brent_spot"], inj.levels["brent_spot"])
