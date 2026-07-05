"""Edit coherence — the product claim: one edit moves every card from one state,
in causally consistent directions (checked against the generator's true graph)."""

import numpy as np

from kaldun.boardops import load_bucket_model
from kaldun.counterfactual.editor import build_plan


def _board_p(world, plan=None, key="baseline"):
    return {qid: a.p_raw for qid, a in
            world.engine.board_answers(plan=plan, scenario_id=None if plan is None else key,
                                       n_paths=96).items()}


def test_ceasefire_fails_moves_cards_coherently(world):
    e = world.engine
    plan = build_plan(e.settings, "assume the ceasefire fails", load_bucket_model(e))
    assert plan.injections, "edit must produce synthetic evidence"

    base = _board_p(world)
    edit = _board_p(world, plan, "t-ceasefire-fails")

    # oil complex up -> P(gas <= 3.70) must not rise
    assert edit["gas-3p70-by-july-31"] <= base["gas-3p70-by-july-31"] + 1e-9
    # CPI pressure up -> P(July CPI > 4.2) must not fall
    assert edit["cpi-july-above-4p2"] >= base["cpi-july-above-4p2"] - 1e-9
    # the edit must actually move the world somewhere
    deltas = [abs(edit[k] - base[k]) for k in base]
    assert max(deltas) > 0.01, f"edit produced no movement: {deltas}"


def test_brent_clamp_parses_and_conditions(world):
    e = world.engine
    plan = build_plan(e.settings, "brent at 130 for 2 months", load_bucket_model(e))
    assert plan.clamps and plan.clamps[0].series_id == "brent_spot"
    assert plan.clamps[0].value == 130.0

    base = _board_p(world)
    edit = _board_p(world, plan, "t-brent-clamp")
    assert edit["cpi-july-above-4p2"] >= base["cpi-july-above-4p2"] - 1e-9
    assert edit["gas-3p70-by-july-31"] <= base["gas-3p70-by-july-31"] + 1e-9


def test_opposite_edits_move_opposite(world):
    e = world.engine
    bm = load_bucket_model(e)
    fail = build_plan(e.settings, "assume the ceasefire fails", bm)
    hold = build_plan(e.settings, "assume a ceasefire agreement is reached", bm)
    base = _board_p(world)
    p_fail = _board_p(world, fail, "t-fail")
    p_hold = _board_p(world, hold, "t-hold")
    k = "gas-3p70-by-july-31"
    assert p_hold[k] >= p_fail[k], "ceasefire holding must make cheap gas at least as likely as it failing"
    if 0.05 < base[k] < 0.95:  # saturated counts can't separate opposite edits
        assert not np.isclose(p_hold[k], p_fail[k], atol=1e-4)
