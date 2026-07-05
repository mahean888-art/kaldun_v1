"""Ledger grading: resolutions land, Brier scores backfill."""

import json
from datetime import timedelta

import numpy as np

from kaldun.db import Question, session_scope
from kaldun.engine import Answer
from kaldun.ledger.ledger import ledger_rows, resolve_due, write_forecast
from kaldun.questions.schema import ResolutionRule


def test_resolution_grades_forecasts(world):
    s = world.settings
    asof = s.asof_date
    j = world.tensor.series_ids.index("brent_spot")
    past_level = float(world.tensor.levels[world.tensor.index_of(asof - timedelta(days=40)), j])

    rule = ResolutionRule(
        series_id="brent_spot", agg="value_at",
        window_start=asof - timedelta(days=40), window_end=asof - timedelta(days=5),
        comparator=">", threshold=past_level - 50.0,  # trivially true
    )
    qid = "test-resolved-question"
    with session_scope() as db:
        db.add(Question(id=qid, text="test: brent above (level-50)?", category="Energy",
                        kind="threshold", rule=json.loads(rule.model_dump_json()),
                        horizon_date=rule.window_end, pinned=False))

    ans = Answer(question_id=qid, p_raw=0.9, p_cal=0.88, band_low=0.8, band_high=0.95,
                 method="rollout_count", horizon_days=35, outcomes=np.zeros(0, dtype=bool))
    write_forecast(qid, ans, asof, world.engine.model_version, asof)

    resolved = resolve_due(world.truth, asof)
    assert qid in resolved

    rows = [r for r in ledger_rows(question_id=qid)]
    assert rows and rows[0]["resolved_outcome"] is True
    assert abs(rows[0]["brier"] - (0.88 - 1.0) ** 2) < 1e-6


def test_parser_threshold(world):
    from kaldun.questions.parser import parse_question

    p = parse_question("will brent be above 110 on 2026-09-30?", world.settings.asof_date)
    assert p.kind == "threshold" and p.rule.series_id == "brent_spot"
    assert p.rule.comparator == ">" and p.rule.threshold == 110.0

    p2 = parse_question("will gas fall below 3.50 by end of September?", world.settings.asof_date)
    assert p2.kind == "threshold" and p2.rule.series_id == "gasoline_retail"
    assert p2.rule.agg == "min_in_window"
