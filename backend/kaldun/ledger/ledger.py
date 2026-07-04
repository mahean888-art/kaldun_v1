"""The ledger (spec §1.7): every forecast stores question, state snapshot,
model version, evidence cutoff, probability, timeline, and — when it lands —
the resolution and its Brier score. Receipts from day one.
"""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd
from sqlalchemy import select

from kaldun.db import Forecast, Question, session_scope
from kaldun.engine import Answer
from kaldun.questions.schema import ResolutionRule, eval_on_truth


def write_forecast(question_id: str, answer: Answer, state_date: date, model_version: str,
                   evidence_cutoff: date, scenario_id: str | None = None,
                   timeline: list | None = None) -> int:
    with session_scope() as s:
        f = Forecast(
            question_id=question_id, ts=datetime.utcnow(), state_date=state_date,
            model_version=model_version, evidence_cutoff=evidence_cutoff,
            p_raw=answer.p_raw, p_cal=answer.p_cal,
            band_low=answer.band_low, band_high=answer.band_high,
            method=answer.method, timeline=timeline, scenario_id=scenario_id,
        )
        s.add(f)
        s.flush()
        return int(f.id)


def attach_timeline(forecast_id: int, timeline: list) -> None:
    with session_scope() as s:
        f = s.get(Forecast, forecast_id)
        if f is not None:
            f.timeline = timeline


def resolve_due(truth: pd.DataFrame, today: date) -> list[str]:
    """Grade every open question whose window has completed; backfill Brier scores."""
    resolved: list[str] = []
    with session_scope() as s:
        open_qs = s.execute(select(Question).where(Question.status == "open")).scalars().all()
        for q in open_qs:
            outcome = eval_on_truth(ResolutionRule(**q.rule), truth, today)
            if outcome is None:
                continue
            q.status = "resolved"
            q.outcome = bool(outcome)
            q.resolved_at = today
            for f in s.execute(select(Forecast).where(Forecast.question_id == q.id)).scalars():
                f.resolved_outcome = bool(outcome)
                f.brier = round((f.p_cal - (1.0 if outcome else 0.0)) ** 2, 6)
            resolved.append(q.id)
    return resolved


def ledger_rows(limit: int = 200, question_id: str | None = None) -> list[dict]:
    with session_scope() as s:
        stmt = select(Forecast).order_by(Forecast.ts.desc()).limit(limit)
        if question_id:
            stmt = stmt.where(Forecast.question_id == question_id)
        rows = s.execute(stmt).scalars().all()
        return [
            {
                "id": f.id, "question_id": f.question_id, "ts": f.ts.isoformat(),
                "state_date": f.state_date.isoformat(), "model_version": f.model_version,
                "evidence_cutoff": f.evidence_cutoff.isoformat(),
                "p_raw": f.p_raw, "p_cal": f.p_cal,
                "band": [f.band_low, f.band_high], "method": f.method,
                "scenario_id": f.scenario_id, "resolved_outcome": f.resolved_outcome,
                "brier": f.brier, "has_timeline": f.timeline is not None,
            }
            for f in rows
        ]
