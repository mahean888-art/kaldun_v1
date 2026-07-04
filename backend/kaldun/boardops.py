"""Board operations: seed pinned questions, mine the rest, refresh forecasts
into the ledger, build card payloads, and run counterfactual scenarios.
Used by both the API and the CLI/jobs — one code path for everything the UI shows.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime

import numpy as np
from sqlalchemy import delete, select

from kaldun.attribution.occlusion import attribute_question
from kaldun.attribution.timeline import build_timeline
from kaldun.data.news.clustering import BucketModel
from kaldun.db import Question, Scenario, init_db, session_scope
from kaldun.engine import Engine, ScenarioPlan
from kaldun.ledger import ledger
from kaldun.model.baselines import ThresholdBaselines
from kaldun.questions.board import PINNED
from kaldun.questions.miner import candidate_rules, rank_by_belief_impact


def load_bucket_model(engine: Engine) -> BucketModel:
    z = np.load(engine.settings.artifacts_dir / "buckets.npz")
    return BucketModel(bucket_names=[str(n) for n in z["names"]], centroids=z["centroids"])


def seed_board(engine: Engine) -> list[str]:
    """Upsert the six pinned questions and mine the rest of the board."""
    init_db()
    with session_scope() as s:
        for q in PINNED:
            row = s.get(Question, q["id"])
            payload = dict(
                text=q["text"], category=q["category"], kind=q["kind"],
                rule=json.loads(q["rule"].model_dump_json()), horizon_date=q["horizon_date"],
                pinned=True, market_prob=q.get("market_prob"), market_source=q.get("market_source"),
            )
            if row is None:
                s.add(Question(id=q["id"], **payload))
            else:
                for k, v in payload.items():
                    setattr(row, k, v)

    # --- miner: fill the board to 12-15, ranked by belief-state impact ------
    base = ThresholdBaselines(engine.tensor, engine.settings.train_end)
    rng = np.random.default_rng(engine.settings.seed + 9)
    cands = candidate_rules(engine.tensor, engine.asof, base.sigma, rng)

    pinned_rules = {q["id"]: q["rule"] for q in PINNED}
    horizon = engine.board_horizon_bdays(list(pinned_rules.values()))
    res = engine.shared_paths(horizon)

    pinned_outcomes = {
        qid: engine.answer_with_paths(qid, rule, res).outcomes for qid, rule in pinned_rules.items()
    }
    cand_outcomes = {
        c["id"]: engine.answer_with_paths(c["id"], c["rule"], res).outcomes for c in cands
    }
    mined = rank_by_belief_impact(cands, cand_outcomes, pinned_outcomes, top_n=8)

    with session_scope() as s:
        s.execute(delete(Question).where(Question.pinned.is_(False), Question.status == "open"))
        for m in mined:
            s.add(
                Question(
                    id=m.id, text=m.text, category=m.category, kind="threshold",
                    rule=json.loads(m.rule.model_dump_json()), horizon_date=m.horizon_date,
                    pinned=False,
                )
            )
    return [q["id"] for q in PINNED] + [m.id for m in mined]


def _card(engine: Engine, q: Question, answer) -> dict:
    return {
        "id": q.id,
        "text": q.text,
        "category": q.category,
        "pinned": q.pinned,
        "kind": q.kind,
        "p": answer.p_cal,
        "p_raw": answer.p_raw,
        "band": [answer.band_low, answer.band_high],
        "method": answer.method,
        "horizon_date": q.horizon_date.isoformat(),
        "series_id": q.rule.get("series_id"),
        "rule": q.rule,
        "market_prob": q.market_prob,
        "market_source": q.market_source,
        "status": q.status,
        "outcome": q.outcome,
    }


def refresh_board(engine: Engine, write_ledger: bool = True) -> list[dict]:
    answers = engine.board_answers()
    cards = []
    with session_scope() as s:
        qs = {q.id: q for q in s.execute(select(Question)).scalars()}
    for qid, ans in answers.items():
        q = qs.get(qid)
        if q is None:
            continue
        if write_ledger:
            ledger.write_forecast(qid, ans, engine.asof, engine.model_version, engine.asof)
        cards.append(_card(engine, q, ans))
    cards.sort(key=lambda c: (not c["pinned"], c["horizon_date"]))
    return cards


def question_detail(engine: Engine, question_id: str, with_timeline: bool = True) -> dict:
    with session_scope() as s:
        q = s.get(Question, question_id)
        if q is None:
            raise KeyError(question_id)
    rule = engine.rule_of(q)
    horizon = engine.board_horizon_bdays([engine.rule_of(qq) for qq in engine.load_questions()])
    res = engine.shared_paths(horizon)
    ans = engine.answer_with_paths(q.id, rule, res)

    detail = _card(engine, q, ans)
    detail["rule_text"] = rule.describe()
    detail["fan"] = engine.fan(rule.series_id, horizon)

    if with_timeline:
        attr = attribute_question(engine, q.id, rule)
        tl = build_timeline(engine, q.text, attr)
        detail["timeline"] = tl
        fid = ledger.write_forecast(q.id, ans, engine.asof, engine.model_version, engine.asof)
        ledger.attach_timeline(fid, tl["nodes"])
    return detail


# ------------------------------------------------------------------ scenarios


def create_scenario(engine: Engine, text: str) -> str:
    from kaldun.counterfactual.editor import build_plan

    plan = build_plan(engine.settings, text, load_bucket_model(engine))
    sid = "scn_" + uuid.uuid4().hex[:10]
    with session_scope() as s:
        s.add(
            Scenario(
                id=sid, created_at=datetime.utcnow(), text=text, kind=plan.kind,
                payload=plan.payload(), base_state_date=engine.asof,
                model_version=engine.model_version, status="pending",
            )
        )
    return sid


def run_scenario(engine: Engine, scenario_id: str):
    """Generator yielding SSE-able events; recomputes every card from the edited state."""
    from kaldun.counterfactual.editor import build_plan

    with session_scope() as s:
        scn = s.get(Scenario, scenario_id)
        if scn is None:
            raise KeyError(scenario_id)
        text = scn.text

    plan: ScenarioPlan = build_plan(engine.settings, text, load_bucket_model(engine))
    yield {"event": "parsed", "data": {"scenario_id": scenario_id, "kind": plan.kind,
                                       "description": plan.description,
                                       "synthetic_evidence": plan.headlines,
                                       "clamps": plan.payload()["clamps"]}}

    n = engine.settings.n_paths_interactive
    baseline = engine.board_answers(n_paths=n)  # CRN: same seed as the edited run
    edited = engine.board_answers(plan=plan, scenario_id=scenario_id, n_paths=n)

    with session_scope() as s:
        qs = {q.id: q for q in s.execute(select(Question)).scalars()}

    results = []
    for qid in baseline:
        q = qs.get(qid)
        if q is None:
            continue
        b, e = baseline[qid], edited[qid]
        ledger.write_forecast(qid, e, engine.asof, engine.model_version, engine.asof,
                              scenario_id=scenario_id)
        row = {
            "id": qid, "text": q.text, "category": q.category, "pinned": q.pinned,
            "p_base": b.p_cal, "p_edit": e.p_cal,
            "delta": round(e.p_cal - b.p_cal, 4),
            "band_edit": [e.band_low, e.band_high],
        }
        results.append(row)
        yield {"event": "card", "data": row}

    fan_pair = {
        "series_id": "brent_spot",
        "baseline": engine.fan("brent_spot"),
        "edited": engine.fan("brent_spot", plan=plan, cache_key=scenario_id),
    }
    summary = {"scenario_id": scenario_id, "text": text, "cards": results, "fan": fan_pair,
               "synthetic_evidence": plan.headlines, "description": plan.description}
    with session_scope() as s:
        scn = s.get(Scenario, scenario_id)
        scn.status = "done"
        scn.results = {k: v for k, v in summary.items() if k != "fan"}
    yield {"event": "done", "data": summary}


def get_scenario(scenario_id: str) -> dict | None:
    with session_scope() as s:
        scn = s.get(Scenario, scenario_id)
        if scn is None:
            return None
        return {"id": scn.id, "text": scn.text, "kind": scn.kind, "status": scn.status,
                "created_at": scn.created_at.isoformat(), "payload": scn.payload,
                "results": scn.results}
