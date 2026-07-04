"""FastAPI serving layer: the board, question detail, counterfactual scenarios
(SSE for live recompute), calibration, ledger, chat, and state diff.
Rollouts are ms-scale; the engine (model + states) loads once per process.
"""

from __future__ import annotations

import json

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from kaldun import __version__
from kaldun.config import get_settings
from kaldun.engine import get_engine


class ChatBody(BaseModel):
    text: str


class ScenarioBody(BaseModel):
    text: str


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="Kaldun", version=__version__)
    app.add_middleware(
        CORSMiddleware, allow_origins=settings.cors_origins,
        allow_methods=["*"], allow_headers=["*"],
    )

    @app.get("/api/health")
    def health():
        return {"ok": True, "version": __version__}

    @app.get("/api/meta")
    def meta():
        e = get_engine()
        return {
            "asof": e.asof.isoformat(),
            "model_version": e.model_version,
            "n_states": int(e.Z.shape[0]),
            "z_dim": int(e.Z.shape[1]),
            "buckets": e.tensor.bucket_names,
            "n_series": e.tensor.n_series,
            "panel_source": settings.panel_source,
            "text_backend": settings.text_backend,
            "train_metrics": {k: v for k, v in e.train_metrics.items() if k != "history"},
        }

    @app.get("/api/board")
    def board():
        from kaldun.boardops import refresh_board

        e = get_engine()
        cards = refresh_board(e, write_ledger=False)
        return {"asof": e.asof.isoformat(), "model_version": e.model_version, "cards": cards}

    @app.get("/api/questions/{question_id}")
    def question(question_id: str, timeline: bool = True):
        from kaldun.boardops import question_detail

        try:
            return question_detail(get_engine(), question_id, with_timeline=timeline)
        except KeyError as e:
            raise HTTPException(404, f"unknown question {question_id}") from e

    @app.post("/api/scenarios")
    def create_scenario(body: ScenarioBody):
        from kaldun.boardops import create_scenario as _create

        sid = _create(get_engine(), body.text)
        return {"scenario_id": sid, "stream_url": f"/api/scenarios/{sid}/stream"}

    @app.get("/api/scenarios/{scenario_id}")
    def scenario(scenario_id: str):
        from kaldun.boardops import get_scenario

        out = get_scenario(scenario_id)
        if out is None:
            raise HTTPException(404, "unknown scenario")
        return out

    @app.get("/api/scenarios/{scenario_id}/stream")
    async def scenario_stream(scenario_id: str):
        import anyio

        from kaldun.boardops import run_scenario

        engine = get_engine()

        async def gen():
            send, recv = anyio.create_memory_object_stream(max_buffer_size=64)

            async def produce():
                def _run():
                    for ev in run_scenario(engine, scenario_id):
                        anyio.from_thread.run_sync(send.send_nowait, ev)

                await anyio.to_thread.run_sync(_run)
                await send.aclose()

            async with anyio.create_task_group() as tg:
                tg.start_soon(produce)
                async with recv:
                    async for ev in recv:
                        yield {"event": ev["event"], "data": json.dumps(ev["data"])}

        return EventSourceResponse(gen())

    @app.post("/api/scenarios/{scenario_id}/run")
    def scenario_run_sync(scenario_id: str):
        """Non-SSE fallback: run to completion and return the summary."""
        from kaldun.boardops import run_scenario

        last = None
        try:
            for ev in run_scenario(get_engine(), scenario_id):
                last = ev
        except KeyError as e:
            raise HTTPException(404, "unknown scenario") from e
        return last["data"] if last else {}

    @app.get("/api/calibration")
    def calibration():
        p = get_settings().artifacts_dir / "calibration_report.json"
        if not p.exists():
            raise HTTPException(404, "no calibration report yet — run `kaldun backtest`")
        return json.loads(p.read_text())

    @app.get("/api/ledger")
    def ledger_list(limit: int = 200, question_id: str | None = None):
        from kaldun.ledger.ledger import ledger_rows

        return {"rows": ledger_rows(limit=limit, question_id=question_id)}

    @app.get("/api/state/diff")
    def state_diff(back: int = 1):
        return get_engine().state_diff(back=back)

    @app.get("/api/fan/{series_id}")
    def fan(series_id: str):
        e = get_engine()
        if series_id not in e.sidx:
            raise HTTPException(404, f"unknown series {series_id}")
        return e.fan(series_id)

    @app.post("/api/chat")
    def chat(body: ChatBody):
        from kaldun.boardops import create_scenario as _create
        from kaldun.llm.adapter import get_llm

        e = get_engine()
        text = body.text.strip()
        low = text.lower()
        if low.startswith(("assume", "what if", "suppose", "imagine")) or " stays " in low:
            sid = _create(e, text)
            return {"type": "scenario", "scenario_id": sid,
                    "stream_url": f"/api/scenarios/{sid}/stream"}

        parsed = get_llm(e.settings).parse_question(text, e.asof)
        if parsed.kind == "threshold" and parsed.rule is not None:
            horizon = e.board_horizon_bdays([parsed.rule])
            res = e.shared_paths(horizon, cache_key=f"chat-{hash(text) % 99999}")
            ans = e.answer_with_paths("chat", parsed.rule, res)
            return {
                "type": "threshold_answer", "text": text,
                "p": ans.p_cal, "band": [ans.band_low, ans.band_high],
                "method": ans.method, "rule_text": parsed.rule.describe(),
                "series_id": parsed.rule.series_id,
            }
        ans = e.answer_free_text(text, parsed.horizon_date or e.asof)
        return {"type": "free_answer", "text": text, "p": ans.p_cal,
                "band": [ans.band_low, ans.band_high], "method": ans.method}

    return app


app = create_app()
