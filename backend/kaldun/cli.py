"""Kaldun CLI: every pipeline stage as a command. `make demo` chains them."""

from __future__ import annotations

import json
from datetime import date as _date

import typer

app = typer.Typer(help="Kaldun — world-model forecasting engine", no_args_is_help=True)


def _settings():
    from kaldun.config import get_settings

    return get_settings()


@app.command()
def init_db():
    """Create database tables."""
    from kaldun.db import init_db as _init

    _init()
    typer.echo("db ready")


@app.command()
def ingest():
    """Ingest panel + news (synthetic or live per config), embed, cluster buckets."""
    from kaldun.data.ingest import ingest as _ingest

    stats = _ingest(_settings())
    typer.echo(json.dumps(stats, indent=1))


@app.command()
def build_tensor():
    """Build the as-of tensor (strict evidence-cutoff discipline)."""
    from kaldun.data.ingest import build_tensor as _bt

    t = _bt(_settings())
    typer.echo(f"tensor: {t.X.shape[0]} days x {t.X.shape[1]} features, "
               f"{len(t.bucket_names)} buckets, cutoff {t.cutoff}")


@app.command()
def gen_questions():
    """Auto-generate the resolved threshold-question corpus."""
    from kaldun.data.ingest import load_tensor_artifact, load_truth
    from kaldun.questions.autogen import generate_questions

    s = _settings()
    df = generate_questions(s, load_tensor_artifact(s), load_truth(s))
    typer.echo(f"{len(df):,} questions ({int(df.resolved.sum()):,} resolved)")


@app.command()
def train(epochs: int = typer.Option(None, help="override config epochs")):
    """Train v0: fusion + GRU + observation & proposition heads (joint loss)."""
    from kaldun.model.train import train as _train

    m = _train(_settings(), epochs=epochs)
    typer.echo(json.dumps({k: v for k, v in m.items() if k != "history"}, indent=1))


@app.command()
def backtest():
    """Backtest on val/test origins, fit isotonic calibration, report vs baselines."""
    from kaldun.model.calibrate import run_backtest

    r = run_backtest(_settings())
    typer.echo(json.dumps(r, indent=1))


@app.command()
def calibrate():
    """Alias for backtest (fits + persists the calibrators)."""
    backtest()


@app.command()
def seed_board():
    """Seed the six pinned questions + mine the rest of the board."""
    from kaldun.boardops import seed_board as _seed
    from kaldun.engine import get_engine

    ids = _seed(get_engine())
    typer.echo(json.dumps(ids, indent=1))


@app.command()
def refresh_board():
    """Answer every open board question from the current state; write the ledger."""
    from kaldun.boardops import refresh_board as _refresh
    from kaldun.engine import get_engine

    cards = _refresh(get_engine())
    for c in cards:
        typer.echo(f"  {c['p']:6.1%}  [{c['band'][0]:.0%}-{c['band'][1]:.0%}]  {c['text']}")


@app.command()
def scenario(text: str):
    """Run a counterfactual edit from the CLI (e.g. 'assume the ceasefire fails')."""
    from kaldun.boardops import create_scenario, run_scenario
    from kaldun.engine import get_engine

    e = get_engine()
    sid = create_scenario(e, text)
    for ev in run_scenario(e, sid):
        if ev["event"] == "card":
            d = ev["data"]
            typer.echo(f"  {d['p_base']:6.1%} -> {d['p_edit']:6.1%}  ({d['delta']:+.1%})  {d['text']}")
        elif ev["event"] == "parsed":
            typer.echo(f"  evidence: {ev['data']['synthetic_evidence']} clamps: {ev['data']['clamps']}")


@app.command()
def nightly(to: str = typer.Option(None, help="advance the world to this date (YYYY-MM-DD)")):
    """Nightly loop: ingest -> encode -> advance states -> grade -> re-forecast."""
    from kaldun.jobs.nightly import run_nightly

    out = run_nightly(_settings(), to_date=_date.fromisoformat(to) if to else None)
    typer.echo(json.dumps(out, indent=1))


@app.command()
def weekly():
    """Weekly loop: fine-tune, recalibrate, re-score frozen eval; deploy on no-regression."""
    from kaldun.jobs.weekly import run_weekly

    out = run_weekly(_settings())
    typer.echo(json.dumps(out, indent=1))
    if not out["gate_passed"]:
        raise typer.Exit(code=1)


@app.command()
def scheduler():
    """Run the APScheduler daemon (nightly + weekly)."""
    from kaldun.jobs.scheduler import main

    main()


@app.command()
def serve(host: str = "0.0.0.0", port: int = 8000):
    """Serve the FastAPI app."""
    import uvicorn

    uvicorn.run("kaldun.api.main:app", host=host, port=port, log_level="info")


if __name__ == "__main__":
    app()
