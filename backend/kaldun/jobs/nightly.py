"""Nightly loop (spec §1.7): ingest -> encode -> advance states. Always on, cheap.

The world state is current every morning: new panel rows and articles are
ingested, the as-of tensor is rebuilt at the new cutoff (with the deployed
model's frozen normalization), states are advanced, due questions are graded,
and the board is re-forecast into the ledger. In the sandbox the synthetic
clock advances via --to; in production the same code ingests live feeds.
"""

from __future__ import annotations

import json
from datetime import date, timedelta

from kaldun.config import Settings
from kaldun.data.ingest import build_tensor, ingest, load_truth
from kaldun.engine import Engine, reset_engine
from kaldun.ledger.ledger import resolve_due


def run_nightly(settings: Settings, to_date: date | None = None) -> dict:
    if to_date is not None:
        settings = settings.model_copy(update={"asof_date": to_date})
    else:
        # live mode: advance to today; synthetic: one business day forward
        if settings.panel_source == "live":
            settings = settings.model_copy(update={"asof_date": date.today()})
        else:
            nxt = settings.asof_date + timedelta(days=1)
            while nxt.weekday() >= 5:
                nxt += timedelta(days=1)
            settings = settings.model_copy(update={"asof_date": nxt})

    stats = ingest(settings)
    build_tensor(settings)

    reset_engine()
    engine = Engine(settings)  # re-filters states with the deployed model if counts differ

    truth = load_truth(settings)
    resolved = resolve_due(truth, settings.asof_date)

    from kaldun.boardops import refresh_board

    cards = refresh_board(engine, write_ledger=True)

    out = {
        "asof": settings.asof_date.isoformat(),
        "ingest": stats,
        "resolved_questions": resolved,
        "board_cards": len(cards),
    }
    (settings.artifacts_dir / "nightly_last.json").write_text(json.dumps(out, indent=1))
    return out
