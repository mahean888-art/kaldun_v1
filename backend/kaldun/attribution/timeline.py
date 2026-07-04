"""Causal timeline assembly (spec §1.4): top-attributed articles, ordered
chronologically, each node carrying its measured Δp, with one grounded
connective sentence per node (LLM when configured, template otherwise —
both constrained to the retrieved items and scores; never free-floating).
"""

from __future__ import annotations

from kaldun.attribution.occlusion import Attribution
from kaldun.engine import Engine
from kaldun.llm.narrate import narrate_nodes


def build_timeline(engine: Engine, question_text: str, attr: Attribution, max_events: int | None = None) -> dict:
    max_events = max_events or engine.settings.timeline_max_events
    # keep the strongest events, then restore chronological order
    events = sorted(attr.events, key=lambda e: -abs(e["delta_p"]))[:max_events]
    events.sort(key=lambda e: e["date"])

    narrations = narrate_nodes(engine.settings, question_text, events, attr.p_base)
    nodes = [
        {**e, "narration": n}
        for e, n in zip(events, narrations, strict=True)
    ]
    return {
        "question_id": attr.question_id,
        "p_base": attr.p_base,
        "nodes": nodes,
        "drivers": attr.drivers[:8],
        "method": "occlusion",
        "note": "delta_p: measured change in probability when this input is removed "
                "from the evidence window (positive = pushing the forecast up).",
    }
