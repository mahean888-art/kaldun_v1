"""Timeline narration: grounded in retrieved items and measured scores, never free-floating."""

from __future__ import annotations

from kaldun.config import Settings
from kaldun.llm.adapter import get_llm

_BUCKET_PHRASES = {
    "geopolitics": "geopolitical escalation is feeding the risk premium",
    "energy_supply": "supply-side news is repricing the barrel",
    "energy_market": "market plumbing (stocks and flows) is shifting the balance",
    "inflation": "price data is moving the inflation path",
    "fed_policy": "policy signaling is repricing the rate path",
    "growth": "activity data is moving the demand outlook",
    "markets": "broad market moves are echoing through the state",
}


def _template(node: dict) -> str:
    direction = "raising" if node["delta_p"] > 0 else "lowering"
    theme = _BUCKET_PHRASES.get(node["bucket"], "this evidence is moving the state")
    return (
        f"“{node['headline']}” ({node['source']}, {node['date']}) — {theme}; removing it "
        f"moves the forecast by {abs(node['delta_p']):.1%}, i.e. it is {direction} the probability."
    )


def narrate_nodes(settings: Settings, question_text: str, nodes: list[dict], p_base: float) -> list[str]:
    llm = get_llm(settings)
    out = llm.narrate(question_text, nodes, p_base)
    if out is not None:
        return out
    return [_template(n) for n in nodes]
