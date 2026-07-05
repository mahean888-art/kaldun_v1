"""Counterfactual editor (spec §1.5): change one assumption and see what follows.

Text edit -> primitive ops (LLM when configured, lexicon otherwise) -> synthetic
evidence items written in the news wire's own vocabulary -> embedded by the SAME
text encoder -> assigned to a bucket by the SAME centroids -> injected into
future observation steps -> re-fuse -> re-roll -> every board question re-decoded
from the one edited state. Numeric edits clamp a variable's future path inside
the same rollout machinery.

Semantics, one line: edits are conditioning through the model's evidence
pipeline — exactly the mechanism real news uses.
"""

from __future__ import annotations

import re

import numpy as np

from kaldun.config import Settings
from kaldun.data.news.clustering import BucketModel
from kaldun.data.news.synthetic import headline_for_edit
from kaldun.encoder.text import get_text_encoder
from kaldun.engine import ScenarioPlan
from kaldun.llm.adapter import EditOp, ParsedEdit, get_llm
from kaldun.model.rollout import Clamp, Injection
from kaldun.questions.parser import ALIASES

_LEXICON: list[tuple[str, str, int]] = [
    # pattern, kind, direction
    (r"ceasefire.*(fail|collaps|break|off)|(fail|collaps).*ceasefire", "ceasefire", +1),
    (r"ceasefire|truce|peace (deal|agreement)|de-?escalat|tensions? (ease|cool)", "ceasefire", -1),
    (r"escalat|war (widens|spreads)|strikes? (resume|widen)|attack|strait.*(clos|disrupt)|blockade", "geo", +1),
    (r"opec.*(cut|reduce)|supply (cut|disruption)|output cut", "opec_supply", +1),
    (r"opec.*(raise|boost|increase)|supply (surge|glut)|pumps? more", "opec_supply", -1),
    (r"inflation.*(hot|accelerat|surg|above)|cpi.*(hot|surprise)|prices? (spike|surge)", "inflation", +1),
    (r"inflation.*(cool|fall|ease|below)|disinflation|cpi.*(soft|cool)", "inflation", -1),
    (r"fed.*(hawk|hike|tight)|hawkish", "fed", +1),
    (r"fed.*(dove|cut|ease)|dovish", "fed", -1),
    (r"recession|demand (collaps|crater)|growth (stalls|slump)|hard landing", "demand", -1),
    (r"boom|demand (surge|runs hot)|growth (accelerat|surprise)", "demand", +1),
]

_CLAMP_RE = re.compile(
    r"(?P<series>[a-z0-9 &\-]+?)\s*(?:at|to|=|stays? (?:at|above|near)|pinned at)\s*"
    r"\$?(?P<value>\d+(?:\.\d+)?)\s*(?:/gal|%|\$)?"
    r"(?:\s*for\s*(?P<n>\d+)\s*(?P<unit>day|week|month)s?)?"
)

_SEVERITY = [
    (r"severe|major|full-blown|extreme|crisis", 1.6),
    (r"mild|minor|slight|small", 0.6),
]


def _lexicon_parse(text: str) -> ParsedEdit:
    low = text.lower()
    ops: list[EditOp] = []

    strength = 1.0
    for pat, s in _SEVERITY:
        if re.search(pat, low):
            strength = s

    m = _CLAMP_RE.search(low)
    duration: int | None = None
    if m and m.group("n"):
        unit_days = {"day": 1, "week": 5, "month": 21}[m.group("unit") or "month"]
        duration = max(5, int(m.group("n")) * unit_days)
    if m:
        alias = m.group("series").strip()
        series = None
        for key in sorted(ALIASES, key=len, reverse=True):
            if key in alias:
                series = ALIASES[key]
                break
        if series:
            ops.append(EditOp(kind="clamp", series_id=series, value=float(m.group("value")),
                              duration_bdays=duration or 63))

    for pat, kind, direction in _LEXICON:
        if re.search(pat, low):
            op = EditOp(kind=kind, direction=direction, strength=strength)
            if duration is not None:
                op.duration_bdays = duration
            ops.append(op)
            break  # strongest single narrative op; clamps may coexist

    desc = f"{len(ops)} operation(s) parsed from: {text!r}" if ops else f"no-op: could not parse {text!r}"
    return ParsedEdit(ops=ops, description=desc)


def build_plan(settings: Settings, text: str, bucket_model: BucketModel) -> ScenarioPlan:
    parsed = get_llm(settings).convert_edit(text) or _lexicon_parse(text)

    encoder = get_text_encoder(settings)
    injections: list[Injection] = []
    clamps: list[Clamp] = []
    headlines: list[str] = []

    for op in parsed.ops:
        if op.kind == "clamp" and op.series_id and op.value is not None:
            clamps.append(Clamp(series_id=op.series_id, value=op.value,
                                start_offset=1, end_offset=op.duration_bdays))
            continue
        key = op.kind if op.kind in ("ceasefire", "geo", "opec_supply", "inflation", "fed", "demand") else "geo"
        headline, _bucket_truth = headline_for_edit(key, +1 if op.direction >= 0 else -1)
        emb = encoder.encode([headline])[0]
        bucket_id = int(bucket_model.assign(emb.reshape(1, -1))[0])  # same pipeline as real news
        # Evidence mimics the assumed world's wire: escalation is a heavy sustained flow,
        # de-escalation of the geo complex is a *quiet* wire with sparse easing items —
        # article count is a real signal channel, not just the embedding content.
        if key in ("ceasefire", "geo") and op.direction < 0:
            count = 1.0
        else:
            count = float(np.clip(5.0 * op.strength, 2.0, 10.0))
        injections.append(
            Injection(bucket_id=bucket_id, embedding=emb, count=count,
                      start_offset=1, end_offset=op.duration_bdays)
        )
        headlines.append(headline)

    kind = "mixed" if injections and clamps else ("clamp" if clamps else "evidence")
    return ScenarioPlan(text=text, kind=kind, injections=injections, clamps=clamps,
                        description=parsed.description, headlines=headlines)
