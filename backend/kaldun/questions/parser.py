"""Deterministic free-text question parser (LLM-free fallback for spec §1.6).

Maps chat questions onto the resolution-rule DSL when they are threshold-shaped;
anything unparseable falls through to the proposition head as kind="free".
The Anthropic adapter (kaldun.llm) performs the same mapping with structured
outputs when an API key is configured — same output schema either way.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

from kaldun.questions.schema import ResolutionRule

ALIASES: dict[str, str] = {
    "brent": "brent_spot", "oil": "brent_spot", "crude": "brent_spot", "wti": "wti_spot",
    "gas": "gasoline_retail", "gasoline": "gasoline_retail", "gas price": "gasoline_retail",
    "cpi": "cpi_headline_yoy", "inflation": "cpi_headline_yoy", "core cpi": "cpi_core_yoy",
    "fed funds": "fed_funds_target", "rates": "fed_funds_target", "policy rate": "fed_funds_target",
    "10y": "ust_10y", "10-year": "ust_10y", "2s10s": "spread_2s10s", "dollar": "dxy", "dxy": "dxy",
    "unemployment": "unemployment", "vix": "vix", "ovx": "ovx", "s&p": "sp500", "sp500": "sp500",
    "natural gas": "nat_gas", "gdp": "gdp_nowcast",
}

_MONTHS = {m.lower(): i + 1 for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"]
)}


@dataclass
class ParsedQuestion:
    kind: str  # threshold | free
    text: str
    rule: ResolutionRule | None = None
    horizon_date: date | None = None


def _parse_date(text: str, today: date) -> date | None:
    text = text.lower()
    m = re.search(r"(20\d\d)-(\d\d)-(\d\d)", text)
    if m:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = re.search(r"(end of |eo)?(" + "|".join(_MONTHS) + r")\s*(\d{1,2})?(?:,?\s*(20\d\d))?", text)
    if m:
        month = _MONTHS[m.group(2)]
        year = int(m.group(4)) if m.group(4) else (today.year if month >= today.month else today.year + 1)
        if m.group(3):
            return date(year, month, int(m.group(3)))
        nxt = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
        return nxt - timedelta(days=1)  # "July" / "end of July" -> month end
    m = re.search(r"in (\d+) (day|week|month)s?", text)
    if m:
        n = int(m.group(1))
        mult = {"day": 1, "week": 7, "month": 30}[m.group(2)]
        return today + timedelta(days=n * mult)
    if "year-end" in text or "end of the year" in text or "eoy" in text:
        return date(today.year, 12, 31)
    return None


def parse_question(text: str, today: date) -> ParsedQuestion:
    low = text.lower().strip()

    series_id = None
    for alias in sorted(ALIASES, key=len, reverse=True):
        if re.search(rf"\b{re.escape(alias)}\b", low):
            series_id = ALIASES[alias]
            break

    m_thr = re.search(r"\$?(-?\d+(?:\.\d+)?)\s*(%|\$|/gal|bp)?", low.replace(",", ""))
    when = _parse_date(low, today)

    if series_id and m_thr and when and when > today:
        thr = float(m_thr.group(1))
        below = bool(re.search(r"\b(below|under|at or below|or lower|fall|drop|less than)\b", low))
        by_style = bool(re.search(r"\b(by|before|hit|reach|touch)\b", low))
        if by_style:
            agg = "min_in_window" if below else "max_in_window"
        else:
            agg = "value_at"
        comparator = "<=" if below else ">"
        rule = ResolutionRule(
            series_id=series_id, agg=agg, window_start=today + timedelta(days=1),
            window_end=when, comparator=comparator, threshold=thr,
        )
        return ParsedQuestion(kind="threshold", text=text, rule=rule, horizon_date=when)

    return ParsedQuestion(kind="free", text=text, horizon_date=when or (today + timedelta(days=90)))
