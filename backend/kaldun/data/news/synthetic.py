"""Synthetic news wire: articles are emitted by the same shocks that move the panel.

Every event in the world generator's ground-truth log produces headlines whose
vocabulary is distinctive per topic; calendar journalism (CPI prints, FOMC,
EIA weekly, OPEC meetings, jobs day) is generated from the published values with
correct publication timing; plus low-signal filler so attribution has something
to correctly ignore. The counterfactual editor reuses the same vocabulary via
`headline_for_edit`, so injected evidence is in-distribution by construction.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from kaldun.config import Settings
from kaldun.data.panel.synthetic import WorldData

SOURCES = [
    "Global Wire", "Market Desk", "Energy Intel Daily", "Capital Ledger",
    "The Basin Report", "Macro Signal", "Rates Weekly", "Meridian News",
]

CANONICAL_BUCKETS = [
    "geopolitics", "energy_supply", "energy_market", "inflation",
    "fed_policy", "growth", "markets", "other",
]

BUCKET_KEYWORDS: dict[str, list[str]] = {
    "geopolitics": ["strait", "tanker", "strikes", "military", "ceasefire", "conflict", "sanctions",
                    "escalation", "missile", "naval", "hormuz", "attack", "war"],
    "energy_supply": ["opec", "quota", "output", "barrels", "production", "supply", "exporter",
                      "cartel", "compliance", "spare"],
    "energy_market": ["inventories", "stockpiles", "crude", "draw", "build", "refinery", "gasoline",
                      "brent", "wti", "barrel"],
    "inflation": ["cpi", "inflation", "prices", "tariff", "cost", "consumer", "yoy", "core"],
    "fed_policy": ["fed", "fomc", "rate", "basis", "powell", "hawkish", "dovish", "hike", "cut", "hold"],
    "growth": ["gdp", "unemployment", "jobs", "payrolls", "recession", "growth", "activity", "demand"],
    "markets": ["stocks", "equities", "dollar", "yields", "treasury", "earnings", "shares"],
    "other": [],
}


@dataclass
class Article:
    id: str
    published_at: datetime
    source: str
    headline: str
    snippet: str
    bucket_truth: str
    event_id: str | None = None


def _sev(mag: float) -> str:
    a = abs(mag)
    if a >= 0.9:
        return "crisis"
    if a >= 0.5:
        return "sharp"
    if a >= 0.25:
        return "moderate"
    return "minor"


_GEO_DEESC = [
    "{title}; tanker traffic through the strait recovers",
    "De-escalation: {title_lower}; naval escorts scaled back",
    "Ceasefire talks gain ground as {title_lower}",
    "Tensions ease: {title_lower}; insurance rates for Gulf transits fall",
]

_GEO_EASING_CHATTER = [
    "Tensions ease as strikes pause; tanker traffic through the strait recovers",
    "Ceasefire talks gain ground; naval escorts scaled back",
    "De-escalation continues: transit lanes reopen as attacks subside",
    "Truce holds; insurance rates for Gulf transits fall",
    "Calm returns to shipping lanes as military activity winds down",
]

_GEO_T = {
    "crisis": [
        "{title}: strait transit halted as tanker attacks multiply",
        "Full-blown crisis: {title}; naval escorts ordered for all commercial shipping",
        "Insurance rates for Gulf transits triple after attacks — {title}",
    ],
    "sharp": [
        "{title}; military assets repositioned across the region",
        "Escalation feared as {title_lower}",
        "Oil market on edge: {title_lower}",
    ],
    "moderate": ["{title}", "Tensions rise: {title_lower}", "Regional risk grows as {title_lower}"],
    "minor": ["{title}", "Analysts monitor: {title_lower}"],
}

_SUPPLY_T = {
    "pos": [
        "Supply shock: {title_lower}; traders scramble for replacement barrels",
        "{title}; export flows disrupted",
        "Outage tightens market: {title_lower}",
    ],
    "neg": [
        "Glut warning: {title_lower}; storage fills rapidly",
        "{title}; market braces for oversupply",
    ],
}

_DEMAND_T = {
    "pos": ["Demand runs hot: {title_lower}", "{title}; consumption estimates raised"],
    "neg": ["Demand craters: {title_lower}", "{title}; consumption forecasts slashed"],
}

_TARIFF_T = [
    "{title}; import costs to rise across consumer goods",
    "Tariff wave begins: {title_lower}; economists warn of price pass-through",
    "Businesses brace for higher input costs as {title_lower}",
]

_FILLER = [
    "Stocks drift as quarterly earnings roll in",
    "Dollar steady ahead of a quiet data calendar",
    "Tech shares mixed in light trading",
    "Major retailer beats estimates on holiday sales",
    "Streaming platforms renew rights deals",
    "Housing starts hold near recent averages",
    "Airlines add summer routes as bookings normalize",
    "Chipmaker unveils next-generation processor line",
]


def headline_for_edit(kind: str, direction: int, severity: str = "sharp") -> tuple[str, str]:
    """Vocabulary-matched synthetic evidence for the counterfactual editor.

    Returns (headline, bucket_truth). direction:+1 escalates/raises, -1 de-escalates/cuts.
    """
    table = {
        ("ceasefire", -1): ("Ceasefire agreement reached; strait transit resumes and tanker attacks cease",
                            "geopolitics"),
        ("ceasefire", +1): ("Ceasefire collapses: strikes resume and strait transit disrupted again; "
                            "tanker attacks multiply", "geopolitics"),
        ("geo", +1): ("Sharp escalation: military strikes widen across the region; shipping rerouted",
                      "geopolitics"),
        ("geo", -1): ("De-escalation: naval forces stand down and transit lanes reopen", "geopolitics"),
        ("opec_supply", +1): ("OPEC+ announces surprise output cut of 1 million barrels per day",
                              "energy_supply"),
        ("opec_supply", -1): ("OPEC+ raises production quotas; spare barrels flow to market",
                              "energy_supply"),
        ("inflation", +1): ("Consumer prices accelerate broadly; core CPI pressure builds on tariffs",
                            "inflation"),
        ("inflation", -1): ("Inflation cools broadly as goods prices decline", "inflation"),
        ("fed", +1): ("Fed signals hawkish shift; officials open the door to rate hikes", "fed_policy"),
        ("fed", -1): ("Fed signals dovish turn; officials emphasize easing bias", "fed_policy"),
        ("demand", +1): ("Global growth surprises to the upside; demand estimates raised", "growth"),
        ("demand", -1): ("Recession fears build as activity data slumps sharply", "growth"),
    }
    return table[(kind, direction)]


def generate_news(settings: Settings, world: WorldData) -> list[Article]:
    rng = np.random.default_rng(settings.seed + 1)
    truth = world.truth
    arts: list[Article] = []
    seq = 0

    def emit(d: date, headline: str, bucket: str, event_id: str | None = None, snippet: str = "") -> None:
        nonlocal seq
        seq += 1
        hour = int(rng.integers(6, 22))
        arts.append(
            Article(
                id=f"art_{seq:06d}",
                published_at=datetime(d.year, d.month, d.day, hour, int(rng.integers(0, 60))),
                source=SOURCES[int(rng.integers(0, len(SOURCES)))],
                headline=headline,
                snippet=snippet,
                bucket_truth=bucket,
                event_id=event_id,
            )
        )

    grid = truth.index
    grid_dates = set(grid.date)

    def next_bday(d: date) -> date | None:
        for k in range(8):
            c = d + timedelta(days=k)
            if c in grid_dates:
                return c
        return None

    # --- event-driven articles -------------------------------------------------
    for ev in world.events:
        if abs(ev.magnitude) < 0.15:
            continue
        d0 = next_bday(ev.date)
        if d0 is None:
            continue
        sev = _sev(ev.magnitude)
        n0 = 1 + int(round(3 * min(abs(ev.magnitude), 1.2)))
        for day_off, count in [(0, n0), (1, max(1, n0 - 2)), (3, 1 if abs(ev.magnitude) > 0.5 else 0)]:
            d = next_bday(ev.date + timedelta(days=day_off))
            if d is None:
                continue
            for _ in range(count):
                tl = ev.title[0].lower() + ev.title[1:]
                if ev.kind == "geo" and ev.magnitude < 0:
                    tmpl = _GEO_DEESC[int(rng.integers(0, len(_GEO_DEESC)))]
                    bucket = "geopolitics"
                elif ev.kind == "geo":
                    tmpl = _GEO_T[sev][int(rng.integers(0, len(_GEO_T[sev])))]
                    bucket = "geopolitics"
                elif ev.kind == "supply":
                    key = "pos" if ev.magnitude > 0 else "neg"
                    tmpl = _SUPPLY_T[key][int(rng.integers(0, len(_SUPPLY_T[key])))]
                    bucket = "energy_supply"
                elif ev.kind == "demand":
                    key = "pos" if ev.magnitude > 0 else "neg"
                    tmpl = _DEMAND_T[key][int(rng.integers(0, len(_DEMAND_T[key])))]
                    bucket = "growth"
                else:  # tariff
                    tmpl = _TARIFF_T[int(rng.integers(0, len(_TARIFF_T)))]
                    bucket = "inflation"
                brent = float(truth.loc[pd.Timestamp(d), "brent_spot"]) if pd.Timestamp(d) in truth.index else 0.0
                emit(d, tmpl.format(title=ev.title, title_lower=tl), bucket, ev.id,
                     snippet=f"Brent traded near ${brent:.0f}/bbl.")

    # --- calendar journalism (published values, correct timing) --------------------
    monthly = world.panel[world.panel.series_id == "cpi_headline_yoy"]
    core_m = world.panel[world.panel.series_id == "cpi_core_yoy"].set_index("obs_date").value
    for _, r in monthly.iterrows():
        d = next_bday(r.published_at)
        if d is None or d > settings.sim_end:
            continue
        month = pd.Timestamp(r.obs_date).strftime("%B")
        core_v = float(core_m.get(r.obs_date, np.nan))
        emit(d, f"US consumer prices rose {r.value:.1f}% from a year earlier in {month}", "inflation")
        if np.isfinite(core_v):
            emit(d, f"Core CPI at {core_v:.1f}% keeps inflation debate alive", "inflation")

    ffr = truth["fed_funds_target"]
    for md in world.fomc_dates:
        d = next_bday(md)
        if d is None:
            continue
        ts = pd.Timestamp(d)
        if ts not in truth.index:
            continue
        i = truth.index.get_loc(ts)
        prev = float(ffr.iloc[max(0, i - 1)])
        cur_i = min(i + 1, len(truth) - 1)
        cur = float(ffr.iloc[cur_i])
        if cur > prev + 0.01:
            emit(d, f"Fed raises rates by {round((cur - prev) * 100)} basis points to {cur:.2f}%", "fed_policy")
            emit(d, "Hawkish surprise: Fed moves against inflation re-acceleration", "fed_policy")
        elif cur < prev - 0.01:
            emit(d, f"Fed cuts rates by {round((prev - cur) * 100)} basis points to {cur:.2f}%", "fed_policy")
        else:
            emit(d, f"Fed holds rates at {cur:.2f}%; statement flags inflation risks", "fed_policy")

    inv_rows = world.panel[world.panel.series_id == "eia_crude_inv"].sort_values("obs_date")
    prev_v = None
    for _, r in inv_rows.iterrows():
        d = next_bday(r.published_at)
        if d is not None and prev_v is not None and rng.random() < 0.7:
            chg = r.value - prev_v
            word = "draw" if chg < 0 else "build"
            emit(d, f"EIA: crude stockpiles post {abs(chg):.1f}M-barrel {word}", "energy_market")
        prev_v = r.value

    quota = truth["opec_quota"]
    for qd in world.quota_dates:
        ts = pd.Timestamp(qd)
        if ts not in truth.index:
            continue
        i = truth.index.get_loc(ts)
        if i + 1 >= len(truth):
            continue
        chg = float(quota.iloc[min(i + 5, len(truth) - 1)]) - float(quota.iloc[max(0, i - 1)])
        if abs(chg) > 0.05:
            word = "cut" if chg < 0 else "raise"
            emit(qd, f"OPEC+ agrees to {word} output quotas by {abs(chg):.1f} mb/d", "energy_supply")
            emit(qd, "Cartel meeting ends with revised production targets", "energy_supply")

    unemp = world.panel[world.panel.series_id == "unemployment"]
    for _, r in unemp.iterrows():
        d = next_bday(r.published_at)
        if d is not None and rng.random() < 0.8:
            emit(d, f"US unemployment rate at {r.value:.1f}% in jobs report", "growth")

    # --- easing chatter: the wire reports de-escalation while tension decays ------
    g = world.latents["g"].to_numpy()
    gdates = list(world.latents.index.date)
    for i in range(30, len(gdates)):
        peak = float(g[max(0, i - 22) : i].max())
        if peak > 0.55 and g[i] < peak - 0.15 and rng.random() < 0.25:
            emit(gdates[i], _GEO_EASING_CHATTER[int(rng.integers(0, len(_GEO_EASING_CHATTER)))],
                 "geopolitics")

    # --- filler ---------------------------------------------------------------
    for ts in grid:
        if ts.date() > settings.sim_end:
            break
        for _ in range(int(rng.poisson(0.9))):
            emit(ts.date(), _FILLER[int(rng.integers(0, len(_FILLER)))], "markets")

    arts.sort(key=lambda a: a.published_at)
    return arts
