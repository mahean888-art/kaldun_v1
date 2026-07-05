"""Seeded synthetic world with an explicit causal graph.

    geopolitics ─┬─▶ oil (Brent/WTI/curve/OVX) ─▶ gasoline ─▶ CPI energy ─▶ CPI headline ─▶ Fed path ─▶ yields/DXY
    OPEC supply ─┘                                                   ▲                         │
    demand cycle ─────────────────────────▶ core CPI / jobs / GDP ───┘                         ▼
                                                                                   recession risk / equities

Used when external data hosts are unreachable (network-restricted sandboxes) and
for leak-proof integration tests: the generator emits a ground-truth event log,
so attribution and counterfactual tests can check the model against the *true*
causal drivers. Every emitted row is flagged source="synthetic".

The same publication-lag (as-of) discipline applies as with live ALFRED/EIA data:
monthly series are published mid-next-month, weekly with a few days' lag.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from kaldun.config import Settings
from kaldun.data.panel.registry import REGISTRY

WARMUP_DAYS = 380  # calendar days before world_start so YoY terms are defined


@dataclass
class Event:
    id: str
    date: date
    kind: str  # geo | supply | demand | tariff  (magnitude sign carries direction)
    magnitude: float
    half_life: float  # calendar days
    title: str
    narrative: bool = True


@dataclass
class WorldData:
    panel: pd.DataFrame  # long: series_id, obs_date, published_at, value
    truth: pd.DataFrame  # wide daily ground truth (resolution grading only — never features)
    events: list[Event]
    latents: pd.DataFrame  # g, disr, demand, tariff, desired_ffr ... (tests only)
    fomc_dates: list[date] = field(default_factory=list)
    quota_dates: list[date] = field(default_factory=list)


# --------------------------------------------------------------------------- events


def narrative_events() -> list[Event]:
    e = Event
    return [
        e("ev_2017_rift", date(2017, 6, 5), "geo", 0.30, 25, "Gulf diplomatic rift severs ties"),
        e("ev_2018_sanctions", date(2018, 5, 8), "geo", 0.45, 70, "Sanctions reimposed on major crude exporter"),
        e("ev_2019_abqaiq", date(2019, 9, 16), "geo", 0.85, 18, "Drone attack knocks out key oil processing facility"),
        e("ev_2019_abqaiq_supply", date(2019, 9, 16), "supply", 0.90, 15, "5% of global crude output halted after attack"),
        e("ev_2020_strike", date(2020, 1, 3), "geo", 0.55, 15, "Senior commander killed in airstrike; retaliation vowed"),
        e("ev_2020_covid", date(2020, 3, 2), "demand", -2.60, 160, "Pandemic freezes global travel and demand"),
        e("ev_2020_pricewar", date(2020, 3, 9), "supply", -0.50, 60, "Producers flood market as output pact collapses"),
        e("ev_2021_canal", date(2021, 3, 24), "supply", 0.22, 8, "Grounded container ship blocks vital canal"),
        e("ev_2021_reopen", date(2021, 4, 15), "demand", 0.90, 320, "Reopening unleashes pent-up demand"),
        e("ev_2022_invasion", date(2022, 2, 24), "geo", 1.15, 200, "Invasion begins; sweeping sanctions on major exporter"),
        e("ev_2022_invasion_supply", date(2022, 2, 24), "supply", 0.50, 120, "Sanctions strand seaborne crude cargoes"),
        e("ev_2023_regional", date(2023, 10, 9), "geo", 0.65, 80, "Regional war erupts after cross-border assault"),
        e("ev_2024_truce", date(2024, 2, 20), "geo", -0.35, 60, "Truce reached in regional war; shipping resumes"),
        e("ev_2024_strikes", date(2024, 4, 15), "geo", 0.45, 25, "Direct strikes exchanged between regional rivals"),
        e("ev_2025_ceasefire", date(2025, 9, 10), "geo", -0.45, 90, "Ceasefire declared after air campaign"),
        e("ev_2025_tariffs", date(2025, 3, 3), "tariff", 1.00, 500, "Sweeping import tariffs enacted"),
        e("ev_2025_aircampaign", date(2025, 6, 13), "geo", 0.85, 70, "Air campaign strikes nuclear and military sites"),
        e("ev_2026_gulf", date(2026, 4, 20), "geo", 0.55, 50, "Naval confrontation in the Gulf; tankers rerouted"),
        e("ev_2026_strait", date(2026, 6, 16), "geo", 1.05, 80, "Strait transit disrupted; tankers attacked"),
        e("ev_2026_strait_supply", date(2026, 6, 16), "supply", 0.45, 45, "Chokepoint flows cut by a fifth"),
    ]


def random_events(rng: np.random.Generator, grid: pd.DatetimeIndex) -> list[Event]:
    out: list[Event] = []
    kinds = [
        # a quarter of geopolitical shocks are de-escalations, so easing has vocabulary
        ("geo", 0.0035, lambda: float(rng.exponential(0.30)) * (1 if rng.random() < 0.75 else -1), (10, 60)),
        ("supply", 0.0025, lambda: float(rng.exponential(0.35)) * (1 if rng.random() < 0.8 else -1), (8, 40)),
        ("demand", 0.0015, lambda: float(rng.normal(0, 0.25)), (30, 180)),
    ]
    titles = {
        "geo": "Border clashes flare in producing region",
        "supply": "Unplanned outage hits export terminal",
        "demand": "Growth outlook revised on new activity data",
    }
    for kind, p, draw, hl in kinds:
        hits = np.nonzero(rng.random(len(grid)) < p)[0]
        for j, i in enumerate(hits):
            out.append(
                Event(
                    id=f"rnd_{kind}_{j:03d}",
                    date=grid[i].date(),
                    kind=kind,
                    magnitude=draw(),
                    half_life=float(rng.uniform(*hl)),
                    title=titles[kind],
                    narrative=False,
                )
            )
    return out


def event_kernel(grid: pd.DatetimeIndex, events: list[Event], kind: str) -> np.ndarray:
    """Sum of exponentially decaying impulses: mag * 2^(-Δdays / half_life)."""
    out = np.zeros(len(grid))
    day0 = grid[0].date()
    idx_of = {d: i for i, d in enumerate(grid.date)}
    for ev in events:
        if ev.kind != kind or ev.date > grid[-1].date():
            continue
        start = ev.date if ev.date >= day0 else day0
        i0 = idx_of.get(start)
        while i0 is None:  # event on a non-business day -> next grid day
            start = start + timedelta(days=1)
            if start > grid[-1].date():
                break
            i0 = idx_of.get(start)
        if i0 is None:
            continue
        dt = np.array([(d - ev.date).days for d in grid.date[i0:]], dtype=float)
        out[i0:] += ev.magnitude * np.power(2.0, -dt / ev.half_life)
    return out


# ------------------------------------------------------------------- helpers


def _ar1(noise: np.ndarray, phi: float) -> np.ndarray:
    return lfilter([1.0], [1.0, -phi], noise)


def _adapt(target: np.ndarray, theta: float, init: float) -> np.ndarray:
    """x_t = (1-θ)x_{t-1} + θ target_t   (exponential adaptation toward target)."""
    zi = lfilter([theta], [1.0, -(1.0 - theta)], target, zi=[(1.0 - theta) * init])
    return zi[0]


def _ema(x: np.ndarray, span: int) -> np.ndarray:
    return pd.Series(x).ewm(span=span, adjust=False).mean().to_numpy()


def _ma(x: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(x).rolling(w, min_periods=1).mean().to_numpy()


def _rstd(x: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(x).rolling(w, min_periods=5).std().fillna(0.0).to_numpy()


def _pos(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _shift(x: np.ndarray, k: int) -> np.ndarray:
    out = np.empty_like(x)
    out[:k] = x[0]
    out[k:] = x[:-k]
    return out


def fomc_schedule(y0: int, y1: int) -> list[date]:
    days = [(1, 28), (3, 17), (4, 28), (6, 16), (7, 28), (9, 16), (10, 27), (12, 8)]
    out = []
    for y in range(y0, y1 + 1):
        for m, d in days:
            dt = date(y, m, d)
            while dt.weekday() >= 5:
                dt += timedelta(days=1)
            out.append(dt)
    return out


def quota_schedule(y0: int, y1: int) -> list[date]:
    out = []
    for y in range(y0, y1 + 1):
        for m in (1, 4, 7, 10):
            dt = date(y, m, 1)
            while dt.weekday() >= 5:
                dt += timedelta(days=1)
            out.append(dt)
    return out


# ------------------------------------------------------------------ generator


def generate_world(settings: Settings) -> WorldData:
    rng = np.random.default_rng(settings.seed)
    internal_start = settings.world_start - timedelta(days=WARMUP_DAYS)
    grid = pd.bdate_range(internal_start, settings.sim_end)
    n = len(grid)
    dates = np.array(grid.date)

    events = narrative_events() + random_events(rng, grid)

    # --- latent factors -----------------------------------------------------
    ker_geo = event_kernel(grid, events, "geo")
    ker_sup = event_kernel(grid, events, "supply")
    ker_dem = event_kernel(grid, events, "demand")
    tariff = event_kernel(grid, events, "tariff")

    regime = np.where(dates >= date(2022, 2, 24), 0.10, 0.0)
    g = 0.12 + regime + ker_geo + _ar1(rng.normal(0, 0.015, n), 0.98)
    disr = ker_sup + _ar1(rng.normal(0, 0.010, n), 0.97)

    t0 = (grid - pd.Timestamp("2014-01-01")).days.to_numpy()
    demand = (
        0.45 * np.sin(2 * np.pi * t0 / 3300.0)
        + ker_dem
        - 0.35 * tariff
        + _ar1(rng.normal(0, 0.008, n), 0.995)
    )

    # --- OPEC quota (quarterly decisions react to trailing price; feedback) --
    quota = np.full(n, 33.0)
    comp_ou = _ar1(rng.normal(0, 0.004, n), 0.97)
    scripted = {date(2020, 3, 9): +2.5, date(2020, 4, 15): -4.0}
    qdates = quota_schedule(internal_start.year, settings.sim_end.year)
    base_log = math.log(63.0)
    w_drift = _ar1(rng.normal(0, 0.0055, n), 0.9995)

    def brent_at(i: int, q: float) -> float:
        sup_dev = (q * (0.93 + comp_ou[i]) - 30.8) / 4.0
        return math.exp(
            base_log + 0.20 * (g[i] - 0.25) + 0.42 * disr[i] - 0.30 * sup_dev + 0.16 * demand[i] + w_drift[i]
        )

    decision_idx = {d: i for i, d in enumerate(dates)}
    change_points: list[tuple[int, float]] = []
    q = 33.0
    for dd in sorted(set(qdates) | set(scripted)):
        i = decision_idx.get(dd)
        if i is None or i == 0:
            continue
        lo = max(0, i - 30)
        ma30 = float(np.mean([brent_at(j, q) for j in range(lo, i)]))
        if dd in scripted:
            q = float(np.clip(q + scripted[dd], 26, 37))
        elif dd in qdates:
            if ma30 < 48:
                q -= 1.2
            elif ma30 < 60:
                q -= 0.5
            elif ma30 > 95:
                q += 0.6
            elif ma30 > 82:
                q += 0.3
            q = float(np.clip(q, 26, 37))
        change_points.append((i, q))
    for i, qv in change_points:
        quota[i:] = qv

    comp = np.clip(0.93 + comp_ou, 0.82, 1.02)
    sup_dev = (quota * comp - 30.8) / 4.0

    # --- oil complex ----------------------------------------------------------
    log_brent = base_log + 0.20 * (g - 0.25) + 0.42 * disr - 0.30 * sup_dev + 0.16 * demand + w_drift
    brent = np.exp(log_brent)
    wti = brent - (3.5 + _ar1(rng.normal(0, 0.06, n), 0.99))
    tight = 0.010 + 0.030 * _pos(g - 0.40) + 0.05 * _pos(disr)  # backwardation intensity
    brent_m1 = brent * np.exp(-tight * (1 / 12))
    brent_m3 = brent * np.exp(-tight * (3 / 12))
    brent_m6 = 0.85 * brent * np.exp(-tight * 0.5) + 0.15 * 72.0
    brent_m12 = 0.62 * brent + 0.38 * 72.0 + _ar1(rng.normal(0, 0.15, n), 0.98)

    dlog_brent = np.diff(log_brent, prepend=log_brent[0])
    g_ema120 = _ema(g, 120)
    ovx = 26 + 30 * _pos(g - g_ema120) + 26 * np.abs(disr) + 600 * _rstd(dlog_brent, 20) + _ar1(
        rng.normal(0, 0.5, n), 0.97
    )
    ovx = np.clip(ovx, 15, 120)

    margin = 0.12 + _ar1(rng.normal(0, 0.008, n), 0.99)
    doy = grid.dayofyear.to_numpy()
    season_gas = 0.05 * np.sin(2 * np.pi * (doy - 105) / 365.0)
    gasoline = _ma(brent, 10) / 42.0 * 1.15 + 0.92 + margin + season_gas

    log_ng = (
        np.log(3.1)
        + 0.28 * np.cos(2 * np.pi * (doy - 15) / 365.0)
        + 0.22 * (g - 0.25)
        + 0.55 * event_kernel(grid, [e for e in events if e.id == "ev_2022_invasion"], "geo")
        + _ar1(rng.normal(0, 0.02, n), 0.995)
    )
    nat_gas = np.exp(log_ng)
    crack = 15 + 4 * demand + 8 * (margin - 0.12) * 40 + _ar1(rng.normal(0, 0.25, n), 0.98)
    tanker = np.exp(np.log(11) + 0.9 * _pos(disr) + 0.5 * _pos(g - 0.5) + _ar1(rng.normal(0, 0.03, n), 0.98))

    inv_drv = 0.10 * (quota * comp - 30.8 - 0.9 * demand - 1.4 * disr) + rng.normal(0, 0.6, n)
    inv = 450 + lfilter([1.0], [1.0, -(1.0 - 0.015)], inv_drv)
    opec_spare = np.clip(4.6 - 0.55 * (quota - 31) - 1.5 * _pos(disr) + _ar1(rng.normal(0, 0.05, n), 0.99), 0.8, 7.5)

    gpr = np.clip(68 + 78 * g + _ar1(rng.normal(0, 3.0, n), 0.95), 30, 400)
    shipping = np.clip(42 + 60 * g + 38 * _pos(disr) + _ar1(rng.normal(0, 2.0, n), 0.95), 20, 350)

    # --- inflation block --------------------------------------------------------
    gas_yoy = gasoline / _shift(gasoline, 252) - 1.0
    ng_yoy = nat_gas / _shift(nat_gas, 252) - 1.0
    # saturating pass-through: linear for small moves, capped near historical extremes (~+35%)
    energy_yoy = 40.6 * np.tanh(gas_yoy / 0.7) + 12.0 * np.tanh(ng_yoy / 0.6)

    boom = event_kernel(grid, [e for e in events if e.id == "ev_2021_reopen"], "demand")
    core_target = (
        2.00
        + 0.60 * _pos(demand)
        + 2.20 * tariff
        + 1.05 * boom
        + 0.04 * _pos(_ma(_shift(energy_yoy, 60), 90))
    )
    core = _adapt(core_target, 0.012, 2.15) + _ar1(rng.normal(0, 0.006, n), 0.9)
    food = 2.4 + 1.8 * tariff + 0.05 * _ma(_shift(energy_yoy, 120), 60) + _ar1(rng.normal(0, 0.01, n), 0.995)
    shelter = _adapt(2.9 + 0.9 * _pos(_shift(demand, 252)) + 0.5 * tariff, 0.008, 3.2) + _ar1(
        rng.normal(0, 0.004, n), 0.97
    )
    headline = 0.795 * core + 0.14 * food + 0.065 * energy_yoy
    pce_core = core - 0.35 + _ar1(rng.normal(0, 0.005, n), 0.97)

    covid_u = event_kernel(
        grid, [Event("u_covid", date(2020, 4, 1), "geo", 9.5, 90, "")], "geo"
    )  # reuse kernel machinery
    d_ema60 = _ema(demand, 60)
    unemp = np.clip(4.1 - 1.15 * d_ema60 + covid_u + _ar1(rng.normal(0, 0.012, n), 0.98), 2.8, 15.0)
    gdp_now = 1.6 + 2.7 * d_ema60 - 0.5 * tariff - 0.35 * _pos(g - 0.3) + _ar1(rng.normal(0, 0.08, n), 0.97)
    retail = 3.2 + 2.8 * demand + 0.8 * tariff + _ar1(rng.normal(0, 0.10, n), 0.97)
    indpro = 1.2 + 2.4 * demand + _ar1(rng.normal(0, 0.08, n), 0.97)

    # --- Fed (meeting-by-meeting policy rule with inertia) ------------------------
    headline_ma60 = _ma(headline, 60)
    desired = 0.6 + 0.9 * core + 0.35 * (headline_ma60 - core) - 1.0 * (unemp - 4.3) + 0.4 * d_ema60
    ffr = np.full(n, 0.375)
    fomc = fomc_schedule(internal_start.year, settings.sim_end.year)
    emergency = {date(2020, 3, 3): -0.50, date(2020, 3, 16): -9.99}  # -9.99 => floor at 0.125
    r = 0.375
    last_move = 0.0  # gradualism: no back-to-back moves unless the gap is wide
    steps: list[tuple[int, float]] = []
    for dd in sorted(set(fomc) | set(emergency)):
        i = decision_idx.get(dd)
        if i is None:
            continue
        if dd in emergency:
            r = 0.125 if emergency[dd] < -1 else max(0.125, r + emergency[dd])
            last_move = -1.0
        else:
            gap = desired[i] - r
            move = 0.0
            if gap > 1.6:
                move = 0.50
            elif gap > 0.70 and not (last_move > 0 and gap < 1.1):
                move = 0.25
            elif gap < -1.6:
                move = -0.50
            elif gap < -0.70 and not (last_move < 0 and gap > -1.1):
                move = -0.25
            r = float(np.clip(r + move, 0.125, 8.0))
            last_move = move
        steps.append((i, r))
    for i, rv in steps:
        ffr[i:] = rv

    ffr_eff = ffr - 0.07 + _ar1(rng.normal(0, 0.002, n), 0.9)
    gap_now = desired - ffr
    betas = {"ff_fut_1m": 0.12, "ff_fut_3m": 0.30, "ff_fut_6m": 0.50, "ff_fut_12m": 0.72}
    ff_fut = {
        k: ffr + b * np.clip(gap_now, -2.5, 2.5) + _ar1(rng.normal(0, 0.01, n), 0.95)
        for k, b in betas.items()
    }

    tp10 = 0.50 + _ar1(rng.normal(0, 0.004, n), 0.999)
    ust10 = 0.35 * ffr + 0.55 * (1.4 + 0.9 * _ma(headline, 250) + 0.3 * demand) + tp10
    ust2 = 0.65 * ffr + 0.30 * (ffr + 0.8 * np.clip(gap_now, -2.5, 2.5)) + 0.05 * ust10 + _ar1(
        rng.normal(0, 0.01, n), 0.98
    )
    spread = (ust10 - ust2) * 100.0

    be5 = 1.5 + 0.35 * _ma(headline, 120) + 0.02 * _ma(energy_yoy, 60) + _ar1(rng.normal(0, 0.008, n), 0.99)
    be10 = 1.7 + 0.22 * _ma(headline, 250) + _ar1(rng.normal(0, 0.006, n), 0.99)
    dxy = 93 + 2.0 * (ffr - 2.2) + 1.8 * (g - 0.3) + _ar1(rng.normal(0, 0.05, n), 0.999)

    dg5 = g - _shift(g, 5)
    dd5 = demand - _shift(demand, 5)
    vol_amp = 1.0 + 2.0 * _pos(g - g_ema120)
    ds = 0.00032 + 0.0004 * demand - 0.0022 * _pos(dg5) + 0.0045 * np.minimum(dd5, 0) + 0.010 * vol_amp * rng.normal(
        0, 1, n
    )
    sp500 = 2100 * np.exp(np.cumsum(ds))
    vix = np.clip(12.5 + 20 * _pos(g - g_ema120) + 260 * _rstd(ds, 20) + _ar1(rng.normal(0, 0.6, n), 0.95), 9, 90)

    # --- OPEC membership: real exits in history, hazard beyond the as-of date -----
    members = np.full(n, 14.0)
    exits = [(date(2016, 11, 30), 13), (date(2019, 1, 2), 12), (date(2020, 1, 2), 11), (date(2024, 1, 2), 10)]
    for dd, m in exits:
        members[dates >= dd] = m
    post = np.nonzero(dates > settings.asof_date)[0]
    month_starts = [i for i in post if i > 0 and grid[i].month != grid[i - 1].month]
    m_now = members[post[0]] if len(post) else 10
    for i in month_starts:
        if rng.random() < 0.012:
            m_now -= 1
        members[i:] = m_now

    daily_values: dict[str, np.ndarray] = {
        "brent_spot": brent,
        "wti_spot": wti,
        "brent_m1": brent_m1,
        "brent_m3": brent_m3,
        "brent_m6": brent_m6,
        "brent_m12": brent_m12,
        "ovx": ovx,
        "gasoline_retail": gasoline,
        "nat_gas": nat_gas,
        "crack_spread": crack,
        "eia_crude_inv": inv,
        "opec_quota": quota,
        "opec_compliance": comp * 100.0,
        "opec_spare": opec_spare,
        "opec_members": members,
        "tanker_rates": tanker,
        "gpr_index": gpr,
        "shipping_risk": shipping,
        "cpi_headline_yoy": headline,
        "cpi_core_yoy": core,
        "cpi_energy_yoy": energy_yoy,
        "cpi_food_yoy": food,
        "cpi_shelter_yoy": shelter,
        "pce_core_yoy": pce_core,
        "breakeven_5y": be5,
        "breakeven_10y": be10,
        "unemployment": unemp,
        "gdp_nowcast": gdp_now,
        "retail_sales_yoy": retail,
        "indpro_yoy": indpro,
        "fed_funds_target": ffr,
        "fed_funds_eff": ffr_eff,
        **ff_fut,
        "ust_2y": ust2,
        "ust_10y": ust10,
        "spread_2s10s": spread,
        "dxy": dxy,
        "sp500": sp500,
        "vix": vix,
    }

    # ---------------------------------------------------------------- sampling
    pub_day = {  # day-of-next-month each monthly series is published
        "cpi_headline_yoy": 13, "cpi_core_yoy": 13, "cpi_energy_yoy": 13, "cpi_food_yoy": 13,
        "cpi_shelter_yoy": 13, "pce_core_yoy": 27, "unemployment": 6, "retail_sales_yoy": 15,
        "indpro_yoy": 16, "opec_compliance": 14, "opec_spare": 14,
    }
    keep = dates >= settings.world_start
    rows: list[tuple[str, date, date, float]] = []
    month_end_idx: dict[tuple[int, int], int] = {}
    for i, d in enumerate(dates):
        month_end_idx[(d.year, d.month)] = i  # last business day of month wins

    for spec in REGISTRY:
        vals = daily_values[spec.id]
        if spec.freq == "D":
            for i in np.nonzero(keep)[0]:
                od = dates[i]
                rows.append((spec.id, od, od + timedelta(days=spec.pub_lag_days), float(vals[i])))
        elif spec.freq == "W":  # observed Fridays
            for i in np.nonzero(keep & (grid.weekday == 4))[0]:
                od = dates[i]
                rows.append((spec.id, od, od + timedelta(days=spec.pub_lag_days), float(vals[i])))
        else:  # monthly: month-average, published next month
            months = sorted(month_end_idx)
            for y, m in months:
                i_end = month_end_idx[(y, m)]
                od = dates[i_end]
                if od < settings.world_start or (y, m) == (dates[-1].year, dates[-1].month):
                    continue
                sel = (grid.year == y) & (grid.month == m)
                v = float(np.mean(vals[sel]))
                ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
                pub = date(ny, nm, pub_day.get(spec.id, 14))
                rows.append((spec.id, od, pub, v))

    panel = pd.DataFrame(rows, columns=["series_id", "obs_date", "published_at", "value"])

    # truth panel: daily grid; monthly series carry month-average stamped at month end
    truth = pd.DataFrame(index=grid[keep])
    for spec in REGISTRY:
        if spec.freq == "D":
            truth[spec.id] = daily_values[spec.id][keep]
        else:
            sub = panel[panel.series_id == spec.id]
            s = pd.Series(sub.value.values, index=pd.DatetimeIndex(sub.obs_date))
            truth[spec.id] = s.reindex(truth.index).ffill().bfill()

    latents = pd.DataFrame(
        {"g": g, "disr": disr, "demand": demand, "tariff": tariff, "desired_ffr": desired},
        index=grid,
    )[keep]

    ws = settings.world_start
    return WorldData(
        panel=panel,
        truth=truth,
        events=[ev for ev in events if ev.date >= ws],
        latents=latents,
        fomc_dates=[d for d in fomc if ws <= d <= settings.sim_end],
        quota_dates=[d for d in qdates if ws <= d <= settings.sim_end],
    )
