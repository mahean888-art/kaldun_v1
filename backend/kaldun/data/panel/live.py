"""Live panel connectors (production path).

Maps the registry onto ALFRED (vintage-correct macro), EIA, and yfinance market
data, emitting the same long-format rows as the synthetic generator. Not
reachable from network-restricted sandboxes; select with KALDUN_PANEL_SOURCE=live.
"""

from __future__ import annotations

from datetime import date, timedelta

import httpx
import pandas as pd
from tenacity import retry, stop_after_attempt, wait_exponential

from kaldun.config import Settings

# registry id -> (source, source symbol)
SOURCE_MAP: dict[str, tuple[str, str]] = {
    "brent_spot": ("yf", "BZ=F"),
    "wti_spot": ("yf", "CL=F"),
    "ovx": ("yf", "^OVX"),
    "nat_gas": ("yf", "NG=F"),
    "dxy": ("yf", "DX-Y.NYB"),
    "sp500": ("yf", "^GSPC"),
    "vix": ("yf", "^VIX"),
    "ust_2y": ("alfred", "DGS2"),
    "ust_10y": ("alfred", "DGS10"),
    "spread_2s10s": ("alfred", "T10Y2Y"),
    "breakeven_5y": ("alfred", "T5YIE"),
    "breakeven_10y": ("alfred", "T10YIE"),
    "gasoline_retail": ("alfred", "GASREGW"),
    "cpi_headline_yoy": ("alfred", "CPIAUCSL"),  # yoy computed from vintages
    "cpi_core_yoy": ("alfred", "CPILFESL"),
    "cpi_energy_yoy": ("alfred", "CPIENGSL"),
    "cpi_food_yoy": ("alfred", "CPIUFDSL"),
    "cpi_shelter_yoy": ("alfred", "CUSR0000SAH1"),
    "pce_core_yoy": ("alfred", "PCEPILFE"),
    "unemployment": ("alfred", "UNRATE"),
    "indpro_yoy": ("alfred", "INDPRO"),
    "retail_sales_yoy": ("alfred", "RSAFS"),
    "fed_funds_target": ("alfred", "DFEDTARU"),
    "fed_funds_eff": ("alfred", "DFF"),
    "eia_crude_inv": ("eia", "PET.WCESTUS1.W"),
    # curve points, ff futures, OPEC block, GPR/shipping: vendor CSVs — see docs/ARCHITECTURE.md
}

ALFRED_BASE = "https://api.stlouisfed.org/fred"
EIA_BASE = "https://api.eia.gov/v2"


@retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=2, max=20))
def _get(url: str, params: dict) -> dict:
    r = httpx.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def fetch_alfred(series: str, api_key: str, start: date, end: date) -> pd.DataFrame:
    """ALFRED vintages: every observation carries its realtime (publication) window."""
    js = _get(
        f"{ALFRED_BASE}/series/observations",
        {
            "series_id": series, "api_key": api_key, "file_type": "json",
            "realtime_start": start.isoformat(), "realtime_end": end.isoformat(),
            "observation_start": start.isoformat(), "observation_end": end.isoformat(),
        },
    )
    rows = [
        {
            "obs_date": date.fromisoformat(o["date"]),
            "published_at": date.fromisoformat(o["realtime_start"]),
            "value": float(o["value"]),
        }
        for o in js.get("observations", [])
        if o.get("value") not in (None, ".")
    ]
    return pd.DataFrame(rows)


def fetch_yf(symbol: str, start: date, end: date) -> pd.DataFrame:
    import yfinance as yf  # [live] extra

    df = yf.download(symbol, start=start.isoformat(), end=end.isoformat(), progress=False)
    close = df["Close"] if "Close" in df else df.iloc[:, 0]
    out = close.reset_index()
    out.columns = ["obs_date", "value"]
    out["obs_date"] = out["obs_date"].dt.date
    out["published_at"] = out["obs_date"]  # market data publishes same-day
    return out.dropna()


def fetch_eia(series: str, api_key: str, start: date, end: date) -> pd.DataFrame:
    js = _get(
        f"{EIA_BASE}/seriesid/{series}",
        {"api_key": api_key, "start": start.isoformat(), "end": end.isoformat()},
    )
    rows = []
    for o in js.get("response", {}).get("data", []):
        od = date.fromisoformat(str(o["period"])[:10])
        rows.append({"obs_date": od, "published_at": od + timedelta(days=5), "value": float(o["value"])})
    return pd.DataFrame(rows)


def fetch_all(settings: Settings, alfred_key: str = "", eia_key: str = "") -> pd.DataFrame:
    """Long-format panel rows for every mapped series. YoY transforms are applied
    vintage-by-vintage so the derived series stays as-of correct."""
    frames = []
    for sid, (src, sym) in SOURCE_MAP.items():
        if src == "alfred":
            df = fetch_alfred(sym, alfred_key, settings.world_start - timedelta(days=400), settings.asof_date)
            if sid.endswith("_yoy") and not df.empty:  # index level -> YoY %, per vintage
                df = df.sort_values(["published_at", "obs_date"])
                df = df.assign(
                    value=lambda x: x.groupby("published_at").value.transform(
                        lambda v: (v / v.shift(12) - 1.0) * 100.0
                    )
                ).dropna()
        elif src == "yf":
            df = fetch_yf(sym, settings.world_start, settings.asof_date)
        else:
            df = fetch_eia(sym, eia_key, settings.world_start, settings.asof_date)
        df["series_id"] = sid
        frames.append(df[["series_id", "obs_date", "published_at", "value"]])
    return pd.concat(frames, ignore_index=True)
