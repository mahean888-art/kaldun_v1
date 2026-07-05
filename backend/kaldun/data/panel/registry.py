"""The panel: ~40 daily/weekly/monthly series the world state observes and forecasts.

Each series declares its publication lag (as-of discipline) and transform.
Blocks double as the numeric occlusion groups for attribution.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SeriesSpec:
    id: str
    name: str
    block: str  # energy | risk | macro | policy | market
    unit: str
    freq: str  # D | W | M
    pub_lag_days: int
    transform: str = "level"  # level | log
    description: str = ""
    quantize: float = 0.0  # decode grid: 0.125 for policy-rate steps, 1.0 for counts, 0 = continuous


REGISTRY: list[SeriesSpec] = [
    # --- energy ---------------------------------------------------------------
    SeriesSpec("brent_spot", "Brent crude spot", "energy", "$/bbl", "D", 0, "log"),
    SeriesSpec("wti_spot", "WTI crude spot", "energy", "$/bbl", "D", 0, "log"),
    SeriesSpec("brent_m1", "Brent 1m future", "energy", "$/bbl", "D", 0, "log"),
    SeriesSpec("brent_m3", "Brent 3m future", "energy", "$/bbl", "D", 0, "log"),
    SeriesSpec("brent_m6", "Brent 6m future", "energy", "$/bbl", "D", 0, "log"),
    SeriesSpec("brent_m12", "Brent 12m future", "energy", "$/bbl", "D", 0, "log"),
    SeriesSpec("ovx", "Oil volatility index (OVX)", "energy", "pts", "D", 0, "log"),
    SeriesSpec("gasoline_retail", "US retail gasoline, regular", "energy", "$/gal", "D", 0),
    SeriesSpec("nat_gas", "Henry Hub natural gas", "energy", "$/MMBtu", "D", 0, "log"),
    SeriesSpec("crack_spread", "3-2-1 crack spread", "energy", "$/bbl", "D", 0),
    SeriesSpec("eia_crude_inv", "EIA crude inventories", "energy", "M bbl", "W", 5),
    SeriesSpec("opec_quota", "OPEC+ production quota", "energy", "mb/d", "D", 0),
    SeriesSpec("opec_compliance", "OPEC+ quota compliance", "energy", "%", "M", 14),
    SeriesSpec("opec_spare", "OPEC spare capacity", "energy", "mb/d", "M", 14),
    SeriesSpec("opec_members", "OPEC member count", "energy", "count", "D", 0, quantize=1.0),
    SeriesSpec("tanker_rates", "VLCC tanker rates", "energy", "k$/day", "D", 0, "log"),
    # --- risk ------------------------------------------------------------------
    # risk indices publish with a lag (real-world GPR is reconstructed after the fact),
    # so same-day shock information reaches the state through the news pathway first
    SeriesSpec("gpr_index", "Geopolitical risk index", "risk", "idx", "D", 4),
    SeriesSpec("shipping_risk", "Shipping / chokepoint risk index", "risk", "idx", "D", 4),
    # --- macro -------------------------------------------------------------------
    SeriesSpec("cpi_headline_yoy", "CPI, headline YoY", "macro", "%", "M", 13),
    SeriesSpec("cpi_core_yoy", "CPI, core YoY", "macro", "%", "M", 13),
    SeriesSpec("cpi_energy_yoy", "CPI, energy YoY", "macro", "%", "M", 13),
    SeriesSpec("cpi_food_yoy", "CPI, food YoY", "macro", "%", "M", 13),
    SeriesSpec("cpi_shelter_yoy", "CPI, shelter YoY", "macro", "%", "M", 13),
    SeriesSpec("pce_core_yoy", "PCE, core YoY", "macro", "%", "M", 28),
    SeriesSpec("breakeven_5y", "5y TIPS breakeven", "macro", "%", "D", 0),
    SeriesSpec("breakeven_10y", "10y TIPS breakeven", "macro", "%", "D", 0),
    SeriesSpec("unemployment", "Unemployment rate", "macro", "%", "M", 7),
    SeriesSpec("gdp_nowcast", "GDP nowcast (annualized)", "macro", "%", "W", 3),
    SeriesSpec("retail_sales_yoy", "Retail sales YoY", "macro", "%", "M", 14),
    SeriesSpec("indpro_yoy", "Industrial production YoY", "macro", "%", "M", 16),
    # --- policy ----------------------------------------------------------------
    SeriesSpec("fed_funds_target", "Fed funds target (upper)", "policy", "%", "D", 0, quantize=0.125),
    SeriesSpec("fed_funds_eff", "Fed funds effective", "policy", "%", "D", 1),
    SeriesSpec("ff_fut_1m", "Fed funds implied, 1m", "policy", "%", "D", 0),
    SeriesSpec("ff_fut_3m", "Fed funds implied, 3m", "policy", "%", "D", 0),
    SeriesSpec("ff_fut_6m", "Fed funds implied, 6m", "policy", "%", "D", 0),
    SeriesSpec("ff_fut_12m", "Fed funds implied, 12m", "policy", "%", "D", 0),
    # --- market -----------------------------------------------------------------
    SeriesSpec("ust_2y", "2y Treasury yield", "market", "%", "D", 0),
    SeriesSpec("ust_10y", "10y Treasury yield", "market", "%", "D", 0),
    SeriesSpec("spread_2s10s", "2s10s spread", "market", "bp", "D", 0),
    SeriesSpec("dxy", "Dollar index (DXY)", "market", "idx", "D", 0),
    SeriesSpec("sp500", "S&P 500", "market", "idx", "D", 0, "log"),
    SeriesSpec("vix", "VIX", "market", "pts", "D", 0, "log"),
]

REGISTRY_BY_ID: dict[str, SeriesSpec] = {s.id: s for s in REGISTRY}
BLOCKS: list[str] = sorted({s.block for s in REGISTRY})


def series_ids() -> list[str]:
    return [s.id for s in REGISTRY]
