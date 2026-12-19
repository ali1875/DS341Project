#!/usr/bin/env python
"""
DS341 - Build the single project dataset
========================================
Combines three sources into ONE CSV (one row per market x commodity x month):

  1. WFP Global Food Prices - the yearly CSVs you downloaded from HDX (2016-2023)
  2. Open-Meteo Historical Weather API - monthly rainfall / temperature (downloaded automatically)
  3. World Bank country metadata - region and income group (downloaded automatically)

Usage (Windows example)
-----------------------
    pip install pandas numpy requests
    python build_dataset.py --wfp-dir "D:\\DS-341 Project\\Data" --out "D:\\DS-341 Project\\food_price_dataset_2016_2022.csv"

Other options
    --skip-weather   build without weather (debugging only)
    --refresh        ignore cached World Bank / weather downloads

Design rules (these are the points to defend in the viva)
---------------------------------------------------------
* Every rolling feature uses only information available at month t (no look-ahead).
* Train on data through 2022, test on 2023. Usable training rows start in Jun 2018
  because the warm-up needs 12 months of prices (for yoy), 6 months (for yoy6) and
  12 months of yoy6 history (trailing 36-month window, minimum 12 values).
* Target `spike_next`: sustained spike state in month t+1, defined relative to the
  series' OWN history. A series is in a spike state in month s when its 6-month mean
  of year-on-year log price change (`yoy6`) is above its own trailing 36-month mean
  plus 1 standard deviation. The target at month t is the state in month t+1.
* The earlier one-month jump target (`jump_next`: next-month log change > max(mean +
  2 sd of past 12 months, 0.10)) is kept as `jump_next` for comparison; it is much
  rarer and is not the main modelling target.
* Weather anomalies use a climatology computed on the TRAINING period only.
* Gaps are filled only when they are a single month; longer gaps stay missing.
* Exchange-rate change is implied from WFP itself (price / usdprice).
* Non-food rows (exchange rate, fuel, wages) are removed; quality variants are grouped (Rice, Wheat flour ...).
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

log = logging.getLogger("build_dataset")

CACHE = Path("cache")          # World Bank + weather downloads are cached here so re-runs are fast

CFG = {
    # study window: train 2016-2022, test 2023
    "start": "2016-01-01",
    "end": "2023-12-01",
    "train_end": "2022-12-01",
    # filters
    "price_types": ["Retail", "Wholesale"],
    "max_gap": 1,                        # fill gaps of at most this many months
    # coverage rule
    "min_obs_pre": 48,                   # observed months up to train_end (of 84)
    "min_obs_post": 12,                  # observed months after train_end (of 12)
    "n_commodities": 8,                  # most widely reported food commodity groups
    "n_countries": 20,                   # countries with most qualifying series
    "min_commodities_per_country": 3,
    "max_markets_per_country_commodity": 5,
    # spike definition: next-month log change > max(mean + K*sd of past window, MIN_JUMP)
    "spike_window": 12,
    "spike_k": 2.0,
    "spike_min_jump": 0.10,
    # spike-episode target (next month): 6-month mean of yoy log change > own past 36m mean + 1 sd
    "spike_smooth_months": 6,
    "spike_hist_months": 36,
    "spike_state_z": 1.0,
    # weather
    "weather_grid": 0.5,                 # degrees; markets are snapped to this grid
    "weather_chunk": 5,                  # locations per API request
}

# one series = one price line. commodity_group (e.g. "Rice") is carried along for selection.
SERIES_KEYS = ["countryiso3", "admin1", "market", "commodity", "unit", "pricetype", "currency",
               "commodity_group"]

WFP_COLS = ["countryiso3", "date", "admin1", "market", "latitude", "longitude", "category",
            "commodity", "unit", "priceflag", "pricetype", "currency", "price", "usdprice"]

OPEN_METEO = "https://archive-api.open-meteo.com/v1/archive"
WORLD_BANK = "https://api.worldbank.org/v2/country"


# --------------------------------------------------------------------------- #
# 1. Load WFP yearly files
# --------------------------------------------------------------------------- #
def _sniff_sep(path: Path) -> str:
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        first = f.readline()
    return "\t" if first.count("\t") > first.count(",") else ","


def _parse_dates(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s, format="%m/%d/%Y", errors="coerce")
    bad = d.isna()
    if bad.any():                                   # other formats (e.g. 2023-01-15)
        d[bad] = pd.to_datetime(s[bad], errors="coerce")
    return d


def load_wfp_folder(folder: Path, cfg: dict) -> pd.DataFrame:
    """Read every CSV in the folder, filtering each one BEFORE combining (keeps memory low)."""
    files = sorted(Path(folder).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No .csv files found in {folder}")
    parts, total = [], 0
    for fp in files:
        raw = pd.read_csv(fp, sep=_sniff_sep(fp), low_memory=False, encoding="utf-8-sig",
                          usecols=lambda c: c.strip() in WFP_COLS)
        raw.columns = [c.strip() for c in raw.columns]
        missing = set(WFP_COLS) - set(raw.columns)
        if missing:
            raise ValueError(f"{fp.name} is missing columns: {sorted(missing)}")
        raw = raw[~raw["date"].astype(str).str.startswith("#")]     # HXL tag row, if present
        total += len(raw)
        part = clean_wfp(raw, cfg)
        log.info("  %s: %d rows read, %d kept", fp.name, len(raw), len(part))
        parts.append(part)
    df = pd.concat(parts, ignore_index=True)
    log.info("WFP: %d rows read from %d files, %d kept after cleaning", total, len(files), len(df))
    return df


def clean_wfp(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df = df.copy()
    for c in ["latitude", "longitude", "price", "usdprice"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["date"] = _parse_dates(df["date"].astype(str))
    df = df.dropna(subset=["date", "price", "usdprice", "latitude", "longitude", "countryiso3"])
    df = df[(df["price"] > 0) & (df["usdprice"] > 0)]
    df = df[df["category"].astype(str).str.lower() != "non-food"]   # drops exchange rate, fuel, wages
    df = df[~df["priceflag"].astype(str).str.lower().str.contains("forecast")]
    df = df[df["pricetype"].isin(cfg["price_types"])]
    df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
    df = df[(df["month"] >= cfg["start"]) & (df["month"] <= cfg["end"])]
    df["admin1"] = df["admin1"].fillna("")
    # group quality variants: "Rice (high quality)" -> "Rice"
    df["commodity_group"] = (df["commodity"].astype(str)
                             .str.replace(r"\s*\(.*\)", "", regex=True).str.strip())
    return df.drop(columns=["category", "priceflag", "date"])


def to_monthly(df: pd.DataFrame) -> pd.DataFrame:
    """One row per series-month (duplicates averaged)."""
    g = df.groupby(SERIES_KEYS + ["month"], as_index=False).agg(
        price=("price", "mean"), usdprice=("usdprice", "mean"),
        lat=("latitude", "mean"), lon=("longitude", "mean"),
    )
    g["series_id"] = g[SERIES_KEYS].astype(str).agg("|".join, axis=1)
    return g


def select_scope(monthly: pd.DataFrame, cfg: dict):
    """Apply the stated coverage rule. Returns (selected series table, summary dict)."""
    m = monthly.copy()
    m["is_pre"] = m["month"] <= cfg["train_end"]
    s = m.groupby(["series_id"] + SERIES_KEYS).agg(
        n_pre=("is_pre", "sum"), n_obs=("month", "size")).reset_index()
    s["n_post"] = s["n_obs"] - s["n_pre"]
    qual = s[(s["n_pre"] >= cfg["min_obs_pre"]) & (s["n_post"] >= cfg["min_obs_post"])]

    top_comm = (qual.groupby("commodity_group")["countryiso3"].nunique()
                .sort_values(ascending=False).head(cfg["n_commodities"]))
    qual = qual[qual["commodity_group"].isin(top_comm.index)]
    # one series per market and commodity group: the variant with the longest history
    qual = (qual.sort_values("n_obs", ascending=False)
            .drop_duplicates(["countryiso3", "admin1", "market", "commodity_group"]))
    # cap markets per country-commodity so large countries do not dominate
    qual = qual.groupby(["countryiso3", "commodity_group"]).head(cfg["max_markets_per_country_commodity"])

    c = qual.groupby("countryiso3").agg(n_series=("series_id", "size"),
                                         n_comm=("commodity_group", "nunique"))
    c = c[c["n_comm"] >= cfg["min_commodities_per_country"]]
    top_c = c.sort_values("n_series", ascending=False).head(cfg["n_countries"])
    sel = qual[qual["countryiso3"].isin(top_c.index)].reset_index(drop=True)

    summary = {
        "n_series": int(len(sel)),
        "n_countries": int(sel["countryiso3"].nunique()),
        "n_commodities": int(sel["commodity_group"].nunique()),
        "commodities": {k: int(v) for k, v in top_comm.items()},
        "countries": sorted(sel["countryiso3"].unique().tolist()),
        "rule": (f">= {cfg['min_obs_pre']} observed months up to {cfg['train_end'][:7]} and "
                 f">= {cfg['min_obs_post']} after; top {cfg['n_commodities']} commodity groups by number of "
                 f"countries; one series per market and commodity; top {cfg['n_countries']} countries by "
                 f"qualifying series (>= {cfg['min_commodities_per_country']} commodities); max "
                 f"{cfg['max_markets_per_country_commodity']} markets per country-commodity"),
    }
    return sel, summary


# --------------------------------------------------------------------------- #
# 2. World Bank and weather downloads
# --------------------------------------------------------------------------- #
def fetch_world_bank(refresh: bool = False) -> pd.DataFrame:
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / "worldbank_countries.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache)
    r = requests.get(WORLD_BANK, params={"format": "json", "per_page": 400}, timeout=60)
    r.raise_for_status()
    rows = []
    for c in r.json()[1]:
        if c["region"]["value"] == "Aggregates":
            continue
        rows.append({
            "countryiso3": c["id"],
            "country_name": c["name"],
            "region": c["region"]["value"],
            "income_group": c["incomeLevel"]["value"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)
    return df


def _open_meteo_request(chunk, cfg, retries: int = 5):
    params = {
        "latitude": ",".join(str(p[0]) for p in chunk),
        "longitude": ",".join(str(p[1]) for p in chunk),
        "start_date": pd.Timestamp(cfg["start"]).strftime("%Y-%m-%d"),
        "end_date": (pd.Timestamp(cfg["end"]) + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d"),
        "daily": "temperature_2m_mean,precipitation_sum",
        "timezone": "UTC",
    }
    for attempt in range(retries):
        r = requests.get(OPEN_METEO, params=params, timeout=120)
        if r.status_code == 429:                       # rate limited -> back off
            wait = 30 * (attempt + 1)
            log.warning("Open-Meteo rate limit, sleeping %ss", wait)
            time.sleep(wait)
            continue
        r.raise_for_status()
        payload = r.json()
        return payload if isinstance(payload, list) else [payload]
    raise RuntimeError("Open-Meteo kept rate limiting; re-run later (progress is cached).")


def fetch_weather(points: list[tuple[float, float]], cfg: dict) -> pd.DataFrame:
    """Monthly rainfall total and mean temperature for each grid point. Resumable."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / "weather_monthly.csv"
    done: set = set()
    if cache.exists():
        old = pd.read_csv(cache)
        done = set(zip(old["glat"].round(4), old["glon"].round(4)))
    todo = [p for p in points if p not in done]
    log.info("Weather: %d grid points total, %d to download", len(points), len(todo))

    size = cfg["weather_chunk"]
    for i in range(0, len(todo), size):
        chunk = todo[i:i + size]
        items = _open_meteo_request(chunk, cfg)
        frames = []
        for (glat, glon), item in zip(chunk, items):
            d = pd.DataFrame({
                "date": pd.to_datetime(item["daily"]["time"]),
                "temp": item["daily"]["temperature_2m_mean"],
                "precip": item["daily"]["precipitation_sum"],
            }).set_index("date")
            m = d.resample("MS").agg({"temp": "mean", "precip": lambda x: x.sum(min_count=1)}).reset_index()
            m = m.rename(columns={"date": "month"})
            m["glat"], m["glon"] = glat, glon
            frames.append(m)
        out = pd.concat(frames)
        out.to_csv(cache, mode="a", header=not cache.exists(), index=False)
        log.info("  weather %d/%d", min(i + size, len(todo)), len(todo))
        time.sleep(1.0)

    w = pd.read_csv(cache, parse_dates=["month"])
    w["glat"], w["glon"] = w["glat"].round(4), w["glon"].round(4)
    return w.drop_duplicates(["glat", "glon", "month"])


# --------------------------------------------------------------------------- #
# 3. Feature engineering
# --------------------------------------------------------------------------- #
def _series_features(g: pd.DataFrame, idx: pd.DatetimeIndex, cfg: dict) -> pd.DataFrame:
    s = g.set_index("month")["price"].reindex(idx)
    na = s.isna()
    run_id = (na != na.shift()).cumsum()
    run_len = na.groupby(run_id).transform("sum")
    fillable = na & (run_len <= cfg["max_gap"]) & s.ffill().notna() & s.bfill().notna()
    sf = s.interpolate(limit_area="inside").where(~na | fillable)

    lp = np.log(sf)
    ret = lp.diff()
    w, k, jump = cfg["spike_window"], cfg["spike_k"], cfg["spike_min_jump"]

    out = pd.DataFrame(index=idx)
    out["price"] = sf
    out["filled"] = (fillable & sf.notna()).astype(int)
    out["lp"] = lp
    out["ret"] = ret
    for L in (1, 2, 3):
        out[f"ret_lag{L}"] = ret.shift(L)
    out["ret_3m"] = lp - lp.shift(3)
    out["ret_6m"] = lp - lp.shift(6)
    out["vol_6m"] = ret.rolling(6, min_periods=4).std()
    out["vol_12m"] = ret.rolling(12, min_periods=8).std()
    out["price_vs_12m"] = lp - lp.rolling(12, min_periods=8).mean()

    # Spike definition. mu/sd use returns up to and including month t only.
    mu = ret.rolling(w, min_periods=8).mean()
    sd = ret.rolling(w, min_periods=8).std()
    thr = (mu + k * sd).clip(lower=jump)
    nxt = ret.shift(-1)
    out["spike_thr"] = thr
    out["jump_next"] = (nxt > thr).astype(float).where(nxt.notna() & thr.notna())
    thr_prev = thr.shift(1)
    out["spike_now"] = (ret > thr_prev).astype(float).where(ret.notna() & thr_prev.notna())
    return out[out["lp"].notna()].drop(columns="lp")


def country_fx(monthly_sel: pd.DataFrame, idx: pd.DatetimeIndex, cfg: dict) -> pd.DataFrame:
    """Implied exchange rate (local currency per USD) from WFP price / usdprice."""
    m = monthly_sel.copy()
    m["fx"] = m["price"] / m["usdprice"]
    fx = m.groupby(["countryiso3", "currency", "month"])["fx"].median().reset_index()
    frames = []
    for (iso, cur), g in fx.groupby(["countryiso3", "currency"]):
        s = g.set_index("month")["fx"].reindex(idx)
        na = s.isna()
        run_id = (na != na.shift()).cumsum()
        run_len = na.groupby(run_id).transform("sum")
        fillable = na & (run_len <= cfg["max_gap"]) & s.ffill().notna() & s.bfill().notna()
        s = s.interpolate(limit_area="inside").where(~na | fillable)
        r = np.log(s).diff()
        frames.append(pd.DataFrame({
            "countryiso3": iso, "currency": cur, "month": idx,
            "fx_ret_1": r.values,
            "fx_ret_3": (np.log(s) - np.log(s).shift(3)).values,
            "fx_vol_6": r.rolling(6, min_periods=4).std().values,
        }))
    return pd.concat(frames, ignore_index=True)


def weather_anomalies(w: pd.DataFrame, train_end: str) -> pd.DataFrame:
    """Standardised anomalies vs a month-of-year climatology from the TRAINING period only."""
    w = w.copy()
    w["m"] = w["month"].dt.month
    ref = w[w["month"] <= train_end]
    st = ref.groupby(["glat", "glon", "m"]).agg(
        p_mu=("precip", "mean"), p_sd=("precip", "std"),
        t_mu=("temp", "mean"), t_sd=("temp", "std")).reset_index()
    w = w.merge(st, on=["glat", "glon", "m"], how="left")
    w["rain_z"] = ((w["precip"] - w["p_mu"]) / w["p_sd"].where(w["p_sd"] > 0)).clip(-4, 4)
    w["temp_z"] = ((w["temp"] - w["t_mu"]) / w["t_sd"].where(w["t_sd"] > 0)).clip(-4, 4)
    w = w.sort_values(["glat", "glon", "month"])
    w["rain_z_3m"] = w.groupby(["glat", "glon"])["rain_z"].transform(
        lambda s: s.rolling(3, min_periods=2).mean())
    return w[["glat", "glon", "month", "rain_z", "rain_z_3m", "temp_z"]]


def snap(x: pd.Series, grid: float) -> pd.Series:
    return ((x / grid).round() * grid).round(4)


def build_panel(monthly: pd.DataFrame, selected: pd.DataFrame, wb: pd.DataFrame,
                weather: pd.DataFrame | None, cfg: dict) -> pd.DataFrame:
    idx = pd.date_range(cfg["start"], cfg["end"], freq="MS")
    msel = monthly[monthly["series_id"].isin(selected["series_id"])]

    frames = []
    for sid, g in msel.groupby("series_id"):
        f = _series_features(g, idx, cfg)
        f["series_id"] = sid
        f["lat"], f["lon"] = g["lat"].iloc[0], g["lon"].iloc[0]
        f.index.name = "month"
        frames.append(f.reset_index())
    panel = pd.concat(frames, ignore_index=True)

    meta = selected[["series_id"] + SERIES_KEYS].drop_duplicates("series_id")
    panel = panel.merge(meta, on="series_id", how="left")
    panel = panel.merge(wb, on="countryiso3", how="left")
    panel["commodity_variant"] = panel["commodity"]
    panel["commodity"] = panel["commodity_group"]
    panel = panel.drop(columns="commodity_group")
    panel["country_name"] = panel["country_name"].fillna(panel["countryiso3"])
    panel["region"] = panel["region"].fillna("Unknown")
    panel["income_group"] = panel["income_group"].fillna("Unknown")

    fx = country_fx(msel, idx, cfg)
    panel = panel.merge(fx, on=["countryiso3", "currency", "month"], how="left")

    if weather is not None:
        grid = cfg["weather_grid"]
        panel["glat"], panel["glon"] = snap(panel["lat"], grid), snap(panel["lon"], grid)
        panel = panel.merge(weather_anomalies(weather, cfg["train_end"]),
                            on=["glat", "glon", "month"], how="left")

    panel["year"] = panel["month"].dt.year
    panel["month_num"] = panel["month"].dt.month
    panel["month_sin"] = np.sin(2 * np.pi * panel["month_num"] / 12)
    panel["month_cos"] = np.cos(2 * np.pi * panel["month_num"] / 12)
    panel["period"] = np.where(panel["month"] <= cfg["train_end"], "train", "test")
    panel = panel.sort_values(["series_id", "month"]).reset_index(drop=True)
    return add_history_and_peer_features(panel)


def add_history_and_peer_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Leak-free features known at month t: own history, lags, and same-month peer/global signals.

    Every shift/rolling window ends at t. Same-month peer means exclude the row itself and
    use only other series observed in the same month, so no future information is used.
    """
    d = panel
    g = d.groupby("series_id")

    # own series history (lagged)
    for c in ["ret", "spike_now"]:
        for L in (1, 2, 3, 6):
            d[f"{c}_l{L}"] = g[c].shift(L)
    for L in (1, 3):
        d[f"spike_thr_l{L}"] = g["spike_thr"].shift(L)
    d["ret_max_6"] = g["ret"].transform(lambda s: s.shift(1).rolling(6, min_periods=3).max())
    d["ret_min_6"] = g["ret"].transform(lambda s: s.shift(1).rolling(6, min_periods=3).min())
    d["ret_std_3"] = g["ret"].transform(lambda s: s.shift(1).rolling(3, min_periods=2).std())
    d["spike_cnt_6"] = g["spike_now"].transform(lambda s: s.shift(1).rolling(6, min_periods=3).sum())
    d["spike_cnt_12"] = g["spike_now"].transform(lambda s: s.shift(1).rolling(12, min_periods=6).sum())
    d["ret_12m_sum"] = g["ret"].transform(lambda s: s.shift(1).rolling(12, min_periods=6).sum())
    d["thr_rel"] = d["spike_thr"] / (d["vol_12m"] + 1e-4)
    d["thr_gap"] = d["spike_thr"] - d["ret"]
    d["ret_over_thr"] = d["ret"] / d["spike_thr"].replace(0, np.nan)

    # exchange-rate history
    for L in (1, 2, 3):
        d[f"fx_ret_1_l{L}"] = g["fx_ret_1"].shift(L)
    d["fx_ret_6"] = g["fx_ret_1"].transform(lambda s: s.rolling(6, min_periods=4).sum())
    d["fx_ret_12"] = g["fx_ret_1"].transform(lambda s: s.rolling(12, min_periods=8).sum())
    d["fx_abs_1"] = d["fx_ret_1"].abs()
    d["fx_abs_l1"] = g["fx_abs_1"].shift(1)

    # weather lags (only past months)
    for c in ["rain_z", "temp_z"]:
        for L in (1, 2):
            d[f"{c}_l{L}"] = g[c].shift(L)
    d["rain_z_3m_l1"] = g["rain_z_3m"].shift(1)

    # calendar time index
    d["t_index"] = (d["month"].dt.year - 2016) * 12 + d["month"].dt.month

    # same-month peer features (leave-one-out mean over other series)
    def loo(keys, col):
        gg = d.groupby(keys + ["month"])[col]
        s, n = gg.transform("sum"), gg.transform("count")
        own, own_n = d[col].fillna(0), d[col].notna().astype(int)
        return (s - own) / (n - own_n).replace(0, np.nan)

    for name, keys in [("cc", ["countryiso3", "commodity"]),
                       ("cty", ["countryiso3"]),
                       ("comm", ["commodity"]),
                       ("reg", ["region", "commodity"])]:
        d[f"{name}_ret_others"] = loo(keys, "ret")
        d[f"{name}_spike_others"] = loo(keys, "spike_now")
        d[f"{name}_ret_l1"] = g[f"{name}_ret_others"].shift(1)
        d[f"{name}_spike_l1"] = g[f"{name}_spike_others"].shift(1)
    d["glob_ret"] = d.groupby("month")["ret"].transform("median")
    d["glob_spike_share"] = d.groupby("month")["spike_now"].transform("mean")
    d["glob_ret_l1"] = g["glob_ret"].shift(1)
    d["glob_spike_l1"] = g["glob_spike_share"].shift(1)
    d["ret_vs_cc"] = d["ret"] - d["cc_ret_others"]
    d["ret_vs_cty"] = d["ret"] - d["cty_ret_others"]
    for c in ["cc_spike_others", "cty_spike_others", "glob_spike_share", "cty_ret_others"]:
        d[c + "_roll3"] = g[c].transform(lambda s: s.rolling(3, min_periods=2).mean())

    # ------------------------------------------------------------------ #
    # Sustained spike-episode target and its leak-free history features
    # ------------------------------------------------------------------ #
    # yoy = log price change over 12 months. yoy6 = its 6-month average (smooth annual inflation).
    # Spike state at month s: yoy6_s > mean(yoy6 over the past 36 months before s) + 1 sd.
    # Target at t: spike state at t+1. Features at t only use information up to t.
    gs = d.groupby("series_id")
    d["log_price"] = np.log(d["price"])
    d["yoy"] = d["log_price"] - gs["log_price"].shift(12)
    d["yoy_l1"] = gs["yoy"].shift(1)
    d["yoy_l2"] = gs["yoy"].shift(2)
    d["yoy_l3"] = gs["yoy"].shift(3)
    d["yoy_ma36"] = gs["yoy"].transform(lambda s: s.shift(1).rolling(36, min_periods=16).mean())
    d["yoy_sd36"] = gs["yoy"].transform(lambda s: s.shift(1).rolling(36, min_periods=16).std())
    d["yoy_z"] = (d["yoy"] - d["yoy_ma36"]) / d["yoy_sd36"]
    for k in (3, 6):
        d[f"yoy{k}"] = gs["yoy"].transform(lambda s, k=k: s.rolling(k, min_periods=k).mean())
        d[f"yoy{k}_ma"] = gs[f"yoy{k}"].transform(lambda s: s.shift(1).rolling(36, min_periods=12).mean())
        d[f"yoy{k}_sd"] = gs[f"yoy{k}"].transform(lambda s: s.shift(1).rolling(36, min_periods=12).std())
        d[f"yoy{k}_z"] = (d[f"yoy{k}"] - d[f"yoy{k}_ma"]) / d[f"yoy{k}_sd"]
        for L in (1, 2, 3, 6, 12):
            d[f"yoy{k}_l{L}"] = gs[f"yoy{k}"].shift(L)
    for k in (3, 6, 12, 24):
        d[f"sma{k}"] = gs["log_price"].transform(lambda s, k=k: s.rolling(k, min_periods=k).mean())
        d[f"sma{k}_l1"] = gs[f"sma{k}"].shift(1)
        d[f"sma{k}_slope"] = d[f"sma{k}"] - gs[f"sma{k}"].shift(3)
    d["sma3_sma24_gap"] = d["sma3"] - d["sma24"]
    d["sma6_sma24_gap"] = d["sma6"] - d["sma24"]
    d["z12"] = (d["log_price"] - d["sma12"]) / gs["log_price"].transform(
        lambda s: s.rolling(12, min_periods=8).std())
    d["z12_l1"] = gs["z12"].shift(1)

    z = 1.0
    d["yoy6_thr_at_t"] = d["yoy6_ma"] + z * d["yoy6_sd"]
    valid_now = d["yoy6"].notna() & d["yoy6_thr_at_t"].notna()
    d["spike_state_now"] = (d["yoy6"] > d["yoy6_thr_at_t"]).astype(float).where(valid_now)
    yoy6_next = gs["yoy6"].shift(-1)
    valid_target = yoy6_next.notna() & d["yoy6_thr_at_t"].notna()
    d["spike_next"] = (yoy6_next > d["yoy6_thr_at_t"]).astype(float).where(valid_target)
    d = d.replace([np.inf, -np.inf], np.nan)
    return d


# --------------------------------------------------------------------------- #
# 4. Orchestration
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wfp-dir", required=True, help="folder containing the yearly WFP CSV files")
    ap.add_argument("--out", default="food_price_dataset_2016_2022.csv", help="path of the single output CSV")
    ap.add_argument("--refresh", action="store_true", help="ignore cached World Bank / weather downloads")
    ap.add_argument("--skip-weather", action="store_true", help="debug only: no weather features")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    clean = load_wfp_folder(Path(args.wfp_dir), CFG)
    monthly = to_monthly(clean)
    del clean
    selected, summary = select_scope(monthly, CFG)
    log.info("Scope: %d series, %d countries, %d commodity groups",
             summary["n_series"], summary["n_countries"], summary["n_commodities"])
    if summary["n_series"] == 0:
        raise SystemExit("No series passed the coverage rule - check the WFP files / relax CFG min_obs_*.")

    wb = fetch_world_bank(args.refresh)

    weather = None
    if not args.skip_weather:
        pts = selected.merge(monthly[["series_id", "lat", "lon"]].drop_duplicates("series_id"), on="series_id")
        grid = CFG["weather_grid"]
        points = sorted(set(zip(snap(pts["lat"], grid), snap(pts["lon"], grid))))
        weather = fetch_weather(points, CFG)

    panel = build_panel(monthly, selected, wb, weather, CFG)
    summary.update({
        "n_rows": int(len(panel)),
        "spike_rate_all": float(panel["spike_next"].mean()),
        "spike_rate_train": float(panel.loc[panel["period"] == "train", "spike_next"].mean()),
        "spike_rate_test": float(panel.loc[panel["period"] == "test", "spike_next"].mean()),
        "jump_rate_all": float(panel["jump_next"].mean()),
        "jump_rate_train": float(panel.loc[panel["period"] == "train", "jump_next"].mean()),
        "jump_rate_test": float(panel.loc[panel["period"] == "test", "jump_next"].mean()),
        "target_definition": ("spike state next month: 6-month mean of yoy log price change exceeds "
                              "the series' own trailing 36-month mean + 1 sd"),
        "config": CFG,
    })
    fl = panel.select_dtypes("float").columns
    panel[fl] = panel[fl].round(5)
    panel.to_csv(out, index=False)
    labeled = panel.dropna(subset=["spike_next"])
    labeled_path = out.with_name(out.stem + "_labeled.csv")
    labeled.to_csv(labeled_path, index=False)
    out.with_name(out.stem + "_scope.json").write_text(json.dumps(summary, indent=2))
    log.info("Saved %d rows x %d columns -> %s", len(panel), panel.shape[1], out)
    log.info("Saved %d labeled rows -> %s", len(labeled), labeled_path)
    log.info("Spike rate: train %.3f / test %.3f (check these look sensible)",
             summary["spike_rate_train"], summary["spike_rate_test"])


if __name__ == "__main__":
    main()