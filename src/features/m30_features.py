"""
Causal M30 feature engineering built from raw M1 Bid/Ask Parquet files.

Strictly follows ARCHITECTURE_FINAL_V1.md (v1.1):
  - Bar key is (signal_ts_utc, currency_pair) where signal_ts_utc = M30 bar CLOSE in UTC.
  - All features at signal_ts_utc = T depend ONLY on M1 bars with close_ts_utc <= T.
  - Preserves Bid and Ask separately; never fabricates or interpolates missing market bars.
  - DST-aware New York rollover flag (America/New_York 16:45-17:30 ET) without dropping raw rows.
  - Leave-One-Out (LOO) equal-weighted USD factor excluding the target pair (replaces DXY).
"""

from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd


def pip_size(instrument: str) -> float:
    """Return 1 pip in price units (0.01 for JPY pairs, 0.0001 otherwise)."""
    return 0.01 if instrument.upper().endswith("JPY") else 0.0001


def _is_us_edt_fallback(ts_utc: dt.datetime) -> bool:
    """Exact US DST rule (2007+): 2nd Sunday in March 07:00 UTC -> 1st Sunday in Nov 06:00 UTC."""
    y = ts_utc.year
    # 2nd Sunday in March
    mar1 = dt.datetime(y, 3, 1, tzinfo=dt.timezone.utc)
    first_sun_mar = 1 + (6 - mar1.weekday()) % 7
    dst_start = dt.datetime(y, 3, first_sun_mar + 7, 7, 0, tzinfo=dt.timezone.utc)
    # 1st Sunday in November
    nov1 = dt.datetime(y, 11, 1, tzinfo=dt.timezone.utc)
    first_sun_nov = 1 + (6 - nov1.weekday()) % 7
    dst_end = dt.datetime(y, 11, first_sun_nov, 6, 0, tzinfo=dt.timezone.utc)
    return dst_start <= ts_utc < dst_end


def compute_ny_rollover_flags(ts_utc_series: pd.Series) -> pd.Series:
    """
    Flag timestamps falling inside New York rollover window (16:45 to 17:30 America/New_York).
    Uses zoneinfo('America/New_York') when tzdata is available, with exact US DST fallback.
    """
    ts = pd.to_datetime(ts_utc_series, utc=True)
    try:
        ny_tz = ZoneInfo("America/New_York")
        ny_ts = ts.dt.tz_convert(ny_tz)
        mins = ny_ts.dt.hour * 60 + ny_ts.dt.minute
        return ((mins >= 16 * 60 + 45) & (mins <= 17 * 60 + 30)).astype(bool)
    except ZoneInfoNotFoundError:
        flags = []
        for t in ts:
            t_py = t.to_pydatetime()
            offset_h = -4 if _is_us_edt_fallback(t_py) else -5
            ny_t = t_py + dt.timedelta(hours=offset_h)
            mins = ny_t.hour * 60 + ny_t.minute
            flags.append(16 * 60 + 45 <= mins <= 17 * 60 + 30)
        return pd.Series(flags, index=ts.index, dtype=bool)


def aggregate_m1_to_m30(m1_df: pd.DataFrame, instrument: str) -> pd.DataFrame:
    """
    Aggregate complete M1 Bid/Ask bars into M30 bars indexed by signal_ts_utc (bar CLOSE).

    An M1 bar with open_ts_utc in [12:00, 12:29] belongs to the M30 bucket whose
    open_ts_utc is 12:00 UTC and whose signal_ts_utc (bar close) is 12:30 UTC.
    """
    if m1_df.empty:
        raise ValueError(f"M1 DataFrame for {instrument} is empty.")

    df = m1_df.copy()
    if "complete" in df.columns:
        df = df[df["complete"] == True].copy()  # noqa: E712
    if df.empty:
        raise ValueError(f"No complete M1 bars available for {instrument}.")

    df["open_ts_utc"] = pd.to_datetime(df["open_ts_utc"], utc=True)
    df = df.sort_values("open_ts_utc").drop_duplicates(subset=["open_ts_utc"], keep="last")

    pip = pip_size(instrument)
    df["mid_close"] = 0.5 * (df["bid_close"] + df["ask_close"])
    df["spread_pips"] = (df["ask_close"] - df["bid_close"]) / pip

    # 1-minute log return only across contiguous bars (gap > 5 min -> NaN so weekend gaps don't distort RV)
    dt_gap_sec = df["open_ts_utc"].diff().dt.total_seconds()
    raw_logret = np.log(df["mid_close"] / df["mid_close"].shift(1))
    df["m1_sq_ret"] = np.where(dt_gap_sec <= 300.0, raw_logret ** 2, np.nan)

    # Floor open_ts_utc to 30-minute bucket; signal_ts_utc = bucket_open + 30 min
    df["bucket_open_utc"] = df["open_ts_utc"].dt.floor("30min")

    grouped = (
        df.groupby("bucket_open_utc", sort=True)
        .agg(
            bid_open=("bid_open", "first"),
            bid_high=("bid_high", "max"),
            bid_low=("bid_low", "min"),
            bid_close=("bid_close", "last"),
            ask_open=("ask_open", "first"),
            ask_high=("ask_high", "max"),
            ask_low=("ask_low", "min"),
            ask_close=("ask_close", "last"),
            spread_mean_pips=("spread_pips", "mean"),
            spread_max_pips=("spread_pips", "max"),
            tick_count=("volume", "sum"),
            m1_bar_count=("open_ts_utc", "count"),
            sum_sq_ret=("m1_sq_ret", "sum"),
        )
        .reset_index()
    )

    grouped["signal_ts_utc"] = grouped["bucket_open_utc"] + pd.Timedelta(minutes=30)
    grouped["currency_pair"] = instrument.upper()
    grouped["mid_open"] = 0.5 * (grouped["bid_open"] + grouped["ask_open"])
    grouped["mid_high"] = 0.5 * (grouped["bid_high"] + grouped["ask_high"])
    grouped["mid_low"] = 0.5 * (grouped["bid_low"] + grouped["ask_low"])
    grouped["mid_close"] = 0.5 * (grouped["bid_close"] + grouped["ask_close"])
    grouped["rv_30m"] = np.sqrt(grouped["sum_sq_ret"].clip(lower=0.0))

    return grouped.drop(columns=["bucket_open_utc", "sum_sq_ret"]).sort_values("signal_ts_utc").reset_index(drop=True)


def build_causal_m30_features(m30_df: pd.DataFrame, instrument: str) -> pd.DataFrame:
    """
    Compute strictly causal M30/H1/H4 technical, volatility, spread, and session features.
    Every feature at row T uses ONLY data from bars <= T (zero look-ahead).
    """
    df = m30_df.sort_values("signal_ts_utc").reset_index(drop=True).copy()
    pip = pip_size(instrument)

    close = df["mid_close"]
    high = df["mid_high"]
    low = df["mid_low"]
    prev_close = close.shift(1)

    # True Range and ATR(14) in pips (strictly causal up to T)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr14_pips"] = (tr.rolling(window=14, min_periods=4).mean()) / pip

    # Multi-timeframe log returns (M30=1, H1=2, H4=8, D1=48 bars)
    df["ret_m30"] = np.log(close / close.shift(1))
    df["ret_h1"] = np.log(close / close.shift(2))
    df["ret_h4"] = np.log(close / close.shift(8))
    df["ret_d1"] = np.log(close / close.shift(48))

    # Trend slope proxies normalized by ATR14
    atr_price = (df["atr14_pips"] * pip).replace(0.0, np.nan)
    ema4 = close.ewm(span=4, adjust=False).mean()
    ema16 = close.ewm(span=16, adjust=False).mean()
    ema8 = close.ewm(span=8, adjust=False).mean()
    ema32 = close.ewm(span=32, adjust=False).mean()
    df["ema_diff_h1_atr"] = (ema4 - ema16) / atr_price
    df["ema_diff_h4_atr"] = (ema8 - ema32) / atr_price

    # 24h range position [0, 1]
    roll_hi_24h = high.rolling(window=48, min_periods=8).max()
    roll_lo_24h = low.rolling(window=48, min_periods=8).min()
    span_24h = (roll_hi_24h - roll_lo_24h).replace(0.0, np.nan)
    df["range_pos_24h"] = ((close - roll_lo_24h) / span_24h).clip(0.0, 1.0)

    # HAR-RV lags (1h=2, 1d=48, 1w=240 bars) & causal 60-day RV percentile (replaces HMM in V1)
    df["har_rv_1h"] = df["rv_30m"].rolling(window=2, min_periods=1).mean()
    df["har_rv_1d"] = df["rv_30m"].rolling(window=48, min_periods=6).mean()
    df["har_rv_1w"] = df["rv_30m"].rolling(window=240, min_periods=24).mean()

    # Causal rolling percentile rank of rv_30m over past 60 trading days (2880 M30 bars)
    df["rv_percentile_60d"] = (
        df["rv_30m"]
        .rolling(window=2880, min_periods=48)
        .apply(lambda w: float(np.mean(w <= w[-1])), raw=True)
    )

    # Same-UTC-half-hour causal 20-day median spread ratio (shifted by 1 prior day in same slot)
    slot_key = df["signal_ts_utc"].dt.hour * 60 + df["signal_ts_utc"].dt.minute
    slot_med = (
        df.groupby(slot_key)["spread_mean_pips"]
        .transform(lambda s: s.shift(1).rolling(window=20, min_periods=3).median())
    )
    df["spread_ratio"] = (df["spread_mean_pips"] / slot_med.replace(0.0, np.nan)).clip(0.2, 10.0)

    # Cyclical UTC hour encoding + DST-aware NY rollover flag
    frac_hour = df["signal_ts_utc"].dt.hour + df["signal_ts_utc"].dt.minute / 60.0
    df["utc_hour_sin"] = np.sin(2.0 * np.pi * frac_hour / 24.0)
    df["utc_hour_cos"] = np.cos(2.0 * np.pi * frac_hour / 24.0)
    df["is_ny_rollover"] = compute_ny_rollover_flags(df["signal_ts_utc"])

    return df


def _usd_signed_return(instrument: str, ret_series: pd.Series) -> pd.Series:
    """Convert pair return to USD-strength return (+1 if USD is base, -1 if USD is quote)."""
    parts = instrument.upper().split("_")
    if len(parts) != 2 or "USD" not in parts:
        raise ValueError(f"Instrument {instrument!r} is not a USD pair.")
    return ret_series if parts[0] == "USD" else -ret_series


def add_loo_usd_factor(feature_dfs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """
    Compute Leave-One-Out (LOO) equal-weighted USD factor returns (30m and 4h) for each pair,
    strictly excluding the target pair itself to eliminate mechanical overlap (replacing DXY).
    """
    if len(feature_dfs) <= 1:
        out = {}
        for inst, df in feature_dfs.items():
            d = df.copy()
            d["loo_usd_ret_30m"] = np.nan
            d["loo_usd_ret_h4"] = np.nan
            out[inst] = d
        return out

    # Build wide tables of USD-signed 30m and 4h returns aligned on signal_ts_utc
    r30_cols = {}
    rh4_cols = {}
    for inst, df in feature_dfs.items():
        s30 = _usd_signed_return(inst, df.set_index("signal_ts_utc")["ret_m30"])
        sh4 = _usd_signed_return(inst, df.set_index("signal_ts_utc")["ret_h4"])
        r30_cols[inst] = s30
        rh4_cols[inst] = sh4

    wide_30 = pd.DataFrame(r30_cols)
    wide_h4 = pd.DataFrame(rh4_cols)

    out: dict[str, pd.DataFrame] = {}
    for inst, df in feature_dfs.items():
        others = [k for k in feature_dfs.keys() if k != inst]
        loo_30 = wide_30[others].mean(axis=1)
        loo_h4 = wide_h4[others].mean(axis=1)
        d = df.copy()
        d["loo_usd_ret_30m"] = d["signal_ts_utc"].map(loo_30)
        d["loo_usd_ret_h4"] = d["signal_ts_utc"].map(loo_h4)
        out[inst] = d
    return out
