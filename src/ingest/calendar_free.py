"""
Free historical economic calendar ingestion & strictly causal surprise computation.

Source:
  Hugging Face snapshot Ehsanrs2/Forex_Factory_Calendar (forex_factory_cache.csv, 2007-2025)
  https://huggingface.co/datasets/Ehsanrs2/Forex_Factory_Calendar

Guarantees:
  - Converts ISO-8601 timestamps (originally Asia/Tehran offset) to strict UTC.
  - Drops rows with missing/invalid timestamps (logs exact drop count).
  - Parses numeric Actual / Forecast / Previous with %, K, M, B, T suffixes.
  - Computes strictly causal rolling surprise_zscore using ONLY past releases
    for each (currency, event_name) pair (min 12 prior observations; zero look-ahead).
  - Saves Zstd Parquet: data/processed/macro_scheduled_events.parquet
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("calendar_free")

HF_CSV_URL = (
    "https://huggingface.co/datasets/Ehsanrs2/Forex_Factory_Calendar/resolve/main/forex_factory_cache.csv"
)

SUFFIX_MULT = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}
NUM_RE = re.compile(r"[-+]?\d*\.?\d+")


def parse_macro_number(val: object) -> float:
    """Parse strings like '2.4%', '256K', '-1.2B', '<0.1%' into float (NaN if unparseable)."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    s = str(val).strip().upper().replace(",", "")
    if not s or s in {"NAN", "NONE", "-", "N/A"}:
        return np.nan

    mult = 1.0
    for suf, m in SUFFIX_MULT.items():
        if s.endswith(suf):
            mult = m
            s = s[:-1]
            break
    if s.endswith("%"):
        s = s[:-1]

    match = NUM_RE.search(s)
    if not match:
        return np.nan
    try:
        return float(match.group(0)) * mult
    except ValueError:
        return np.nan


def normalize_impact(val: object) -> str:
    s = str(val or "").strip().lower()
    if "high" in s:
        return "High"
    if "medium" in s:
        return "Medium"
    if "low" in s:
        return "Low"
    return "Non-Economic"


def download_hf_calendar(cache_path: Path, force: bool = False) -> Path:
    if cache_path.exists() and not force:
        logger.info("Using cached calendar CSV: %s", cache_path)
        return cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading Forex Factory historical snapshot from Hugging Face...")
    resp = requests.get(HF_CSV_URL, timeout=60)
    resp.raise_for_status()
    cache_path.write_bytes(resp.content)
    logger.info("Saved %.2f MB -> %s", len(resp.content) / 1e6, cache_path)
    return cache_path


def build_macro_events_parquet(
    csv_path: Path,
    out_path: Path,
    start_utc: str = "2016-01-01T00:00:00Z",
    currencies: list[str] | None = None,
    min_prior_releases: int = 12,
) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    total_raw = len(df)

    # Parse ISO-8601 timestamps to strict UTC (compatible with Pandas 2.x & 3.x)
    df["scheduled_ts_utc"] = pd.to_datetime(df["DateTime"], utc=True, errors="coerce")
    bad_ts = int(df["scheduled_ts_utc"].isna().sum())
    df = df.dropna(subset=["scheduled_ts_utc"]).copy()
    if bad_ts > 0:
        logger.warning("Dropped %d rows with unparseable timestamps (of %d raw).", bad_ts, total_raw)

    df["currency"] = df["Currency"].astype(str).str.strip().str.upper()
    df["event_name"] = df["Event"].astype(str).str.strip()
    df["impact_tier"] = df["Impact"].map(normalize_impact)

    # Parse numeric values BEFORE date filtering so rolling std has pre-2016 warm-up history!
    df["actual_val"] = df["Actual"].map(parse_macro_number)
    df["forecast_val"] = df["Forecast"].map(parse_macro_number)
    df["previous_val"] = df["Previous"].map(parse_macro_number)
    df["raw_surprise"] = df["actual_val"] - df["forecast_val"]

    # Sort chronologically and deduplicate exact (scheduled_ts_utc, currency, event_name)
    df = (
        df.sort_values("scheduled_ts_utc")
        .drop_duplicates(subset=["scheduled_ts_utc", "currency", "event_name"], keep="last")
        .reset_index(drop=True)
    )

    # Strictly causal expanding/rolling past std per (currency, event_name):
    # shift(1) guarantees the current release's own surprise is NEVER included in its denominator.
    grp = df.groupby(["currency", "event_name"], sort=False)["raw_surprise"]
    past_std = grp.transform(
        lambda s: s.shift(1).rolling(window=60, min_periods=min_prior_releases).std()
    )
    df["surprise_zscore"] = np.where(
        (past_std > 1e-12) & df["raw_surprise"].notna(),
        df["raw_surprise"] / past_std,
        np.nan,
    )
    df["surprise_zscore"] = df["surprise_zscore"].clip(-6.0, 6.0)
    df["has_surprise"] = df["surprise_zscore"].notna()
    df["is_pre_scheduled"] = True

    # Filter to requested start_utc and currencies AFTER computing warm-up rolling std
    start_ts = pd.to_datetime(start_utc, utc=True)
    df = df[df["scheduled_ts_utc"] >= start_ts].copy()
    if currencies:
        cur_set = {c.upper() for c in currencies}
        df = df[df["currency"].isin(cur_set)].copy()

    # Cluster ID for simultaneous releases at the exact same UTC minute & currency
    df["event_cluster_id"] = (
        df["scheduled_ts_utc"].dt.strftime("%Y%m%d%H%M") + "_" + df["currency"]
    )

    cols = [
        "event_cluster_id",
        "scheduled_ts_utc",
        "currency",
        "event_name",
        "impact_tier",
        "actual_val",
        "forecast_val",
        "previous_val",
        "raw_surprise",
        "surprise_zscore",
        "has_surprise",
        "is_pre_scheduled",
    ]
    out_df = df[cols].sort_values(["scheduled_ts_utc", "currency"]).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, compression="zstd", index=False)

    logger.info(
        "Saved %d macro events (%d High-Impact, %d with causal surprise_zscore) -> %s",
        len(out_df),
        int((out_df["impact_tier"] == "High").sum()),
        int(out_df["has_surprise"].sum()),
        out_path,
    )
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and normalize free historical economic calendar.")
    parser.add_argument("--raw-csv", type=Path, default=Path("data/raw/forex_factory_cache.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/macro_scheduled_events.parquet"))
    parser.add_argument("--start", type=str, default="2016-01-01T00:00:00Z")
    parser.add_argument(
        "--currencies",
        nargs="+",
        default=["USD", "EUR", "JPY", "GBP", "CHF", "CAD", "AUD"],
    )
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    csv_path = download_hf_calendar(args.raw_csv, force=args.force_download)
    build_macro_events_parquet(
        csv_path=csv_path,
        out_path=args.out,
        start_utc=args.start,
        currencies=args.currencies,
    )


if __name__ == "__main__":
    main()