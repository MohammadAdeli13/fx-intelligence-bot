"""
CLI runner for read-only OANDA Practice market-data ingestion.

Examples:
  1. Historical M1 candles (complete-only, Bid/Ask, Zstd Parquet):
     python -m src.ingest.run_oanda_ingest candles \
       --instruments EUR_USD USD_JPY \
       --granularity M1 \
       --start 2025-01-02T00:00:00Z \
       --end 2025-01-05T00:00:00Z

  2. Live pricing snapshot (separate SQLite table; verify against Practice API first):
     python -m src.ingest.run_oanda_ingest live-pricing --instruments EUR_USD USD_JPY
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import yaml

from .oanda_client import OandaPracticeClient, parse_oanda_rfc3339
from .storage import save_candles_parquet, save_live_prices_sqlite

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("oanda_ingest")


def load_settings(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def build_client_from_config(cfg: dict[str, Any]) -> OandaPracticeClient:
    oanda_cfg = cfg.get("oanda", {})
    return OandaPracticeClient(
        base_url=oanda_cfg.get("base_url", "https://api-fxpractice.oanda.com/v3"),
        timeout_seconds=float(oanda_cfg.get("timeout_seconds", 15.0)),
        max_retries=int(oanda_cfg.get("max_retries", 4)),
        backoff_base_seconds=float(oanda_cfg.get("backoff_base_seconds", 0.5)),
        min_request_interval_seconds=float(oanda_cfg.get("min_request_interval_seconds", 0.1)),
        max_candles_per_request=int(oanda_cfg.get("max_candles_per_request", 5000)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only OANDA Practice data ingestion CLI.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/settings.yaml"),
        help="Path to settings.yaml",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_candles = sub.add_parser("candles", help="Fetch historical Bid/Ask candles to Parquet.")
    p_candles.add_argument("--instruments", nargs="+", default=None, help="e.g. EUR_USD USD_JPY")
    p_candles.add_argument("--granularity", type=str, default="M1", help="M1, M30, etc.")
    p_candles.add_argument("--start", type=str, required=True, help="RFC3339 UTC start, e.g. 2025-01-02T00:00:00Z")
    p_candles.add_argument("--end", type=str, required=True, help="RFC3339 UTC end, e.g. 2025-01-05T00:00:00Z")

    p_live = sub.add_parser("live-pricing", help="Fetch live top-of-book Bid/Ask pricing to SQLite.")
    p_live.add_argument("--instruments", nargs="+", default=None, help="e.g. EUR_USD USD_JPY")

    args = parser.parse_args()
    cfg = load_settings(args.config)
    client = build_client_from_config(cfg)
    instruments = args.instruments or cfg.get("instruments", ["EUR_USD", "USD_JPY"])
    storage_cfg = cfg.get("storage", {})

    if args.command == "candles":
        start_utc = parse_oanda_rfc3339(args.start)
        end_utc = parse_oanda_rfc3339(args.end)
        raw_dir = Path(storage_cfg.get("raw_candles_dir", "data/raw"))

        for inst in instruments:
            logger.info("Fetching %s %s candles (%s -> %s)...", inst, args.granularity, args.start, args.end)
            records = client.fetch_historical_candles(
                instrument=inst,
                granularity=args.granularity,
                start_utc=start_utc,
                end_utc=end_utc,
                include_incomplete=False,
            )
            out_path = raw_dir / f"{inst}_{args.granularity.upper()}.parquet"
            total_rows = save_candles_parquet(records, out_path, require_complete=True)
            logger.info("Saved %d new complete candles (%d total unique rows) -> %s", len(records), total_rows, out_path)

    elif args.command == "live-pricing":
        sqlite_path = Path(storage_cfg.get("live_sqlite_path", "data/live/live_archive.sqlite"))
        logger.info("Requesting live pricing for %s...", ", ".join(instruments))
        snapshots = client.fetch_live_pricing(instruments)
        saved = save_live_prices_sqlite(snapshots, sqlite_path)
        for snap in snapshots:
            logger.info(
                "%s | bid=%.5f ask=%.5f tradeable=%s quote_ts=%s",
                snap.instrument,
                snap.bid,
                snap.ask,
                snap.tradeable,
                snap.quote_ts_utc.isoformat(),
            )
        logger.info("Appended %d live pricing snapshot(s) -> %s", saved, sqlite_path)


if __name__ == "__main__":
    main()
