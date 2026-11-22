"""
Storage helpers for OANDA market data:
  - Historical Bid/Ask candles -> Zstd-compressed Parquet (strict UTC, deduplicated, complete-only).
  - Live pricing snapshots     -> Append-only SQLite table (strictly separate from historical candles).
"""

from __future__ import annotations

import contextlib
import datetime as dt
import sqlite3
from pathlib import Path
from typing import Iterable

import pyarrow as pa
import pyarrow.parquet as pq

from .oanda_client import CandleRecord, LivePriceSnapshot, deduplicate_candles

CANDLE_ARROW_SCHEMA = pa.schema(
    [
        ("instrument", pa.string()),
        ("granularity", pa.string()),
        ("open_ts_utc", pa.timestamp("ms", tz="UTC")),
        ("close_ts_utc", pa.timestamp("ms", tz="UTC")),
        ("bid_open", pa.float64()),
        ("bid_high", pa.float64()),
        ("bid_low", pa.float64()),
        ("bid_close", pa.float64()),
        ("ask_open", pa.float64()),
        ("ask_high", pa.float64()),
        ("ask_low", pa.float64()),
        ("ask_close", pa.float64()),
        ("volume", pa.int64()),
        ("complete", pa.bool_()),
    ]
)


def _records_to_arrow_table(records: list[CandleRecord]) -> pa.Table:
    if not records:
        return pa.Table.from_pylist([], schema=CANDLE_ARROW_SCHEMA)
    rows = [
        {
            "instrument": r.instrument,
            "granularity": r.granularity,
            "open_ts_utc": r.open_ts_utc,
            "close_ts_utc": r.close_ts_utc,
            "bid_open": r.bid_open,
            "bid_high": r.bid_high,
            "bid_low": r.bid_low,
            "bid_close": r.bid_close,
            "ask_open": r.ask_open,
            "ask_high": r.ask_high,
            "ask_low": r.ask_low,
            "ask_close": r.ask_close,
            "volume": r.volume,
            "complete": r.complete,
        }
        for r in records
    ]
    return pa.Table.from_pylist(rows, schema=CANDLE_ARROW_SCHEMA)


def load_candles_parquet(parquet_path: Path) -> list[CandleRecord]:
    """Read CandleRecord list from an existing Parquet file."""
    if not parquet_path.exists():
        return []
    table = pq.read_table(parquet_path)
    out: list[CandleRecord] = []
    for row in table.to_pylist():
        open_ts = row["open_ts_utc"]
        close_ts = row["close_ts_utc"]
        if open_ts.tzinfo is None:
            open_ts = open_ts.replace(tzinfo=dt.timezone.utc)
        if close_ts.tzinfo is None:
            close_ts = close_ts.replace(tzinfo=dt.timezone.utc)
        out.append(
            CandleRecord(
                instrument=str(row["instrument"]),
                granularity=str(row["granularity"]),
                open_ts_utc=open_ts.astimezone(dt.timezone.utc),
                close_ts_utc=close_ts.astimezone(dt.timezone.utc),
                bid_open=float(row["bid_open"]),
                bid_high=float(row["bid_high"]),
                bid_low=float(row["bid_low"]),
                bid_close=float(row["bid_close"]),
                ask_open=float(row["ask_open"]),
                ask_high=float(row["ask_high"]),
                ask_low=float(row["ask_low"]),
                ask_close=float(row["ask_close"]),
                volume=int(row["volume"]),
                complete=bool(row["complete"]),
            )
        )
    return out


def save_candles_parquet(
    candles: Iterable[CandleRecord],
    parquet_path: Path,
    require_complete: bool = True,
) -> int:
    """
    Merge new candles into a Zstd-compressed Parquet file with strict deduplication
    on (instrument, granularity, open_ts_utc). Never fabricates missing timestamps.

    By default (require_complete=True), incomplete candles are rejected so they can
    never enter model-training or signal-generation storage.
    """
    incoming = list(candles)
    if require_complete:
        incomplete_count = sum(1 for c in incoming if not c.complete)
        if incomplete_count > 0:
            raise ValueError(
                f"Refusing to persist {incomplete_count} incomplete candle(s) to model-ready storage."
            )

    existing = load_candles_parquet(parquet_path)
    merged = deduplicate_candles(existing + incoming)

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    table = _records_to_arrow_table(merged)
    pq.write_table(table, parquet_path, compression="zstd")
    return len(merged)


def save_live_prices_sqlite(snapshots: Iterable[LivePriceSnapshot], sqlite_path: Path) -> int:
    """
    Append live pricing snapshots to a dedicated SQLite table, strictly separated
    from historical candle Parquet files. Explicitly closes the SQLite connection
    so file handles are released cleanly on Windows.
    """
    rows = list(snapshots)
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)

    with contextlib.closing(sqlite3.connect(sqlite_path)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS live_pricing_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    instrument TEXT NOT NULL,
                    quote_ts_utc TEXT NOT NULL,
                    retrieved_ts_utc TEXT NOT NULL,
                    status TEXT NOT NULL,
                    tradeable INTEGER NOT NULL,
                    bid REAL NOT NULL,
                    ask REAL NOT NULL,
                    bid_liquidity INTEGER,
                    ask_liquidity INTEGER,
                    closeout_bid REAL,
                    closeout_ask REAL
                )
                """
            )
            conn.executemany(
                """
                INSERT INTO live_pricing_snapshots (
                    instrument, quote_ts_utc, retrieved_ts_utc, status, tradeable,
                    bid, ask, bid_liquidity, ask_liquidity, closeout_bid, closeout_ask
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        s.instrument,
                        s.quote_ts_utc.isoformat(),
                        s.retrieved_ts_utc.isoformat(),
                        s.status,
                        int(s.tradeable),
                        s.bid,
                        s.ask,
                        s.bid_liquidity,
                        s.ask_liquidity,
                        s.closeout_bid,
                        s.closeout_ask,
                    )
                    for s in rows
                ],
            )
    return len(rows)
