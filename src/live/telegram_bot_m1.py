"""
Model 1 Live Intelligence & Telegram Alert Bot (V1 — Filtered & Anti-Spam).

Delivers scientifically verified alerts to a Telegram channel:
  1. Filtered Monetary-Policy & Macro Central Bank Releases (Fed / ECB / BoE / BoJ).
  2. Pre-Event Volatility Shock Risk Score (Model 1A, Lockbox AUC=0.822) + live OANDA Bid/Ask spread.

Usage:
    # 1. One-time seed (marks old RSS items as seen so channel isn't spammed on first run):
    python -m src.live.telegram_bot_m1 --seed-existing

    # 2. Dry-run test:
    python -m src.live.telegram_bot_m1 --dry-run

    # 3. Live send to Telegram channel:
    $env:TELEGRAM_BOT_TOKEN = "your_bot_token"
    $env:TELEGRAM_CHAT_ID = "@your_channel_or_chat_id"
    python -m src.live.telegram_bot_m1
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import logging
import os
import sqlite3
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import requests

from src.archiver.news_archiver import (
    CENTRAL_BANK_RSS_FEEDS,
    append_items_sqlite,
    fetch_finnhub_forex_items,
    fetch_rss_items,
)
from src.features.m30_features import compute_ny_rollover_flags, pip_size
from src.ingest.oanda_client import OandaPracticeClient
from src.ingest.storage import save_live_prices_sqlite

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("telegram_bot_m1")

EXCLUDE_PATTERNS = (
    "enforcement",
    "challenge",
    "winners",
    "scholarship",
    "bank holding",
    "merger",
    "application",
    "termination of",
    "cease and desist",
    "prohibition order",
    "community development",
)

INCLUDE_KEYWORDS = (
    "fomc",
    "monetary",
    "interest rate",
    "policy rate",
    "rate decision",
    "inflation",
    "cpi",
    "pce",
    "minutes",
    "statement",
    "press conference",
    "speech",
    "balance sheet",
    "quantitative",
    "liquidity",
    "reserve",
    "gdp",
    "employment",
    "payroll",
    "outlook",
    "projection",
    "exchange rate",
    "currency",
    "yen",
    "euro",
    "dollar",
    "yield",
    "bond",
    "policy",
)


def is_fx_relevant(title: str, url: str) -> bool:
    """Keep only macro / monetary-policy releases; drop administrative & enforcement notices."""
    text = f"{title} {url}".lower()
    if any(bad in text for bad in EXCLUDE_PATTERNS):
        return False
    return any(kw in text for kw in INCLUDE_KEYWORDS)


def init_alert_log(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS telegram_alerts_log (
            alert_key TEXT PRIMARY KEY,
            alert_type TEXT NOT NULL,
            sent_ts_utc TEXT NOT NULL,
            message_preview TEXT
        )
        """
    )


def was_alert_sent(db_path: Path, alert_key: str) -> bool:
    if not db_path.exists():
        return False
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        init_alert_log(conn)
        row = conn.execute(
            "SELECT 1 FROM telegram_alerts_log WHERE alert_key = ?", (alert_key,)
        ).fetchone()
        return row is not None


def mark_alert_sent(db_path: Path, alert_key: str, alert_type: str, text: str) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        with conn:
            init_alert_log(conn)
            conn.execute(
                "INSERT OR IGNORE INTO telegram_alerts_log (alert_key, alert_type, sent_ts_utc, message_preview) VALUES (?, ?, ?, ?)",
                (alert_key, alert_type, dt.datetime.now(dt.timezone.utc).isoformat(), text[:250]),
            )


def send_telegram_message(text: str, dry_run: bool = False) -> bool:
    if dry_run:
        print("\n--- [DRY-RUN TELEGRAM MESSAGE] ---\n" + text + "\n----------------------------------")
        return True

    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        raise ValueError("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID environment variables.")

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    resp = requests.post(
        url,
        json={"chat_id": chat_id, "text": text, "disable_web_page_preview": True},
        timeout=15,
    )
    if resp.status_code != 200:
        logger.error("Telegram API returned HTTP %d", resp.status_code)
        return False
    return True


def score_pre_event_risk(
    model_bundle: dict[str, Any],
    pair: str,
    event_name: str,
    event_currency: str,
    is_high_impact: int,
    pre_rv_60m: float,
    pre_spread_pips: float,
    ts_utc: dt.datetime,
) -> float:
    """Compute calibrated probability of >=2x 60m volatility shock via Model 1A."""
    base_ccy = pair.split("_")[0]
    low = event_name.lower()
    frac_hr = ts_utc.hour + ts_utc.minute / 60.0
    row = pd.DataFrame(
        [
            {
                "is_high_impact": int(is_high_impact),
                "n_events_in_cluster": 1,
                "currency_is_base": 1 if event_currency.upper() == base_ccy else 0,
                "cat_jobs_nfp": int(any(k in low for k in ("non-farm", "payroll", "unemployment", "employment", "jobless"))),
                "cat_inflation_cpi": int(any(k in low for k in ("cpi", "pce", "inflation", "ppi"))),
                "cat_central_bank": int(any(k in low for k in ("rate", "fomc", "ecb", "boj", "fed", "monetary", "press", "speech"))),
                "cat_gdp": int("gdp" in low),
                "cat_pmi_sales": int(any(k in low for k in ("pmi", "retail sales", "ism", "manufacturing"))),
                "utc_hour_sin": float(np.sin(2.0 * np.pi * frac_hr / 24.0)),
                "utc_hour_cos": float(np.cos(2.0 * np.pi * frac_hr / 24.0)),
                "day_of_week": ts_utc.weekday(),
                "is_ny_rollover": int(compute_ny_rollover_flags(pd.Series([ts_utc])).iloc[0]),
                "pre_rv_60m": pre_rv_60m,
                "pre_spread_pips": pre_spread_pips,
            }
        ]
    )
    cols = model_bundle["pre_event_features"]
    return float(model_bundle["model_1a_vol_shock"].predict_proba(row[cols])[0, 1])


def fetch_current_spreads(db_path: Path) -> dict[str, tuple[float, float, float, bool]]:
    if not os.environ.get("OANDA_API_TOKEN") or not os.environ.get("OANDA_ACCOUNT_ID"):
        return {}
    try:
        client = OandaPracticeClient()
        snaps = client.fetch_live_pricing(["EUR_USD", "USD_JPY"])
        save_live_prices_sqlite(snaps, db_path)
        return {
            s.instrument: (s.bid, s.ask, (s.ask - s.bid) / pip_size(s.instrument), s.tradeable)
            for s in snaps
        }
    except Exception as exc:
        logger.warning("Could not fetch live OANDA pricing: %s", type(exc).__name__)
        return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one poll cycle of Model 1 Telegram Intelligence Bot.")
    parser.add_argument("--db", type=Path, default=Path("data/live/live_archive.sqlite"))
    parser.add_argument("--model", type=Path, default=Path("data/models/model1_bundle.joblib"))
    parser.add_argument("--dry-run", action="store_true", help="Print messages locally without sending.")
    parser.add_argument("--seed-existing", action="store_true", help="Mark current RSS items as seen without sending.")
    parser.add_argument("--max-alerts", type=int, default=3, help="Max new alerts per poll cycle.")
    args = parser.parse_args()

    all_items: list[dict[str, Any]] = []
    for name, url in CENTRAL_BANK_RSS_FEEDS.items():
        all_items.extend(fetch_rss_items(name, url))
    fh_key = os.environ.get("FINNHUB_API_KEY", "").strip()
    if fh_key:
        all_items.extend(fetch_finnhub_forex_items(fh_key))
    append_items_sqlite(all_items, args.db)

    if args.seed_existing:
        for it in all_items:
            mark_alert_sent(args.db, f"news:{it['item_id']}", "seeded_baseline", it["title"])
        logger.info("Seeded %d existing items as seen. Future runs will alert ONLY on new items.", len(all_items))
        return

    bundle = joblib.load(args.model)
    live_spreads = fetch_current_spreads(args.db)
    now_utc = dt.datetime.now(dt.timezone.utc)
    sent_count = 0

    for it in all_items:
        if sent_count >= args.max_alerts:
            break
        if not is_fx_relevant(it["title"], it["url"]):
            continue

        key = f"news:{it['item_id']}"
        if was_alert_sent(args.db, key):
            continue

        src = it["source_name"]
        ccy = "USD" if "fed" in src else ("EUR" if "ecb" in src else ("JPY" if "boj" in src else "GBP"))
        pairs = ["EUR_USD", "USD_JPY"] if ccy == "USD" else (["EUR_USD"] if ccy == "EUR" else (["USD_JPY"] if ccy == "JPY" else []))
        if not pairs:
            continue

        risk_lines = []
        for pair in pairs:
            bid, ask, sp, tradeable = live_spreads.get(pair, (np.nan, np.nan, 1.0, False))
            prob = score_pre_event_risk(
                bundle,
                pair=pair,
                event_name=it["title"],
                event_currency=ccy,
                is_high_impact=1,
                pre_rv_60m=0.0010,
                pre_spread_pips=sp,
                ts_utc=now_utc,
            )
            level = "🔴 ریسک بالا" if prob >= 0.45 else ("🟡 ریسک متوسط" if prob >= 0.25 else "🟢 عادی")
            quote_txt = f" | اسپرد زنده: {sp:.1f} پیپ" if not np.isnan(bid) else ""
            risk_lines.append(f"• {pair}: احتمال شوک نوسانی {prob*100:.0f}% ({level}){quote_txt}")

        msg = (
            f"🏛️ اطلاعیه سیاست پولی ({src.upper()} | {ccy})\n"
            f"📰 {it['title']}\n\n"
            f"📊 ارزیابی ریسک نوسان ۶۰ دقیقه‌ای (Model 1A):\n"
            + "\n".join(risk_lines)
            + f"\n\n🕒 UTC: {now_utc:%Y-%m-%d %H:%M}\n🔗 {it['url']}"
        )

        if send_telegram_message(msg, dry_run=args.dry_run):
            if not args.dry_run:
                mark_alert_sent(args.db, key, "central_bank_rss", msg)
            sent_count += 1

    logger.info("Bot cycle complete. Relevant alerts dispatched=%d (dry_run=%s)", sent_count, args.dry_run)


if __name__ == "__main__":
    main()