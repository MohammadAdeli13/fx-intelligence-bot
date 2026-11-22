from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import logging
import math
import os
import sqlite3
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import requests

from src.live import telegram_bot_m1 as bot_m1
from src.live.telegram_bot_m1 import send_telegram_message

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s weekly_calendar: %(message)s",
)
log = logging.getLogger("weekly_calendar")

FF_WEEKLY_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
CACHE_PATH = Path("data/live/ff_thisweek_cache.json")
DB_PATH = Path("data/live/live_archive.sqlite")
MODEL_PATH = Path("data/models/model1_bundle.joblib")

CACHE_TTL_SECONDS = 3600
TARGET_CURRENCIES = {"USD", "EUR", "JPY"}
TARGET_IMPACTS = {"High", "Medium"}

CURRENCY_TO_PAIRS = {
    "USD": ["EUR_USD", "USD_JPY"],
    "EUR": ["EUR_USD"],
    "JPY": ["USD_JPY"],
}


def load_dotenv_file(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def init_calendar_alert_table() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(DB_PATH)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sent_calendar_alerts (
                alert_key TEXT PRIMARY KEY,
                currency TEXT NOT NULL,
                scheduled_ts_utc TEXT NOT NULL,
                impact TEXT NOT NULL,
                titles TEXT NOT NULL,
                sent_ts_utc TEXT NOT NULL
            )
            """
        )
        conn.commit()


def is_alert_sent(alert_key: str) -> bool:
    with contextlib.closing(sqlite3.connect(DB_PATH)) as conn:
        row = conn.execute(
            "SELECT 1 FROM sent_calendar_alerts WHERE alert_key = ?",
            (alert_key,),
        ).fetchone()
        return row is not None


def mark_alert_sent(
    alert_key: str,
    currency: str,
    scheduled_ts_utc: datetime,
    impact: str,
    titles: list[str],
) -> None:
    with contextlib.closing(sqlite3.connect(DB_PATH)) as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO sent_calendar_alerts
            (alert_key, currency, scheduled_ts_utc, impact, titles, sent_ts_utc)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                alert_key,
                currency,
                scheduled_ts_utc.isoformat(),
                impact,
                " | ".join(titles),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()


def fetch_weekly_calendar(force_refresh: bool = False) -> list[dict[str, Any]]:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not force_refresh and CACHE_PATH.exists():
        age = time.time() - CACHE_PATH.stat().st_mtime
        if age < CACHE_TTL_SECONDS:
            try:
                return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
            except Exception:
                pass

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) fx_intelligence/1.0"}
    try:
        resp = requests.get(FF_WEEKLY_URL, headers=headers, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, list):
            CACHE_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            log.info("Fetched %d weekly calendar events from Forex Factory.", len(data))
            return data
    except Exception as exc:
        log.warning("Calendar fetch failed (%s); falling back to local cache if available.", exc)
        if CACHE_PATH.exists():
            return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    return []


def parse_and_group_events(
    raw_events: list[dict[str, Any]],
    currencies: set[str] = TARGET_CURRENCIES,
    impacts: set[str] = TARGET_IMPACTS,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, datetime], list[dict[str, Any]]] = defaultdict(list)

    for ev in raw_events:
        ccy = str(ev.get("country", "")).strip().upper()
        impact = str(ev.get("impact", "")).strip().title()
        raw_date = str(ev.get("date", "")).strip()
        title = str(ev.get("title", "")).strip()

        if ccy not in currencies or impact not in impacts or not raw_date or not title:
            continue

        try:
            dt = datetime.fromisoformat(raw_date.replace("Z", "+00:00")).astimezone(timezone.utc)
        except ValueError:
            continue

        grouped[(ccy, dt)].append(
            {
                "title": title,
                "impact": impact,
                "forecast": str(ev.get("forecast", "") or "").strip(),
                "previous": str(ev.get("previous", "") or "").strip(),
            }
        )

    clusters: list[dict[str, Any]] = []
    for (ccy, dt), items in sorted(grouped.items(), key=lambda x: x[0][1]):
        top_impact = "High" if any(i["impact"] == "High" for i in items) else "Medium"
        alert_key = f"{ccy}|{dt.strftime('%Y-%m-%dT%H:%MZ')}"
        clusters.append(
            {
                "alert_key": alert_key,
                "currency": ccy,
                "scheduled_ts_utc": dt,
                "impact": top_impact,
                "events": items,
            }
        )
    return clusters


def fetch_oanda_spreads(pairs: list[str]) -> dict[str, float]:
    """Reuse the working fetch_current_spreads helper from telegram_bot_m1."""
    fn = getattr(bot_m1, "fetch_current_spreads", None)
    if fn is None:
        return {}
    try:
        sig = inspect.signature(fn)
        kwargs: dict[str, Any] = {}
        for name in sig.parameters:
            if name in ("pairs", "instruments", "symbols"):
                kwargs[name] = pairs
            elif name in ("client", "oanda_client"):
                kwargs[name] = bot_m1.OandaPracticeClient()
            elif name == "db_path":
                kwargs[name] = DB_PATH
        raw = fn(**kwargs)
        if not isinstance(raw, dict):
            return {}
        out: dict[str, float] = {}
        for pair, val in raw.items():
            if isinstance(val, (int, float)):
                out[pair] = round(float(val), 1)
            elif isinstance(val, dict):
                for k in ("spread_pips", "spread", "pips"):
                    if k in val and val[k] is not None:
                        out[pair] = round(float(val[k]), 1)
                        break
        return out
    except Exception as exc:
        log.warning("Live OANDA spread fetch skipped: %s", exc)
        return {}


def score_model_1a(
    bundle: Any,
    pair: str,
    currency: str,
    impact: str,
    dt_utc: datetime,
    titles: list[str],
    n_simultaneous: int,
    spread_pips: float | None = None,
) -> float | None:
    if not isinstance(bundle, dict) or "model_1a_vol_shock" not in bundle:
        return None

    # 1) اول از تابع رسمی score_pre_event_risk داخل telegram_bot_m1 استفاده کن
    fn = getattr(bot_m1, "score_pre_event_risk", None)
    if fn is not None:
        try:
            sig = inspect.signature(fn)
            arg_map: dict[str, Any] = {
                "bundle": bundle,
                "model_bundle": bundle,
                "model": bundle["model_1a_vol_shock"],
                "pair": pair,
                "instrument": pair,
                "currency": currency,
                "ccy": currency,
                "impact": impact,
                "event_impact": impact,
                "ts_utc": dt_utc,
                "event_ts_utc": dt_utc,
                "dt_utc": dt_utc,
                "timestamp": dt_utc,
                "when_utc": dt_utc,
                "title": " | ".join(titles),
                "event_name": titles[0] if titles else "",
                "spread_pips": spread_pips if spread_pips is not None else 1.0,
            }
            kwargs = {name: arg_map[name] for name in sig.parameters if name in arg_map}
            res = fn(**kwargs)
            if isinstance(res, (int, float)):
                return float(res)
            if isinstance(res, dict):
                for k in ("prob", "prob_vol_shock", "vol_shock_prob", "p_shock"):
                    if k in res:
                        return float(res[k])
        except Exception as exc:
            log.debug("score_pre_event_risk direct call fallback: %s", exc)

    # 2) مسیر مستقیم با model_1a_vol_shock و pre_event_features
    model = bundle["model_1a_vol_shock"]
    feature_cols = list(bundle.get("pre_event_features", []))
    if not feature_cols:
        return None

    joined = " ".join(titles).lower()
    hour = dt_utc.hour + dt_utc.minute / 60.0
    dow = dt_utc.weekday()

    rollover_flag = 0.0
    try:
        idx = pd.DatetimeIndex([pd.Timestamp(dt_utc)])
        rf = bot_m1.compute_ny_rollover_flags(idx)
        rollover_flag = float(rf.iloc[0]) if hasattr(rf, "iloc") else float(rf[0])
    except Exception:
        pass

    candidates: dict[str, Any] = {
        "pair": pair,
        "instrument": pair,
        "currency": currency,
        "impact": impact,
        "impact_num": 3.0 if impact == "High" else 2.0,
        "impact_rank": 3.0 if impact == "High" else 2.0,
        "impact_high": 1.0 if impact == "High" else 0.0,
        "is_high_impact": 1.0 if impact == "High" else 0.0,
        "impact_medium": 1.0 if impact == "Medium" else 0.0,
        "pair_eur_usd": 1.0 if pair == "EUR_USD" else 0.0,
        "pair_usd_jpy": 1.0 if pair == "USD_JPY" else 0.0,
        "is_usd": 1.0 if currency == "USD" else 0.0,
        "is_eur": 1.0 if currency == "EUR" else 0.0,
        "is_jpy": 1.0 if currency == "JPY" else 0.0,
        "is_usd_event": 1.0 if currency == "USD" else 0.0,
        "is_eur_event": 1.0 if currency == "EUR" else 0.0,
        "is_jpy_event": 1.0 if currency == "JPY" else 0.0,
        "hour_utc": hour,
        "hour_sin": math.sin(2 * math.pi * hour / 24.0),
        "hour_cos": math.cos(2 * math.pi * hour / 24.0),
        "dow": float(dow),
        "day_of_week": float(dow),
        "dow_sin": math.sin(2 * math.pi * dow / 7.0),
        "dow_cos": math.cos(2 * math.pi * dow / 7.0),
        "is_ny_rollover": rollover_flag,
        "ny_rollover": rollover_flag,
        "n_simultaneous": float(n_simultaneous),
        "event_count": float(n_simultaneous),
        "spread_pips": float(spread_pips) if spread_pips is not None else 1.0,
        "pre_spread_pips": float(spread_pips) if spread_pips is not None else 1.0,
        "is_fomc": 1.0 if any(k in joined for k in ("fomc", "federal funds", "powell", "fed chair")) else 0.0,
        "is_cpi": 1.0 if any(k in joined for k in ("cpi", "inflation", "pce")) else 0.0,
        "is_nfp": 1.0 if any(k in joined for k in ("non-farm", "nonfarm", "unemployment", "payroll")) else 0.0,
        "is_rate": 1.0 if any(k in joined for k in ("rate", "monetary policy", "ecb", "boj", "press conference")) else 0.0,
        "is_gdp": 1.0 if "gdp" in joined else 0.0,
        "is_pmi": 1.0 if any(k in joined for k in ("pmi", "ism")) else 0.0,
    }

    row = {col: candidates.get(col, 0.0) for col in feature_cols}
    try:
        df = pd.DataFrame([row], columns=feature_cols)
        return float(model.predict_proba(df)[0, 1])
    except Exception as exc:
        log.warning("Model 1A scoring failed (%s) | expected=%s", exc, feature_cols)
        return None


def risk_badge(prob: float | None, impact: str) -> str:
    if prob is not None:
        if prob >= 0.30:
            return "🔴 ریسک بالا"
        if prob >= 0.15:
            return "🟡 احتیاط"
        return "🟢 عادی"
    return "🔴 ریسک بالا (High Impact)" if impact == "High" else "🟡 احتیاط (Medium)"


def format_calendar_alert(
    cluster: dict[str, Any],
    minutes_until: int,
    bundle: Any,
    spreads: dict[str, float],
) -> str:
    ccy = cluster["currency"]
    dt_utc: datetime = cluster["scheduled_ts_utc"]
    impact = cluster["impact"]
    events = cluster["events"]
    titles = [e["title"] for e in events]
    pairs = CURRENCY_TO_PAIRS.get(ccy, ["EUR_USD", "USD_JPY"])

    impact_icon = "🔴" if impact == "High" else "🟠"
    lines = [
        f"⏰ هشدار تقویم اقتصادی ({minutes_until} دقیقه تا انتشار)",
        f"{impact_icon} ارز: {ccy} | سطح اهمیت: {impact}",
        "",
        "📋 آمارهای در آستانه انتشار:",
    ]

    for ev in events:
        details = []
        if ev["forecast"]:
            details.append(f"پیش‌بینی: {ev['forecast']}")
        if ev["previous"]:
            details.append(f"قبلی: {ev['previous']}")
        meta = f" ({' | '.join(details)})" if details else ""
        lines.append(f"• {ev['title']}{meta}")

    lines.append("")
    lines.append("📊 ارزیابی ریسک نوسان ۶۰ دقیقه‌ای (Model 1A):")
    for pair in pairs:
        sp = spreads.get(pair)
        prob = score_model_1a(bundle, pair, ccy, impact, dt_utc, titles, len(events), spread_pips=sp)
        badge = risk_badge(prob, impact)
        prob_txt = f"{round(prob * 100)}%" if prob is not None else "نامشخص"
        spread_txt = f"{sp} پیپ" if sp is not None else "در دسترس نیست"
        lines.append(f"- {pair}: احتمال شوک نوسانی {prob_txt} ({badge}) | اسپرد زنده: {spread_txt}")

    lines.append("")
    lines.append(f"🕒 زمان انتشار (UTC): {dt_utc.strftime('%Y-%m-%d %H:%M')}")
    lines.append("🛡️ گیت ریسک: از باز کردن پوزیشن جدید در بازه نوسان خبر خودداری شود.")
    return "\n".join(lines)


def run_calendar_check(
    lead_minutes: int = 30,
    dry_run: bool = False,
    preview_week: bool = False,
    high_only: bool = False,
    force_refresh: bool = False,
) -> int:
    load_dotenv_file()
    init_calendar_alert_table()

    raw_events = fetch_weekly_calendar(force_refresh=force_refresh)
    impacts = {"High"} if high_only else TARGET_IMPACTS
    clusters = parse_and_group_events(raw_events, impacts=impacts)

    bundle = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    now_utc = datetime.now(timezone.utc)

    if preview_week:
        upcoming = [c for c in clusters if c["scheduled_ts_utc"] >= now_utc]
        log.info("Found %d upcoming calendar clusters this week.", len(upcoming))
        spreads = fetch_oanda_spreads(["EUR_USD", "USD_JPY"])
        for c in upcoming[:5]:
            mins = max(1, int((c["scheduled_ts_utc"] - now_utc).total_seconds() // 60))
            msg = format_calendar_alert(c, mins, bundle, spreads)
            print("\n--- [PREVIEW WEEKLY CALENDAR ALERT] ---")
            print(msg)
            print("---------------------------------------")
        return len(upcoming)

    sent_count = 0
    due_clusters: list[tuple[dict[str, Any], int]] = []
    for c in clusters:
        delta_sec = (c["scheduled_ts_utc"] - now_utc).total_seconds()
        if 60 <= delta_sec <= lead_minutes * 60:
            if not is_alert_sent(c["alert_key"]):
                due_clusters.append((c, max(1, round(delta_sec / 60))))

    if not due_clusters:
        log.info("No upcoming events within next %d minutes.", lead_minutes)
        return 0

    spreads = fetch_oanda_spreads(["EUR_USD", "USD_JPY"])
    for cluster, mins in due_clusters:
        msg = format_calendar_alert(cluster, mins, bundle, spreads)
        if dry_run:
            print("\n--- [DRY-RUN CALENDAR ALERT] ---")
            print(msg)
            print("--------------------------------")
            sent_count += 1
        else:
            ok = send_telegram_message(msg)
            if ok:
                mark_alert_sent(
                    cluster["alert_key"],
                    cluster["currency"],
                    cluster["scheduled_ts_utc"],
                    cluster["impact"],
                    [e["title"] for e in cluster["events"]],
                )
                sent_count += 1
                log.info("Sent T-%dm alert for %s", mins, cluster["alert_key"])
            else:
                log.error("Failed sending Telegram alert for %s", cluster["alert_key"])

    return sent_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-Event Economic Calendar Alerts (T-30m)")
    parser.add_argument("--lead-minutes", type=int, default=30, help="Minutes before release to alert")
    parser.add_argument("--dry-run", action="store_true", help="Print due alerts without sending to Telegram")
    parser.add_argument("--preview-week", action="store_true", help="Preview next 5 upcoming weekly events")
    parser.add_argument("--high-only", action="store_true", help="Only High-Impact events")
    parser.add_argument("--refresh", action="store_true", help="Force refresh Forex Factory cache")
    args = parser.parse_args()

    run_calendar_check(
        lead_minutes=args.lead_minutes,
        dry_run=args.dry_run,
        preview_week=args.preview_week,
        high_only=args.high_only,
        force_refresh=args.refresh,
    )


if __name__ == "__main__":
    main()