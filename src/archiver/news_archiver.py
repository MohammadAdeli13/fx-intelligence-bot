"""
Append-Only 4-Timestamp Live News & Central Bank RSS Archiver (V1.1 Schema).

Feeds (no paid API required):
  - Official Central Bank RSS: Federal Reserve, ECB, Bank of England, Bank of Japan
  - Optional: Finnhub Forex Market News (free tier, 60 calls/min) if FINNHUB_API_KEY is set

Guarantees:
  - Strictly Append-Only SQLite table `raw_news_archive` (never UPDATEs prior versions).
  - Separates scheduled_ts_utc, source_published_ts_utc, first_seen_ts_utc, retrieved_ts_utc.
  - Missing/invalid source timestamps are stored strictly as NULL + source_ts_trust_flag='missing'.
  - Tracks payload_hash so edits/revisions append a new version row while preserving first_seen_ts_utc.
  - Explicitly closes SQLite connections via contextlib.closing() for Windows safety.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import email.utils
import hashlib
import logging
import os
import sqlite3
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("news_archiver")

CENTRAL_BANK_RSS_FEEDS: dict[str, str] = {
    "fed_press": "https://www.federalreserve.gov/feeds/press_all.xml",
    "ecb_press": "https://www.ecb.europa.eu/rss/press.html",
    "boe_news": "https://www.bankofengland.co.uk/rss/news",
    "boj_news": "https://www.boj.or.jp/en/rss/whatsnew.xml",
}

FINNHUB_FOREX_URL = "https://finnhub.io/api/v1/news"


def parse_source_timestamp(raw_ts: str | None) -> tuple[str | None, str]:
    """
    Parse RFC2822 or ISO8601 source timestamp strictly into (utc_iso_or_None, trust_flag).
    NEVER substitutes current system time when missing or invalid.
    """
    if not raw_ts or not str(raw_ts).strip():
        return None, "missing"
    s = str(raw_ts).strip()

    # Try ISO-8601 first
    try:
        iso_s = s[:-1] + "+00:00" if s.endswith("Z") else s
        parsed = dt.datetime.fromisoformat(iso_s)
        if parsed.tzinfo is None:
            return None, "missing"
        flag = "explicit_utc" if parsed.utcoffset() == dt.timedelta(0) else "converted_tz"
        return parsed.astimezone(dt.timezone.utc).isoformat(), flag
    except ValueError:
        pass

    # Try RFC-2822 (standard RSS pubDate)
    try:
        parsed = email.utils.parsedate_to_datetime(s)
        if parsed is None or parsed.tzinfo is None:
            return None, "missing"
        flag = "explicit_utc" if parsed.utcoffset() == dt.timedelta(0) else "converted_tz"
        return parsed.astimezone(dt.timezone.utc).isoformat(), flag
    except (TypeError, ValueError):
        return None, "missing"


def _strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def _child_text(elem: ET.Element, names: set[str]) -> str:
    for child in elem:
        if _strip_ns(child.tag) in names and child.text:
            return child.text.strip()
    return ""


def fetch_rss_items(source_name: str, url: str, timeout: float = 15.0) -> list[dict[str, Any]]:
    retrieved_ts = dt.datetime.now(dt.timezone.utc).isoformat()
    try:
        resp = requests.get(
            url,
            timeout=timeout,
            headers={"User-Agent": "fx-intelligence-archiver/1.0"},
        )
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
    except Exception as exc:
        logger.warning("Failed fetching RSS %s: %s", source_name, type(exc).__name__)
        return []

    items: list[dict[str, Any]] = []
    for elem in root.iter():
        tag = _strip_ns(elem.tag)
        if tag not in {"item", "entry"}:
            continue
        title = _child_text(elem, {"title"})
        link = _child_text(elem, {"link", "id"})
        if not link:
            # Atom <link href="..."/>
            for ch in elem:
                if _strip_ns(ch.tag) == "link" and ch.attrib.get("href"):
                    link = ch.attrib["href"].strip()
                    break
        summary = _child_text(elem, {"description", "summary", "content"})
        pub_raw = _child_text(elem, {"pubdate", "published", "updated", "date"})
        src_ts_utc, trust_flag = parse_source_timestamp(pub_raw)

        if not title and not link:
            continue

        item_key_raw = f"{source_name}|{link or title}"
        item_id = hashlib.sha256(item_key_raw.encode("utf-8")).hexdigest()[:32]
        payload_hash = hashlib.sha256(f"{title}|{summary}|{link}".encode("utf-8")).hexdigest()

        items.append(
            {
                "item_id": item_id,
                "payload_hash": payload_hash,
                "source_name": source_name,
                "title": title,
                "summary": summary[:2000],
                "url": link,
                "scheduled_ts_utc": None,
                "source_published_ts_utc": src_ts_utc,
                "source_ts_trust_flag": trust_flag,
                "retrieved_ts_utc": retrieved_ts,
            }
        )
    return items


def fetch_finnhub_forex_items(api_key: str, timeout: float = 15.0) -> list[dict[str, Any]]:
    retrieved_ts = dt.datetime.now(dt.timezone.utc).isoformat()
    try:
        resp = requests.get(
            FINNHUB_FOREX_URL,
            params={"category": "forex", "token": api_key},
            timeout=timeout,
            headers={"User-Agent": "fx-intelligence-archiver/1.0"},
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        logger.warning("Failed fetching Finnhub forex news: %s", type(exc).__name__)
        return []

    if not isinstance(data, list):
        return []

    items: list[dict[str, Any]] = []
    for row in data:
        title = str(row.get("headline", "")).strip()
        summary = str(row.get("summary", "")).strip()
        link = str(row.get("url", "")).strip()
        epoch = row.get("datetime")
        if isinstance(epoch, (int, float)) and epoch > 0:
            src_ts_utc = dt.datetime.fromtimestamp(epoch, tz=dt.timezone.utc).isoformat()
            trust_flag = "explicit_utc"
        else:
            src_ts_utc, trust_flag = None, "missing"

        ext_id = str(row.get("id", "")) or link or title
        item_id = hashlib.sha256(f"finnhub_forex|{ext_id}".encode("utf-8")).hexdigest()[:32]
        payload_hash = hashlib.sha256(f"{title}|{summary}|{link}".encode("utf-8")).hexdigest()

        items.append(
            {
                "item_id": item_id,
                "payload_hash": payload_hash,
                "source_name": f"finnhub:{row.get('source', 'forex')}",
                "title": title,
                "summary": summary[:2000],
                "url": link,
                "scheduled_ts_utc": None,
                "source_published_ts_utc": src_ts_utc,
                "source_ts_trust_flag": trust_flag,
                "retrieved_ts_utc": retrieved_ts,
            }
        )
    return items


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS raw_news_archive (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            item_id TEXT NOT NULL,
            payload_hash TEXT NOT NULL,
            source_name TEXT NOT NULL,
            title TEXT NOT NULL,
            summary TEXT,
            url TEXT,
            scheduled_ts_utc TEXT,
            source_published_ts_utc TEXT,
            source_ts_trust_flag TEXT NOT NULL,
            first_seen_ts_utc TEXT NOT NULL,
            retrieved_ts_utc TEXT NOT NULL,
            UNIQUE(item_id, payload_hash)
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_news_item_id ON raw_news_archive(item_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_news_first_seen ON raw_news_archive(first_seen_ts_utc)")


def append_items_sqlite(items: list[dict[str, Any]], sqlite_path: Path) -> tuple[int, int]:
    """
    Append new items (or edited versions with a new payload_hash) without overwriting
    existing rows. Preserves original first_seen_ts_utc across revisions of the same item_id.
    Returns (inserted_new_items, inserted_revisions).
    """
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    new_count = 0
    rev_count = 0

    with contextlib.closing(sqlite3.connect(sqlite_path)) as conn:
        with conn:
            init_db(conn)
            for it in items:
                row = conn.execute(
                    "SELECT MIN(first_seen_ts_utc) FROM raw_news_archive WHERE item_id = ?",
                    (it["item_id"],),
                ).fetchone()
                existing_first_seen = row[0] if row and row[0] is not None else None
                first_seen = existing_first_seen or it["retrieved_ts_utc"]

                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO raw_news_archive (
                        item_id, payload_hash, source_name, title, summary, url,
                        scheduled_ts_utc, source_published_ts_utc, source_ts_trust_flag,
                        first_seen_ts_utc, retrieved_ts_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        it["item_id"],
                        it["payload_hash"],
                        it["source_name"],
                        it["title"],
                        it["summary"],
                        it["url"],
                        it["scheduled_ts_utc"],
                        it["source_published_ts_utc"],
                        it["source_ts_trust_flag"],
                        first_seen,
                        it["retrieved_ts_utc"],
                    ),
                )
                if cur.rowcount == 1:
                    if existing_first_seen is None:
                        new_count += 1
                    else:
                        rev_count += 1
    return new_count, rev_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one poll cycle of the Append-Only news archiver.")
    parser.add_argument("--db", type=Path, default=Path("data/live/live_archive.sqlite"))
    args = parser.parse_args()

    all_items: list[dict[str, Any]] = []
    for name, url in CENTRAL_BANK_RSS_FEEDS.items():
        fetched = fetch_rss_items(name, url)
        logger.info("RSS %-10s -> %d items", name, len(fetched))
        all_items.extend(fetched)

    finnhub_key = os.environ.get("FINNHUB_API_KEY", "").strip()
    if finnhub_key:
        fh_items = fetch_finnhub_forex_items(finnhub_key)
        logger.info("Finnhub forex -> %d items", len(fh_items))
        all_items.extend(fh_items)
    else:
        logger.info("FINNHUB_API_KEY not set; archived official Central Bank RSS feeds only.")

    new_cnt, rev_cnt = append_items_sqlite(all_items, args.db)
    logger.info("Archived %d new items and %d revisions -> %s", new_cnt, rev_cnt, args.db)


if __name__ == "__main__":
    main()