"""
Read-only OANDA v20 Practice REST API client for FX market-data ingestion.

Scope:
  - Strictly READ-ONLY (GET requests only; no order, trade, or account mutations).
  - Practice REST base URL: https://api-fxpractice.oanda.com/v3
  - Historical Bid/Ask candles (price=BA) with chunked pagination & UTC timestamps.
  - Documented account live-pricing endpoint (kept separate from historical candles;
    unverified against live Practice API until explicitly tested with real credentials).
"""

from __future__ import annotations

import datetime as dt
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import requests

logger = logging.getLogger(__name__)

PRACTICE_BASE_URL = "https://api-fxpractice.oanda.com/v3"
ALLOWED_INSTRUMENTS = frozenset({"EUR_USD", "USD_JPY", "GBP_USD", "USD_CHF", "USD_CAD", "AUD_USD"})

# Exact bar duration for supported OANDA granularities
GRANULARITY_DELTAS: dict[str, dt.timedelta] = {
    "S5": dt.timedelta(seconds=5),
    "M1": dt.timedelta(minutes=1),
    "M5": dt.timedelta(minutes=5),
    "M15": dt.timedelta(minutes=15),
    "M30": dt.timedelta(minutes=30),
    "H1": dt.timedelta(hours=1),
    "H4": dt.timedelta(hours=4),
    "D": dt.timedelta(days=1),
}

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class OandaAPIError(RuntimeError):
    """Raised when OANDA API returns an error or invalid payload."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class CandleRecord:
    """Single Bid/Ask OHLC candle record preserving exact UTC timestamps and flags."""

    instrument: str
    granularity: str
    open_ts_utc: dt.datetime
    close_ts_utc: dt.datetime
    bid_open: float
    bid_high: float
    bid_low: float
    bid_close: float
    ask_open: float
    ask_high: float
    ask_low: float
    ask_close: float
    volume: int
    complete: bool


@dataclass(frozen=True)
class LivePriceSnapshot:
    """Single top-of-book live pricing snapshot from OANDA account pricing endpoint."""

    instrument: str
    quote_ts_utc: dt.datetime
    retrieved_ts_utc: dt.datetime
    status: str
    tradeable: bool
    bid: float
    ask: float
    bid_liquidity: int | None
    ask_liquidity: int | None
    closeout_bid: float | None
    closeout_ask: float | None


def parse_oanda_rfc3339(ts_str: str) -> dt.datetime:
    """Parse OANDA RFC3339 UTC timestamp (supports nanosecond precision) to UTC datetime."""
    raw = ts_str.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    if "." in raw:
        head, tail = raw.split(".", 1)
        if "+" in tail:
            frac, tz = tail.split("+", 1)
            tz = "+" + tz
        elif "-" in tail:
            frac, tz = tail.split("-", 1)
            tz = "-" + tz
        else:
            frac, tz = tail, "+00:00"
        # Python datetime supports up to 6 fractional digits (microseconds)
        frac = (frac[:6]).ljust(6, "0")
        raw = f"{head}.{frac}{tz}"
    parsed = dt.datetime.fromisoformat(raw)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def format_oanda_rfc3339(ts_utc: dt.datetime) -> str:
    """Format a timezone-aware datetime as RFC3339 UTC string for OANDA query params."""
    if ts_utc.tzinfo is None:
        raise ValueError("Timestamp must be timezone-aware UTC.")
    return ts_utc.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000000000Z")


def deduplicate_candles(candles: Iterable[CandleRecord]) -> list[CandleRecord]:
    """
    Deduplicate candles by (instrument, granularity, open_ts_utc).
    If a duplicate key appears, prefer complete=True over complete=False.
    Returns records sorted ascending by open_ts_utc.
    """
    by_key: dict[tuple[str, str, dt.datetime], CandleRecord] = {}
    for rec in candles:
        key = (rec.instrument, rec.granularity, rec.open_ts_utc)
        existing = by_key.get(key)
        if existing is None or (not existing.complete and rec.complete):
            by_key[key] = rec
    return sorted(by_key.values(), key=lambda r: (r.instrument, r.granularity, r.open_ts_utc))


def filter_complete_candles(candles: Iterable[CandleRecord]) -> list[CandleRecord]:
    """Return only complete candles (complete == True) safe for training or signals."""
    return [c for c in candles if c.complete]


class OandaPracticeClient:
    """
    Minimal read-only client for OANDA v20 Practice REST API.

    Security guarantees:
      - Credentials are loaded from environment variables (or explicit injection in tests).
      - Token and Authorization headers are never logged or exposed in __repr__ / errors.
      - Only HTTP GET requests are issued; mutating endpoints are not implemented.
    """

    def __init__(
        self,
        api_token: str | None = None,
        account_id: str | None = None,
        base_url: str = PRACTICE_BASE_URL,
        timeout_seconds: float = 15.0,
        max_retries: int = 4,
        backoff_base_seconds: float = 0.5,
        min_request_interval_seconds: float = 0.1,
        max_candles_per_request: int = 5000,
        session: requests.Session | None = None,
    ) -> None:
        token = api_token if api_token is not None else os.environ.get("OANDA_API_TOKEN", "")
        acct = account_id if account_id is not None else os.environ.get("OANDA_ACCOUNT_ID", "")
        if not token.strip():
            raise ValueError("Missing OANDA API token. Set environment variable OANDA_API_TOKEN.")
        if not acct.strip():
            raise ValueError("Missing OANDA account ID. Set environment variable OANDA_ACCOUNT_ID.")
        if "fxtrade.oanda.com" in base_url.lower():
            raise ValueError("Live trading API URL is forbidden; use OANDA Practice base URL only.")

        self._api_token = token.strip()
        self.account_id = acct.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = int(max_retries)
        self.backoff_base_seconds = float(backoff_base_seconds)
        self.min_request_interval_seconds = float(min_request_interval_seconds)
        self.max_candles_per_request = min(int(max_candles_per_request), 5000)
        self._last_request_monotonic: float = 0.0

        self._session = session or requests.Session()
        self._session.headers.update(
            {
                "Authorization": f"Bearer {self._api_token}",
                "Accept-Datetime-Format": "RFC3339",
                "User-Agent": "fx-intelligence-readonly/1.0",
            }
        )

    def __repr__(self) -> str:
        return (
            f"OandaPracticeClient(base_url={self.base_url!r}, "
            f"account_id={self.account_id!r}, api_token='***REDACTED***')"
        )

    def _throttle(self) -> None:
        if self.min_request_interval_seconds <= 0:
            return
        elapsed = time.monotonic() - self._last_request_monotonic
        if elapsed < self.min_request_interval_seconds:
            time.sleep(self.min_request_interval_seconds - elapsed)

    def _get_json(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Issue a read-only GET request with retry/backoff and sanitized error reporting."""
        url = f"{self.base_url}/{path.lstrip('/')}"
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                self._last_request_monotonic = time.monotonic()
                resp = self._session.get(url, params=params, timeout=self.timeout_seconds)
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    raise OandaAPIError(f"Network error calling {path}: {type(exc).__name__}") from exc
                delay = self.backoff_base_seconds * (2 ** attempt)
                logger.warning("Transient network error on %s (attempt %d); retrying in %.2fs", path, attempt + 1, delay)
                time.sleep(delay)
                continue
            except requests.RequestException as exc:
                raise OandaAPIError(f"Request failed calling {path}: {type(exc).__name__}") from exc

            if resp.status_code == 200:
                try:
                    data = resp.json()
                except ValueError as exc:
                    raise OandaAPIError(f"Invalid JSON payload from {path}", status_code=200) from exc
                if not isinstance(data, dict):
                    raise OandaAPIError(f"Unexpected non-object JSON payload from {path}", status_code=200)
                return data

            if resp.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                retry_after = resp.headers.get("Retry-After")
                if retry_after and retry_after.replace(".", "", 1).isdigit():
                    delay = float(retry_after)
                else:
                    delay = self.backoff_base_seconds * (2 ** attempt)
                logger.warning(
                    "HTTP %d on %s (attempt %d); retrying in %.2fs",
                    resp.status_code,
                    path,
                    attempt + 1,
                    delay,
                )
                time.sleep(delay)
                continue

            # Never log headers or token; extract OANDA errorMessage if available
            err_msg = f"HTTP {resp.status_code} on {path}"
            try:
                body = resp.json()
                if isinstance(body, dict) and "errorMessage" in body:
                    err_msg = f"{err_msg}: {body['errorMessage']}"
            except ValueError:
                pass
            raise OandaAPIError(err_msg, status_code=resp.status_code)

        raise OandaAPIError(f"Exhausted retries calling {path}") from last_exc

    @staticmethod
    def _validate_instrument(instrument: str) -> str:
        inst = instrument.strip().upper()
        if inst not in ALLOWED_INSTRUMENTS:
            raise ValueError(
                f"Unsupported instrument {instrument!r}. Initially supported: {sorted(ALLOWED_INSTRUMENTS)}"
            )
        return inst

    @staticmethod
    def _validate_granularity(granularity: str) -> str:
        gran = granularity.strip().upper()
        if gran not in GRANULARITY_DELTAS:
            raise ValueError(
                f"Unsupported granularity {granularity!r}. Supported: {sorted(GRANULARITY_DELTAS)}"
            )
        return gran

    @staticmethod
    def _parse_candle(item: dict[str, Any], instrument: str, granularity: str) -> CandleRecord:
        if "bid" not in item or "ask" not in item:
            raise OandaAPIError(
                f"Missing separate bid/ask fields in candle payload for {instrument} {granularity}."
            )
        bid = item["bid"]
        ask = item["ask"]
        open_ts = parse_oanda_rfc3339(str(item["time"]))
        close_ts = open_ts + GRANULARITY_DELTAS[granularity]
        return CandleRecord(
            instrument=instrument,
            granularity=granularity,
            open_ts_utc=open_ts,
            close_ts_utc=close_ts,
            bid_open=float(bid["o"]),
            bid_high=float(bid["h"]),
            bid_low=float(bid["l"]),
            bid_close=float(bid["c"]),
            ask_open=float(ask["o"]),
            ask_high=float(ask["h"]),
            ask_low=float(ask["l"]),
            ask_close=float(ask["c"]),
            volume=int(item["volume"]),
            complete=bool(item["complete"]),
        )

    def fetch_candles_page(
        self,
        instrument: str,
        granularity: str,
        start_utc: dt.datetime,
        count: int | None = None,
    ) -> list[CandleRecord]:
        """Fetch a single page (up to 5,000) of Bid/Ask candles starting from start_utc."""
        inst = self._validate_instrument(instrument)
        gran = self._validate_granularity(granularity)
        page_count = min(int(count or self.max_candles_per_request), 5000)

        params = {
            "granularity": gran,
            "price": "BA",
            "from": format_oanda_rfc3339(start_utc),
            "count": page_count,
            "includeFirst": "true",
        }
        path = f"accounts/{self.account_id}/instruments/{inst}/candles"
        payload = self._get_json(path, params=params)
        raw_candles = payload.get("candles", [])
        if not isinstance(raw_candles, list):
            raise OandaAPIError(f"Malformed 'candles' list in response for {inst} {gran}.")
        return [self._parse_candle(item, inst, gran) for item in raw_candles]

    def fetch_historical_candles(
        self,
        instrument: str,
        granularity: str,
        start_utc: dt.datetime,
        end_utc: dt.datetime,
        include_incomplete: bool = False,
    ) -> list[CandleRecord]:
        """
        Chunked historical Bid/Ask candle retrieval over [start_utc, end_utc] (UTC).

        - Automatically paginates when the requested range exceeds OANDA's 5,000-candle cap.
        - Deduplicates strictly by (instrument, granularity, open_ts_utc).
        - Excludes incomplete candles by default (include_incomplete=False) so unfinished
          bars are never used for model training or signal generation.
        - Never fabricates or interpolates missing candles (e.g., weekends/holidays).
        """
        inst = self._validate_instrument(instrument)
        gran = self._validate_granularity(granularity)
        if start_utc.tzinfo is None or end_utc.tzinfo is None:
            raise ValueError("start_utc and end_utc must be timezone-aware UTC datetimes.")
        start_u = start_utc.astimezone(dt.timezone.utc)
        end_u = end_utc.astimezone(dt.timezone.utc)
        if end_u < start_u:
            raise ValueError("end_utc must be >= start_utc.")

        bar_delta = GRANULARITY_DELTAS[gran]
        cursor = start_u
        collected: list[CandleRecord] = []

        while cursor <= end_u:
            page = self.fetch_candles_page(
                instrument=inst,
                granularity=gran,
                start_utc=cursor,
                count=self.max_candles_per_request,
            )
            if not page:
                break

            in_range = [c for c in page if start_u <= c.open_ts_utc <= end_u]
            collected.extend(in_range)

            last_ts = page[-1].open_ts_utc
            next_cursor = last_ts + bar_delta
            # Guard against infinite loop if API returns non-advancing timestamp
            if next_cursor <= cursor:
                break
            if last_ts >= end_u:
                break
            # If fewer than a full page were returned and we haven't reached end_u,
            # OANDA may have hit the current live edge (no more candles available).
            if len(page) < self.max_candles_per_request:
                break
            cursor = next_cursor

        deduped = deduplicate_candles(collected)
        if not include_incomplete:
            return filter_complete_candles(deduped)
        return deduped

    def fetch_live_pricing(self, instruments: Sequence[str]) -> list[LivePriceSnapshot]:
        """
        Fetch live top-of-book pricing via OANDA's documented account pricing endpoint:
            GET /v3/accounts/{accountID}/pricing?instruments=...

        NOTE: Kept strictly separate from historical candle data. Do NOT treat this
        endpoint as verified until tested against the real Practice API with valid
        credentials and an HTTP 200 response is observed.
        """
        if not instruments:
            raise ValueError("At least one instrument must be provided.")
        validated = [self._validate_instrument(i) for i in instruments]

        params = {"instruments": ",".join(validated)}
        path = f"accounts/{self.account_id}/pricing"
        payload = self._get_json(path, params=params)
        retrieved_ts = dt.datetime.now(dt.timezone.utc)

        raw_prices = payload.get("prices", [])
        if not isinstance(raw_prices, list):
            raise OandaAPIError("Malformed 'prices' list in live pricing response.")

        snapshots: list[LivePriceSnapshot] = []
        for item in raw_prices:
            bids = item.get("bids") or []
            asks = item.get("asks") or []
            if not bids or not asks:
                raise OandaAPIError(f"Missing bids or asks in pricing payload for {item.get('instrument')}.")

            top_bid = bids[0]
            top_ask = asks[0]
            snapshots.append(
                LivePriceSnapshot(
                    instrument=str(item["instrument"]),
                    quote_ts_utc=parse_oanda_rfc3339(str(item["time"])),
                    retrieved_ts_utc=retrieved_ts,
                    status=str(item.get("status", "unknown")),
                    tradeable=bool(item.get("tradeable", False)),
                    bid=float(top_bid["price"]),
                    ask=float(top_ask["price"]),
                    bid_liquidity=int(top_bid["liquidity"]) if "liquidity" in top_bid else None,
                    ask_liquidity=int(top_ask["liquidity"]) if "liquidity" in top_ask else None,
                    closeout_bid=float(item["closeoutBid"]) if "closeoutBid" in item else None,
                    closeout_ask=float(item["closeoutAsk"]) if "closeoutAsk" in item else None,
                )
            )
        return snapshots
