from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time

from src.live.weekly_calendar import load_dotenv_file, run_calendar_check

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s live_bot: %(message)s",
)
log = logging.getLogger("live_bot")


def run_rss_cycle(dry_run: bool = False) -> None:
    try:
        subprocess.run([sys.executable, "-m", "src.archiver.news_archiver"], check=False)
        cmd = [sys.executable, "-m", "src.live.telegram_bot_m1"]
        if dry_run:
            cmd.append("--dry-run")
        subprocess.run(cmd, check=False)
    except Exception as exc:
        log.error("RSS cycle error: %s", exc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Live FX Bot (Calendar T-30m + Central Bank RSS)")
    parser.add_argument("--interval", type=int, default=60, help="Polling interval in seconds (default: 60)")
    parser.add_argument("--rss-every", type=int, default=5, help="Run RSS check every N ticks (default: 5)")
    parser.add_argument("--lead-minutes", type=int, default=30, help="Calendar alert lead time in minutes")
    parser.add_argument("--high-only", action="store_true", help="Alert only High-Impact calendar releases")
    parser.add_argument("--dry-run", action="store_true", help="Do not send real Telegram messages")
    args = parser.parse_args()

    load_dotenv_file()
    log.info(
        "Starting Unified FX Bot | calendar_lead=%dm | interval=%ds | high_only=%s | dry_run=%s",
        args.lead_minutes,
        args.interval,
        args.high_only,
        args.dry_run,
    )

    tick = 0
    while True:
        try:
            run_calendar_check(
                lead_minutes=args.lead_minutes,
                dry_run=args.dry_run,
                high_only=args.high_only,
            )
            if tick % max(1, args.rss_every) == 0:
                run_rss_cycle(dry_run=args.dry_run)
        except KeyboardInterrupt:
            log.info("Stopped by user.")
            break
        except Exception as exc:
            log.exception("Unexpected error in main loop: %s", exc)

        tick += 1
        time.sleep(args.interval)


if __name__ == "__main__":
    main()