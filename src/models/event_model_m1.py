"""
Model 1 (Macro & News Event Intelligence): Build Event-Reaction Panel,
Train & Evaluate Pre-Event Volatility Shock (1A) and Post-Release Move (1B)
using chronological Purged Walk-Forward CV + Untouched Lockbox (2024+).

Saves trained bundle -> data/models/model1_bundle.joblib for Telegram alerts.

Usage:
    pip install scikit-learn joblib
    python -m src.models.event_model_m1
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.m30_features import compute_ny_rollover_flags, pip_size

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("model1_events")

TARGET_PAIRS = {
    "EUR_USD": ("EUR", "USD"),
    "USD_JPY": ("USD", "JPY"),
}


def _event_category_flags(names: pd.Series) -> pd.DataFrame:
    low = names.fillna("").str.lower()
    return pd.DataFrame(
        {
            "cat_jobs_nfp": low.str.contains("non-farm|payroll|unemployment|employment|jobless").astype(np.int8),
            "cat_inflation_cpi": low.str.contains("cpi|pce|inflation|ppi").astype(np.int8),
            "cat_central_bank": low.str.contains("rate|fomc|ecb|boj|fed|monetary|press conference|speech").astype(np.int8),
            "cat_gdp": low.str.contains("gdp").astype(np.int8),
            "cat_pmi_sales": low.str.contains("pmi|retail sales|ism|manufacturing|services").astype(np.int8),
        },
        index=names.index,
    )


def build_event_reaction_panel(
    events_path: Path,
    raw_dir: Path,
    lockbox_start: str = "2024-01-01T00:00:00Z",
) -> pd.DataFrame:
    """
    Join scheduled High/Medium macro event clusters with M1 Bid/Ask price reactions:
      - Pre-event state strictly from [T - 65m, T - 5m] (zero leakage).
      - Diurnal baseline RV: causal 60-day median 60m-RV for the same UTC hour.
      - Target 1A (Pre-event): post_rv_60m_ratio >= 2.0 (volatility shock).
      - Target 1B (Post-release): executable Bid/Ask net move from T+2m to T+122m.
    """
    ev = pd.read_parquet(events_path)
    ev["scheduled_ts_utc"] = pd.to_datetime(ev["scheduled_ts_utc"], utc=True).dt.as_unit("ns")
    ev = ev[ev["impact_tier"].isin(["High", "Medium"])].copy()

    # Aggregate simultaneous releases into one cluster per (scheduled_ts_utc, currency)
    cat_df = _event_category_flags(ev["event_name"])
    ev = pd.concat([ev, cat_df], axis=1)
    ev["is_high"] = (ev["impact_tier"] == "High").astype(np.int8)
    ev["abs_surprise"] = ev["surprise_zscore"].abs()

    # Keep the highest-impact / largest-surprise event representative per cluster
    ev = ev.sort_values(["scheduled_ts_utc", "currency", "is_high", "abs_surprise"], ascending=[True, True, False, False])
    clusters = (
        ev.groupby(["scheduled_ts_utc", "currency"], as_index=False)
        .agg(
            primary_event=("event_name", "first"),
            is_high_impact=("is_high", "max"),
            n_events_in_cluster=("event_name", "count"),
            surprise_zscore=("surprise_zscore", "first"),
            abs_surprise_zscore=("abs_surprise", "max"),
            has_surprise=("has_surprise", "max"),
            cat_jobs_nfp=("cat_jobs_nfp", "max"),
            cat_inflation_cpi=("cat_inflation_cpi", "max"),
            cat_central_bank=("cat_central_bank", "max"),
            cat_gdp=("cat_gdp", "max"),
            cat_pmi_sales=("cat_pmi_sales", "max"),
        )
        .sort_values("scheduled_ts_utc")
        .reset_index(drop=True)
    )

    all_rows: list[pd.DataFrame] = []
    min_ns = 60 * 1_000_000_000

    for pair, (base_ccy, quote_ccy) in TARGET_PAIRS.items():
        m1_path = raw_dir / f"{pair}_M1.parquet"
        if not m1_path.exists():
            logger.warning("Missing %s; skipping %s", m1_path, pair)
            continue

        m1 = pd.read_parquet(m1_path)
        m1 = m1[m1["complete"] == True].copy()  # noqa: E712
        m1["close_ts_utc"] = pd.to_datetime(m1["close_ts_utc"], utc=True).dt.as_unit("ns")
        m1 = m1.sort_values("close_ts_utc").drop_duplicates("close_ts_utc", keep="last").reset_index(drop=True)

        pip = pip_size(pair)
        ts_ns = m1["close_ts_utc"].astype("int64").to_numpy()
        bid_c = m1["bid_close"].to_numpy(dtype=np.float64)
        ask_c = m1["ask_close"].to_numpy(dtype=np.float64)
        mid_c = 0.5 * (bid_c + ask_c)
        spread_pips = (ask_c - bid_c) / pip

        # 1-minute squared log return (ignoring gaps > 5m)
        dt_diff = np.diff(ts_ns, prepend=ts_ns[0])
        log_ret = np.zeros_like(mid_c)
        log_ret[1:] = np.log(mid_c[1:] / mid_c[:-1])
        sq_ret = np.where((dt_diff > 0) & (dt_diff <= 5 * min_ns), log_ret ** 2, 0.0)
        cum_sq = np.concatenate([[0.0], np.cumsum(sq_ret)])

        # Causal hourly RV baseline: rolling 60-day median of 60m RV per UTC hour
        m1_rv60 = pd.Series(np.sqrt(np.maximum(0.0, pd.Series(sq_ret).rolling(60, min_periods=20).sum().to_numpy())))
        utc_hr = m1["close_ts_utc"].dt.hour
        diurnal_base_rv = (
            m1_rv60.groupby(utc_hr)
            .transform(lambda s: s.shift(60).rolling(window=60 * 20, min_periods=60).median())
            .to_numpy(dtype=np.float64)
        )

        sub = clusters[clusters["currency"].isin([base_ccy, quote_ccy])].copy().reset_index(drop=True)
        ev_ns = sub["scheduled_ts_utc"].astype("int64").to_numpy()
        n_ev = len(sub)

        pre_rv_60m = np.full(n_ev, np.nan)
        pre_drift_60m_pips = np.full(n_ev, np.nan)
        pre_spread_pips = np.full(n_ev, np.nan)
        post_rv_60m_ratio = np.full(n_ev, np.nan)
        post_max_spread_5m = np.full(n_ev, np.nan)
        post_exec_ret_2h_pips = np.full(n_ev, np.nan)

        n_m1 = len(ts_ns)
        for i in range(n_ev):
            t0 = ev_ns[i]
            # Strictly pre-event window: [T - 65m, T - 5m]
            i_pre_start = int(np.searchsorted(ts_ns, t0 - 65 * min_ns, side="left"))
            i_pre_end = int(np.searchsorted(ts_ns, t0 - 5 * min_ns, side="right")) - 1
            if i_pre_end <= i_pre_start + 10 or i_pre_end >= n_m1:
                continue
            if abs(ts_ns[i_pre_end] - (t0 - 5 * min_ns)) > 10 * min_ns:
                continue

            base_rv = diurnal_base_rv[i_pre_end]
            if np.isnan(base_rv) or base_rv <= 1e-9:
                continue

            pre_rv_60m[i] = float(np.sqrt(max(0.0, cum_sq[i_pre_end + 1] - cum_sq[i_pre_start])))
            pre_drift_60m_pips[i] = float((mid_c[i_pre_end] - mid_c[i_pre_start]) / pip)
            pre_spread_pips[i] = float(np.mean(spread_pips[i_pre_start : i_pre_end + 1]))

            # Post-event volatility window: [T, T + 60m]
            i_t0 = int(np.searchsorted(ts_ns, t0, side="left"))
            i_t5 = int(np.searchsorted(ts_ns, t0 + 5 * min_ns, side="right")) - 1
            i_t60 = int(np.searchsorted(ts_ns, t0 + 60 * min_ns, side="right")) - 1
            if i_t60 <= i_t0 + 10 or i_t60 >= n_m1:
                continue

            post_rv = float(np.sqrt(max(0.0, cum_sq[i_t60 + 1] - cum_sq[i_t0])))
            post_rv_60m_ratio[i] = post_rv / base_rv
            if i_t5 >= i_t0:
                post_max_spread_5m[i] = float(np.max(spread_pips[i_t0 : i_t5 + 1]))

            # Executable post-release move: T+2m -> T+122m (after initial HFT spike)
            i_entry = int(np.searchsorted(ts_ns, t0 + 2 * min_ns, side="left"))
            i_exit = int(np.searchsorted(ts_ns, t0 + 122 * min_ns, side="right")) - 1
            if i_exit > i_entry and i_exit < n_m1 and (ts_ns[i_entry] - (t0 + 2 * min_ns)) <= 3 * min_ns:
                post_exec_ret_2h_pips[i] = float((mid_c[i_exit] - mid_c[i_entry]) / pip)

        sub["currency_pair"] = pair
        sub["currency_is_base"] = (sub["currency"] == base_ccy).astype(np.int8)
        # Signed surprise relative to pair direction (+1 if bullish for pair, -1 if bearish)
        sign = np.where(sub["currency"] == base_ccy, 1.0, -1.0)
        sub["signed_surprise_for_pair"] = sub["surprise_zscore"] * sign

        frac_hr = sub["scheduled_ts_utc"].dt.hour + sub["scheduled_ts_utc"].dt.minute / 60.0
        sub["utc_hour_sin"] = np.sin(2.0 * np.pi * frac_hr / 24.0)
        sub["utc_hour_cos"] = np.cos(2.0 * np.pi * frac_hr / 24.0)
        sub["day_of_week"] = sub["scheduled_ts_utc"].dt.dayofweek.astype(np.int8)
        sub["is_ny_rollover"] = compute_ny_rollover_flags(sub["scheduled_ts_utc"]).astype(np.int8)

        sub["pre_rv_60m"] = pre_rv_60m
        sub["pre_drift_60m_pips"] = pre_drift_60m_pips
        sub["pre_spread_pips"] = pre_spread_pips
        sub["post_rv_60m_ratio"] = post_rv_60m_ratio
        sub["post_max_spread_5m"] = post_max_spread_5m
        sub["post_exec_ret_2h_pips"] = post_exec_ret_2h_pips

        # Binary targets
        sub["target_vol_shock"] = (sub["post_rv_60m_ratio"] >= 2.0).astype(np.int8)
        sub["target_exec_up_2h"] = (sub["post_exec_ret_2h_pips"] > 0.0).astype(np.int8)

        valid = sub.dropna(subset=["post_rv_60m_ratio", "post_exec_ret_2h_pips"]).copy()
        logger.info(
            "%s: %d aligned events | Vol-Shock rate (>=2x)=%.1f%% | Median 5m max spread=%.2f pips",
            pair,
            len(valid),
            100.0 * valid["target_vol_shock"].mean(),
            valid["post_max_spread_5m"].median(),
        )
        all_rows.append(valid)

    panel = pd.concat(all_rows, ignore_index=True).sort_values("scheduled_ts_utc").reset_index(drop=True)
    panel["is_lockbox"] = panel["scheduled_ts_utc"] >= pd.to_datetime(lockbox_start, utc=True)
    return panel


PRE_EVENT_FEATURES = [
    "is_high_impact",
    "n_events_in_cluster",
    "currency_is_base",
    "cat_jobs_nfp",
    "cat_inflation_cpi",
    "cat_central_bank",
    "cat_gdp",
    "cat_pmi_sales",
    "utc_hour_sin",
    "utc_hour_cos",
    "day_of_week",
    "is_ny_rollover",
    "pre_rv_60m",
    "pre_spread_pips",
]

POST_RELEASE_FEATURES = PRE_EVENT_FEATURES + [
    "signed_surprise_for_pair",
    "abs_surprise_zscore",
    "has_surprise",
    "pre_drift_60m_pips",
]


def _make_hgb_calibrated() -> CalibratedClassifierCV:
    base = HistGradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.05,
        max_iter=150,
        min_samples_leaf=40,
        l2_regularization=5.0,
        random_state=42,
    )
    return CalibratedClassifierCV(base, method="sigmoid", cv=3)


def _make_logistic_baseline() -> Pipeline:
    return Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.2, max_iter=500)),
        ]
    )


def run_walk_forward_eval(
    dev_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    model_factory: Any,
    min_train_years: int = 3,
    step_months: int = 6,
    purge_hours: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Timestamp-grouped chronological Purged Walk-Forward evaluation (zero leakage)."""
    ts = dev_df["scheduled_ts_utc"]
    start_t = ts.min()
    end_t = ts.max()
    cursor = start_t + pd.DateOffset(years=min_train_years)
    purge_delta = pd.Timedelta(hours=purge_hours)

    y_true_all = []
    y_prob_all = []

    while cursor < end_t:
        val_end = cursor + pd.DateOffset(months=step_months)
        train_mask = ts <= (cursor - purge_delta)
        val_mask = (ts > cursor) & (ts <= val_end)

        if train_mask.sum() < 200 or val_mask.sum() < 20:
            cursor = val_end
            continue

        X_tr = dev_df.loc[train_mask, feature_cols]
        y_tr = dev_df.loc[train_mask, target_col].to_numpy()
        X_va = dev_df.loc[val_mask, feature_cols]
        y_va = dev_df.loc[val_mask, target_col].to_numpy()

        if len(np.unique(y_tr)) < 2:
            cursor = val_end
            continue

        model = model_factory()
        model.fit(X_tr, y_tr)
        probs = model.predict_proba(X_va)[:, 1]
        y_true_all.append(y_va)
        y_prob_all.append(probs)
        cursor = val_end

    return np.concatenate(y_true_all), np.concatenate(y_prob_all)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate Model 1 (Pre-Event Vol + Post-Release Move).")
    parser.add_argument("--events", type=Path, default=Path("data/processed/macro_scheduled_events.parquet"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--panel-out", type=Path, default=Path("data/processed/model1_event_panel.parquet"))
    parser.add_argument("--model-out", type=Path, default=Path("data/models/model1_bundle.joblib"))
    parser.add_argument("--lockbox-start", type=str, default="2024-01-01T00:00:00Z")
    args = parser.parse_args()

    panel = build_event_reaction_panel(args.events, args.raw_dir, lockbox_start=args.lockbox_start)
    args.panel_out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(args.panel_out, compression="zstd", index=False)
    logger.info("Saved event reaction panel (%d rows) -> %s", len(panel), args.panel_out)

    dev = panel[~panel["is_lockbox"]].copy().reset_index(drop=True)
    lockbox = panel[panel["is_lockbox"]].copy().reset_index(drop=True)
    logger.info("Split: Development=%d rows | Untouched Lockbox (%s+)=%d rows", len(dev), args.lockbox_start, len(lockbox))

    # --- TASK 1A: Pre-Event Volatility Shock (60m RV >= 2x diurnal baseline) ---
    y_t_lr, p_lr = run_walk_forward_eval(dev, PRE_EVENT_FEATURES, "target_vol_shock", _make_logistic_baseline)
    y_t_gb, p_gb = run_walk_forward_eval(dev, PRE_EVENT_FEATURES, "target_vol_shock", _make_hgb_calibrated)
    base_rate = float(y_t_gb.mean())
    dummy_brier = brier_score_loss(y_t_gb, np.full_like(p_gb, base_rate))

    logger.info(
        "[Task 1A Pre-Event Vol Shock | Walk-Forward OOF] Dummy Brier=%.4f | L2-LogReg AUC=%.3f Brier=%.4f | HGB AUC=%.3f Brier=%.4f",
        dummy_brier,
        roc_auc_score(y_t_lr, p_lr),
        brier_score_loss(y_t_lr, p_lr),
        roc_auc_score(y_t_gb, p_gb),
        brier_score_loss(y_t_gb, p_gb),
    )

    # --- TASK 1B: Post-Release Executable 2h Direction (T+2m -> T+122m, High-Impact + Surprise only) ---
    dev_post = dev[(dev["is_high_impact"] == 1) & (dev["has_surprise"] == True)].copy().reset_index(drop=True)  # noqa: E712
    y_d_lr, pd_lr = run_walk_forward_eval(dev_post, POST_RELEASE_FEATURES, "target_exec_up_2h", _make_logistic_baseline)
    y_d_gb, pd_gb = run_walk_forward_eval(dev_post, POST_RELEASE_FEATURES, "target_exec_up_2h", _make_hgb_calibrated)
    logger.info(
        "[Task 1B Post-Release T+2m->T+122m Dir | High+Surprise OOF n=%d] L2-LogReg AUC=%.3f Brier=%.4f | HGB AUC=%.3f Brier=%.4f",
        len(y_d_gb),
        roc_auc_score(y_d_lr, pd_lr),
        brier_score_loss(y_d_lr, pd_lr),
        roc_auc_score(y_d_gb, pd_gb),
        brier_score_loss(y_d_gb, pd_gb),
    )

    # Fit final V1 Model 1A & 1B on full Development set and evaluate ONCE on Lockbox
    m1a = _make_hgb_calibrated()
    m1a.fit(dev[PRE_EVENT_FEATURES], dev["target_vol_shock"])
    lb_p_vol = m1a.predict_proba(lockbox[PRE_EVENT_FEATURES])[:, 1]
    logger.info(
        "[LOCKBOX Task 1A Vol Shock n=%d] AUC=%.3f | Brier=%.4f (Dummy=%.4f)",
        len(lockbox),
        roc_auc_score(lockbox["target_vol_shock"], lb_p_vol),
        brier_score_loss(lockbox["target_vol_shock"], lb_p_vol),
        brier_score_loss(lockbox["target_vol_shock"], np.full(len(lockbox), lockbox["target_vol_shock"].mean())),
    )

    m1b = _make_logistic_baseline()
    m1b.fit(dev_post[POST_RELEASE_FEATURES], dev_post["target_exec_up_2h"])
    lb_post = lockbox[(lockbox["is_high_impact"] == 1) & (lockbox["has_surprise"] == True)]  # noqa: E712
    if len(lb_post) >= 20:
        lb_p_dir = m1b.predict_proba(lb_post[POST_RELEASE_FEATURES])[:, 1]
        logger.info(
            "[LOCKBOX Task 1B Post-Release Dir n=%d] AUC=%.3f | Brier=%.4f",
            len(lb_post),
            roc_auc_score(lb_post["target_exec_up_2h"], lb_p_dir),
            brier_score_loss(lb_post["target_exec_up_2h"], lb_p_dir),
        )

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model_1a_vol_shock": m1a,
            "model_1b_post_dir": m1b,
            "pre_event_features": PRE_EVENT_FEATURES,
            "post_release_features": POST_RELEASE_FEATURES,
            "lockbox_start": args.lockbox_start,
        },
        args.model_out,
    )
    logger.info("Saved trained Model 1 bundle -> %s", args.model_out)


if __name__ == "__main__":
    main()