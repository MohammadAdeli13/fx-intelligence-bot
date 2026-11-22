"""
Exact Bid/Ask Triple-Barrier labeler implementing ARCHITECTURE_FINAL_V1.md (v1.1):

  - Two-timestamp contract:
      * signal_ts_utc = T (M30 bar close, where features & atr14_pips freeze)
      * assumed_exec_ts_utc = T + delta_min (simulated human fill time; never used as feature!)
  - Separate Long and Short targets (long_outcome, short_outcome in {+1, -1, 0}):
      * Long enters at Ask[T + delta] + slip_in, exits TP/SL/Timeout on Bid.
      * Short enters at Bid[T + delta] - slip_in, exits TP/SL/Timeout on Ask.
  - Zero double-counting of spread: spread is embedded once in the entry fill price E
    relative to the exit side (Bid for Long, Ask for Short).
  - M1 path walk resolves intrabar M30 hits to 1-minute precision; if both TP and SL
    are touched inside the same M1 bar, conservatively records Stop-Loss (-1).
  - Records exact exit_ts_utc for leakage-free Purging in Walk-Forward CV.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features.m30_features import pip_size


@dataclass(frozen=True)
class TripleBarrierConfig:
    horizon_min: int = 240
    delta_min: int = 1
    k_tp: float = 1.8
    k_sl: float = 1.2
    min_barrier_pips: float = 8.0
    slip_in_pips: float = 0.5
    slip_out_pips: float = 0.5
    commission_pips: float = 0.0
    max_entry_wait_min: int = 2


def label_m30_with_m1_bidask(
    m30_features_df: pd.DataFrame,
    m1_raw_df: pd.DataFrame,
    instrument: str,
    cfg: TripleBarrierConfig | None = None,
) -> pd.DataFrame:
    """
    Build exact Bid/Ask Triple-Barrier Long and Short targets for every M30 row using M1 bars.

    Never fabricates missing market bars: if no M1 bar exists near T + delta_min or if
    the forward horizon lacks price data (e.g., end of dataset), outcome is NaN.
    """
    c = cfg or TripleBarrierConfig()
    pip = pip_size(instrument)

    m1 = m1_raw_df.copy()
    if "complete" in m1.columns:
        m1 = m1[m1["complete"] == True].copy()  # noqa: E712
    m1["close_ts_utc"] = pd.to_datetime(m1["close_ts_utc"], utc=True).dt.as_unit("ns")
    m1 = m1.sort_values("close_ts_utc").drop_duplicates(subset=["close_ts_utc"], keep="last").reset_index(drop=True)

    # Convert M1 timestamps to int64 nanoseconds for fast binary search
    m1_ts = m1["close_ts_utc"].astype("int64").to_numpy()
    bid_hi = m1["bid_high"].to_numpy(dtype=np.float64)
    bid_lo = m1["bid_low"].to_numpy(dtype=np.float64)
    bid_cl = m1["bid_close"].to_numpy(dtype=np.float64)
    ask_hi = m1["ask_high"].to_numpy(dtype=np.float64)
    ask_lo = m1["ask_low"].to_numpy(dtype=np.float64)
    ask_cl = m1["ask_close"].to_numpy(dtype=np.float64)

    m30 = m30_features_df.sort_values("signal_ts_utc").reset_index(drop=True)
    sig_ts_series = pd.to_datetime(m30["signal_ts_utc"], utc=True).dt.as_unit("ns")
    sig_ts_ns = sig_ts_series.astype("int64").to_numpy()
    atrs = m30["atr14_pips"].to_numpy(dtype=np.float64)

    delta_ns = int(c.delta_min * 60 * 1_000_000_000)
    horizon_ns = int(c.horizon_min * 60 * 1_000_000_000)
    max_wait_ns = int(c.max_entry_wait_min * 60 * 1_000_000_000)

    n = len(m30)
    exec_ts_out = np.full(n, pd.NaT.value, dtype=np.int64)
    long_outcome = np.full(n, np.nan, dtype=np.float64)
    long_net_pips = np.full(n, np.nan, dtype=np.float64)
    long_exit_ns = np.full(n, pd.NaT.value, dtype=np.int64)

    short_outcome = np.full(n, np.nan, dtype=np.float64)
    short_net_pips = np.full(n, np.nan, dtype=np.float64)
    short_exit_ns = np.full(n, pd.NaT.value, dtype=np.int64)

    tp_pips_arr = np.full(n, np.nan, dtype=np.float64)
    sl_pips_arr = np.full(n, np.nan, dtype=np.float64)

    n_m1 = len(m1_ts)
    slip_in_px = c.slip_in_pips * pip
    slip_out_px = c.slip_out_pips * pip

    for i in range(n):
        atr_val = atrs[i]
        if np.isnan(atr_val):
            continue

        target_exec_ns = sig_ts_ns[i] + delta_ns
        idx_entry = int(np.searchsorted(m1_ts, target_exec_ns, side="left"))
        if idx_entry >= n_m1:
            continue
        # Ensure an actual M1 quote exists within max_entry_wait_min of T + delta
        if (m1_ts[idx_entry] - target_exec_ns) > max_wait_ns:
            continue

        entry_ts = m1_ts[idx_entry]
        expiry_ts = entry_ts + horizon_ns
        idx_end = int(np.searchsorted(m1_ts, expiry_ts, side="right")) - 1

        # Require at least one M1 bar strictly after entry and data reaching near expiry
        if idx_end <= idx_entry:
            continue
        # If dataset ended before expiry_ts, leave NaN (incomplete forward horizon)
        if m1_ts[-1] < expiry_ts:
            continue

        exec_ts_out[i] = entry_ts
        d_tp_pips = max(c.k_tp * atr_val, c.min_barrier_pips)
        d_sl_pips = max(c.k_sl * atr_val, c.min_barrier_pips)
        tp_pips_arr[i] = d_tp_pips
        sl_pips_arr[i] = d_sl_pips

        d_tp_px = d_tp_pips * pip
        d_sl_px = d_sl_pips * pip

        # --- LONG: enter on Ask[T+delta] + slip_in; check TP/SL/Timeout on Bid ---
        e_long = ask_cl[idx_entry] + slip_in_px
        u_long = e_long + d_tp_px
        d_long = e_long - d_sl_px

        l_lbl = 0.0
        l_exit_idx = idx_end
        for j in range(idx_entry + 1, idx_end + 1):
            hit_tp = bid_hi[j] >= u_long
            hit_sl = bid_lo[j] <= d_long
            if hit_sl:
                # Conservative rule: if both TP & SL touched inside same M1 bar -> SL (-1)
                l_lbl = -1.0
                l_exit_idx = j
                break
            if hit_tp:
                l_lbl = 1.0
                l_exit_idx = j
                break

        long_outcome[i] = l_lbl
        long_exit_ns[i] = m1_ts[l_exit_idx]
        if l_lbl == 1.0:
            # Spread is already baked into e_long vs bid_hi; never double-subtract spread
            long_net_pips[i] = d_tp_pips - c.commission_pips
        elif l_lbl == -1.0:
            long_net_pips[i] = -(d_sl_pips + c.slip_out_pips + c.commission_pips)
        else:
            long_net_pips[i] = ((bid_cl[l_exit_idx] - slip_out_px - e_long) / pip) - c.commission_pips

        # --- SHORT: enter on Bid[T+delta] - slip_in; check TP/SL/Timeout on Ask ---
        e_short = bid_cl[idx_entry] - slip_in_px
        d_short_tp = e_short - d_tp_px
        u_short_sl = e_short + d_sl_px

        s_lbl = 0.0
        s_exit_idx = idx_end
        for j in range(idx_entry + 1, idx_end + 1):
            hit_tp = ask_lo[j] <= d_short_tp
            hit_sl = ask_hi[j] >= u_short_sl
            if hit_sl:
                s_lbl = -1.0
                s_exit_idx = j
                break
            if hit_tp:
                s_lbl = 1.0
                s_exit_idx = j
                break

        short_outcome[i] = s_lbl
        short_exit_ns[i] = m1_ts[s_exit_idx]
        if s_lbl == 1.0:
            short_net_pips[i] = d_tp_pips - c.commission_pips
        elif s_lbl == -1.0:
            short_net_pips[i] = -(d_sl_pips + c.slip_out_pips + c.commission_pips)
        else:
            short_net_pips[i] = ((e_short - (ask_cl[s_exit_idx] + slip_out_px)) / pip) - c.commission_pips

    return pd.DataFrame(
        {
            "signal_ts_utc": sig_ts_series,
            "assumed_exec_ts_utc": pd.to_datetime(exec_ts_out, unit="ns", utc=True),
            "currency_pair": instrument.upper(),
            "horizon_min": np.int32(c.horizon_min),
            "delta_min": np.int32(c.delta_min),
            "tp_pips": tp_pips_arr,
            "sl_pips": sl_pips_arr,
            "long_outcome": pd.Series(long_outcome, dtype="Int8"),
            "long_net_pips": long_net_pips,
            "long_exit_ts_utc": pd.to_datetime(long_exit_ns, unit="ns", utc=True),
            "short_outcome": pd.Series(short_outcome, dtype="Int8"),
            "short_net_pips": short_net_pips,
            "short_exit_ts_utc": pd.to_datetime(short_exit_ns, unit="ns", utc=True),
        }
    )
