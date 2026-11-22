"""
CLI builder that transforms raw M1 Bid/Ask Parquet files (data/raw/*_M1.parquet)
into strictly aligned, leakage-free V1.1 datasets:
  - data/processed/m30_features.parquet
  - data/processed/m30_targets.parquet

Example:
    python -m src.features.run_build_dataset --config config/settings.yaml
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.features.m30_features import (
    add_loo_usd_factor,
    aggregate_m1_to_m30,
    build_causal_m30_features,
)
from src.labeling.triple_barrier import TripleBarrierConfig, label_m30_with_m1_bidask

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("build_dataset")


def load_settings(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build causal M30 features and Bid/Ask Triple-Barrier targets.")
    parser.add_argument("--config", type=Path, default=Path("config/settings.yaml"))
    args = parser.parse_args()

    cfg = load_settings(args.config)
    storage_cfg = cfg.get("storage", {})
    raw_dir = Path(storage_cfg.get("raw_candles_dir", "data/raw"))
    proc_dir = Path(storage_cfg.get("processed_dir", "data/processed"))
    proc_dir.mkdir(parents=True, exist_ok=True)

    instruments = cfg.get("instruments", ["EUR_USD", "USD_JPY"])
    target_instruments = set(cfg.get("target_instruments", ["EUR_USD", "USD_JPY"]))

    lbl_cfg_dict = cfg.get("labeling", {})
    tb_cfg = TripleBarrierConfig(
        horizon_min=int(lbl_cfg_dict.get("horizon_min", 240)),
        delta_min=int(lbl_cfg_dict.get("delta_min", 1)),
        k_tp=float(lbl_cfg_dict.get("k_tp", 1.8)),
        k_sl=float(lbl_cfg_dict.get("k_sl", 1.2)),
        min_barrier_pips=float(lbl_cfg_dict.get("min_barrier_pips", 8.0)),
        slip_in_pips=float(lbl_cfg_dict.get("slip_in_pips", 0.5)),
        slip_out_pips=float(lbl_cfg_dict.get("slip_out_pips", 0.5)),
        commission_pips=float(lbl_cfg_dict.get("commission_pips", 0.0)),
    )

    raw_m1_by_inst: dict[str, pd.DataFrame] = {}
    m30_feat_by_inst: dict[str, pd.DataFrame] = {}

    for inst in instruments:
        p = raw_dir / f"{inst}_M1.parquet"
        if not p.exists():
            logger.warning("Skipping %s (file not found: %s)", inst, p)
            continue
        m1_df = pd.read_parquet(p)
        raw_m1_by_inst[inst] = m1_df
        m30_raw = aggregate_m1_to_m30(m1_df, inst)
        m30_feat_by_inst[inst] = build_causal_m30_features(m30_raw, inst)
        logger.info("%s: %d M1 bars -> %d M30 bars", inst, len(m1_df), len(m30_feat_by_inst[inst]))

    if not m30_feat_by_inst:
        raise FileNotFoundError(f"No *_M1.parquet files found in {raw_dir}.")

    # Add Leave-One-Out USD factor across all loaded USD pairs
    m30_feat_by_inst = add_loo_usd_factor(m30_feat_by_inst)

    feat_frames = []
    target_frames = []
    for inst, feat_df in m30_feat_by_inst.items():
        if inst not in target_instruments:
            continue
        feat_frames.append(feat_df)
        tgt_df = label_m30_with_m1_bidask(feat_df, raw_m1_by_inst[inst], inst, cfg=tb_cfg)
        target_frames.append(tgt_df)

        valid_l = tgt_df["long_outcome"].dropna()
        valid_s = tgt_df["short_outcome"].dropna()
        logger.info(
            "%s targets (horizon=%dm, delta=%dm): Long=%s | Short=%s",
            inst,
            tb_cfg.horizon_min,
            tb_cfg.delta_min,
            valid_l.value_counts().to_dict(),
            valid_s.value_counts().to_dict(),
        )

    all_features = pd.concat(feat_frames, ignore_index=True).sort_values(["signal_ts_utc", "currency_pair"])
    all_targets = pd.concat(target_frames, ignore_index=True).sort_values(["signal_ts_utc", "currency_pair"])

    feat_out = proc_dir / "m30_features.parquet"
    tgt_out = proc_dir / "m30_targets.parquet"
    all_features.to_parquet(feat_out, compression="zstd", index=False)
    all_targets.to_parquet(tgt_out, compression="zstd", index=False)
    logger.info("Saved features (%d rows) -> %s", len(all_features), feat_out)
    logger.info("Saved targets  (%d rows) -> %s", len(all_targets), tgt_out)


if __name__ == "__main__":
    main()
