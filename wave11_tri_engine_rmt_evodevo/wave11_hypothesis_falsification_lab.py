"""
Wave 11 Step 6: 5-Hypothesis Scientific Falsification Lab
=========================================================
Empirically confirms or falsifies the 5 core open hypotheses across 2022-2026 market data:
  H1 (Seismic Invariant)   : Does Taker-Ratio Variance Compression predict top-10% 24h market
                             crash days better than Volatility or Forman-Ricci Curvature? (AUC)
  H2 (Short-Timeout Maker) : Using BTCUSDT_5m.parquet (if present), does 5m/15m/30m short-timeout
                             limit-then-taker execution beat 5 bps Immediate Taker?
  H3 (Multi-Year UTC Clock): Is the `00:00 + 14:00 UTC` dual-anchor edge structural across
                             2022, 2023, 2024, and 2025-2026, or a single-year artifact?
  H4 (TUR & Topology H0)   : Do high Thermodynamic EPR or high Topological H0 quintiles (Q1..Q5)
                             monotonically separate higher realized alpha?
  H5 (4-Year Walk-Forward) : Year-by-year out-of-sample survival of Engine C (Funding-Memory Carry)
                             across 2022 bear, 2023 chop, 2024 bull, and 2025-2026 bear-chop!
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from wave11_rmt_statarb_lib import (
    compute_epr_tur_gate,
    compute_forman_ricci_fragility,
    compute_persistent_homology_euler,
    compute_taker_var_compression,
    load_modality_split_full,
)

ALL_15_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT", "DOTUSDT", "UNIUSDT", "NEARUSDT", "ARBUSDT", "OPUSDT"]


def simple_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    mask = np.isfinite(y_true) & np.isfinite(scores)
    y = y_true[mask].astype(np.int64); s = scores[mask]
    n_pos = int(np.sum(y == 1)); n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0: return 0.5
    ranks = pd.Series(s).rank().to_numpy()
    return float((np.sum(ranks[y == 1]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 11 5-Hypothesis Scientific Falsification Lab")
    parser.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um")
    parser.add_argument("--ext-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_ext")
    parser.add_argument("--max-bars", type=int, default=35000)
    args = parser.parse_args()

    data_dir = Path(args.data_dir); ext_dir = Path(args.ext_dir)
    print("=========================================================================")
    print("  WAVE 11 SCIENTIFIC HYPOTHESIS FALSIFICATION LAB (2022 - 2026 DATA)")
    print("=========================================================================")

    # Load aligned 15-coin panel (24h horizon)
    dfs_r1, dfs_r24, dfs_imb, dfs_epr, dfs_f, syms = {}, {}, {}, {}, {}, []
    for sym in ALL_15_SYMBOLS:
        if not (data_dir / f"{sym}_1h.parquet").exists(): continue
        Xp, Xz, r24, ff24, ohlc, ts, hrs, rcp = load_modality_split_full(data_dir, ext_dir, sym, "1h", 24, True)
        if args.max_bars > 0 and len(Xp) > args.max_bars:
            Xp, Xz, r24, ff24, ohlc, ts, hrs, rcp = Xp[-args.max_bars:], Xz[-args.max_bars:], r24[-args.max_bars:], ff24[-args.max_bars:], ohlc[-args.max_bars:], ts[-args.max_bars:], hrs[-args.max_bars:], rcp[-args.max_bars:]
        idx = pd.to_datetime(ts, utc=True)
        r1 = np.diff(np.log(np.clip(ohlc[:, 3], 1e-8, None)), prepend=np.log(np.clip(ohlc[0, 3], 1e-8, None)))
        dfs_r1[sym] = pd.Series(r1, index=idx); dfs_r24[sym] = pd.Series(r24, index=idx)
        dfs_imb[sym] = pd.Series(Xp[:, 4], index=idx); dfs_epr[sym] = pd.Series(compute_epr_tur_gate(Xp, Xz), index=idx)
        dfs_f[sym] = pd.Series(rcp[:, 0], index=idx); syms.append(sym)

    cidx = dfs_r1[syms[0]].index
    for s in syms[1:]: cidx = cidx.intersection(dfs_r1[s].index)
    cidx = cidx.sort_values()
    R1 = np.column_stack([dfs_r1[s].loc[cidx].to_numpy() for s in syms])
    R24 = np.column_stack([dfs_r24[s].loc[cidx].to_numpy() for s in syms])
    IMB = np.column_stack([dfs_imb[s].loc[cidx].to_numpy() for s in syms])
    EPR = np.column_stack([dfs_epr[s].loc[cidx].to_numpy() for s in syms])
    FR = np.column_stack([dfs_f[s].loc[cidx].to_numpy() for s in syms])

    # --- HYPOTHESIS 1: Taker Variance Compression vs Volatility vs Forman-Ricci vs Topo H0 ---
    print("\n[H1] SEISMIC CRASH PRECURSOR TEST (Predicting Bottom-10% 24h Equal-Weight Market Crashes)")
    ew_r24 = np.mean(R24, axis=1)
    crash_y = (ew_r24 <= np.quantile(ew_r24, 0.10)).astype(np.int64)
    comp_r, _ = compute_taker_var_compression(IMB)
    ricci_c, _ = compute_forman_ricci_fragility(R1, win=72)
    h0_norm, eu_area, _ = compute_persistent_homology_euler(R1, win=168)
    ew_vol = pd.Series(np.mean(R1, axis=1)).rolling(72, min_periods=12).std().bfill().to_numpy()
    print(f"  AUC(-TakerVarCompression) = {simple_roc_auc(crash_y, -comp_r):.4f}  (>0.50 confirms compression precedes crashes)")
    print(f"  AUC(RealizedVol_72h)      = {simple_roc_auc(crash_y, ew_vol):.4f}")
    print(f"  AUC(-FormanRicciCurv)     = {simple_roc_auc(crash_y, -ricci_c):.4f}")
    print(f"  AUC(-Topo_H0_Persistence) = {simple_roc_auc(crash_y, -h0_norm):.4f}  (>0.50 confirms H0 collapse precedes crashes)")

    # --- HYPOTHESIS 2: Short-Timeout (5m/15m/30m/120m) Microstructure Maker Test on BTC 5m ---
    print("\n[H2] SHORT-TIMEOUT MICROSTRUCTURE EXECUTION CURVE (BTCUSDT_5m.parquet)")
    p5m = data_dir / "BTCUSDT_5m.parquet"
    if p5m.exists():
        df5 = pd.read_parquet(p5m).tail(100000).reset_index(drop=True)
        cl = df5["close"].to_numpy(dtype=np.float64); hi = df5["high"].to_numpy(dtype=np.float64); lo = df5["low"].to_numpy(dtype=np.float64)
        # Test random/hourly rebalance entries every 288 bars (24h) for pure execution friction measurement
        idx_e = np.arange(0, len(cl) - 30, 288)
        for to_bars, lbl in [(1, "5m "), (3, "15m"), (6, "30m"), (24, "2h ")]:
            fills, tot_cost = 0, 0.0
            for i in idx_e:
                p0 = cl[i]; w_lo = float(np.min(lo[i + 1 : i + 1 + to_bars])); p_ch = cl[i + to_bars]
                if w_lo < p0 * (1.0 - 4e-4):
                    fills += 1; tot_cost += 2.0
                else:
                    tot_cost += 5.0 + max(0.0, float(np.log(max(1e-9, p_ch) / max(1e-9, p0))) * 1e4)
            print(f"  Timeout={lbl} | MakerFill={fills/len(idx_e)*100:5.1f}% | EffectiveCost(4bp pierce + Chase)={tot_cost/len(idx_e):5.2f} bps (vs 5.00 bps Taker)")
    else:
        print("  [SKIP] BTCUSDT_5m.parquet not found.")

    # --- HYPOTHESIS 3: Multi-Year UTC Clock Stability (00:00 & 14:00 UTC vs Off-Peak) ---
    print("\n[H3] MULTI-YEAR UTC CLOCK STABILITY (Simple Contrarian Funding Signal by Year)")
    years = cidx.year.to_numpy(); hrs = cidx.hour.to_numpy()
    sig_simple = -np.sign(FR - np.mean(FR, axis=1, keepdims=True))
    pnl_simple = np.mean(sig_simple * R24, axis=1) * 1e4
    for yr in sorted(set(years)):
        m_yr = (years == yr)
        if np.sum(m_yr) < 500: continue
        m_0014 = m_yr & ((hrs == 0) | (hrs == 14))
        m_off = m_yr & (~((hrs == 0) | (hrs == 14)))
        print(f"  Year {yr} | Macro(00/14 UTC) gross={np.mean(pnl_simple[m_0014]):+6.2f} bps | Off-Peak gross={np.mean(pnl_simple[m_off]):+6.2f} bps")

    # --- HYPOTHESIS 4: Thermodynamic EPR (TUR) & Topological H0 Quintile Monotonicity ---
    print("\n[H4] THERMODYNAMIC EPR & TOPOLOGICAL H0 QUINTILE MONOTONICITY (Gross Alpha bps)")
    mean_epr = np.mean(EPR, axis=1)
    for name, feat in [("Thermo_EPR (TUR)", mean_epr), ("Topo_H0_Norm", h0_norm)]:
        qs = pd.qcut(feat, 5, labels=False, duplicates="drop")
        vals = [f"Q{q+1}:{np.mean(pnl_simple[qs==q]):+5.2f}" for q in range(5) if np.any(qs == q)]
        print(f"  {name:18s} | " + " | ".join(vals))

    # --- HYPOTHESIS 5: 4-Year Rolling Walk-Forward Survival of Structural Carry (Engine C Proxy) ---
    print("\n[H5] 4-YEAR WALK-FORWARD SURVIVAL OF FUNDING-PERSISTENCE CARRY (Gross & @5bps Proxy)")
    f_ema24 = pd.DataFrame(FR).ewm(span=24, min_periods=4).mean().to_numpy()
    w_c = -(f_ema24 - np.mean(f_ema24, axis=1, keepdims=True))
    w_c /= (np.sum(np.abs(w_c), axis=1, keepdims=True) + 1e-8)
    for yr in sorted(set(years)):
        m_yr = (years == yr)
        if np.sum(m_yr) < 500: continue
        idx_y = np.where(m_yr)[0][::48]
        r_y = np.sum(w_c[idx_y] * R24[idx_y], axis=1)  # 24h proxy per 48h rebalance
        sh_y = float(np.mean(r_y) / (np.std(r_y) + 1e-12) * np.sqrt(8760.0 / 48.0))
        print(f"  Year {yr} | periods={len(idx_y):3d} | mean_gross={np.mean(r_y)*1e4:+6.2f} bps | ann_sh_gross={sh_y:+.2f}")

    print("\n[DONE] 5-Hypothesis Falsification Lab Complete.")


if __name__ == "__main__":
    main()
