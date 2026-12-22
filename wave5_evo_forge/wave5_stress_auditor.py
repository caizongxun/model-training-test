"""
Wave 5 Step 3: 8-Dimension Stress Auditor + Full h-Phase Audit + 15-Coin Transfer Check
=======================================================================================
Upgrades Wave 3 stress_test_suite.py with two critical scientific safeguards:
  1) Automatic horizon detection from filename (_h4, _h12, etc.) — eliminates phase distortion!
  2) Full h-Phase Offset Audit (offset = 0 .. h-1): reports mean phase net5, WORST phase net5,
     and fraction of phases profitable so clock-phase lottery winners are instantly exposed.
  3) Optional Cross-Coin Zero-Re-Evolution Transfer Audit (--bundle-path): applies the exact
     BTC-evolved Champion Bundle (without re-evolving!) across all 15 USDT perpetual contracts
     to test universal cross-market validity and achieve higher statistical sample power!
"""
import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from genome_physics_lib import (
    ArchitectureGenome,
    execute_genome,
    load_market_features,
    save_table,
)

ALL_15_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT",
    "DOTUSDT", "UNIUSDT", "NEARUSDT", "ARBUSDT", "OPUSDT",
]


def detect_horizon(fname: str, default_h: int) -> int:
    m = re.search(r"_h(\d+)", fname)
    return int(m.group(1)) if m else default_h


def block_bootstrap_pvalue(net_arr: np.ndarray, block_len: int = 8, n_boot: int = 600, seed: int = 42) -> float:
    n = len(net_arr)
    if n < 25:
        return 1.0
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block_len))
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, n, size=nb)
        idx = np.concatenate([(np.arange(s, s + block_len) % n) for s in starts])[:n]
        means[b] = float(np.mean(net_arr[idx]))
    return float(np.mean(means <= 0.0))


def audit_one_stream(
    name: str,
    p_all: np.ndarray,
    r_all: np.ndarray,
    horizon: int,
    bar_hours: float,
    fee_bps: float,
    q_eval: float,
) -> dict:
    mask = np.isfinite(p_all) & np.isfinite(r_all)
    p, r = p_all[mask], r_all[mask]
    ppy = 8760.0 / (bar_hours * horizon)

    # Full h-Phase Offset Audit (offset = 0 .. horizon-1)
    phase_net5 = []
    phase_gross = []
    phase_sh = []
    for off in range(horizon):
        idx = np.arange(off, len(p), horizon)
        ph, rh = p[idx], r[idx]
        fin = np.abs(ph[ph != 0.0])
        th = float(np.quantile(fin, q_eval)) if (q_eval > 0 and len(fin) > 10) else 0.0
        pos = np.where(np.abs(ph) > th, np.sign(ph), 0.0)
        turn = np.abs(np.diff(pos, prepend=0.0))
        gross = pos * rh
        net5 = gross - (fee_bps * 1e-4) * turn
        na = max(1, int(np.sum(pos != 0.0)))
        phase_net5.append(float(np.sum(net5) / na * 1e4))
        phase_gross.append(float(np.sum(gross) / na * 1e4))
        phase_sh.append(float(np.mean(net5) / (np.std(net5) + 1e-12) * np.sqrt(ppy)))

    # Detailed 7-dimension checks on phase 0 (canonical)
    idx0 = np.arange(0, len(p), horizon)
    ph0, rh0 = p[idx0], r[idx0]
    fin0 = np.abs(ph0[ph0 != 0.0])
    th0 = float(np.quantile(fin0, q_eval)) if (q_eval > 0 and len(fin0) > 10) else 0.0
    pos0 = np.where(np.abs(ph0) > th0, np.sign(ph0), 0.0)
    turn0 = np.abs(np.diff(pos0, prepend=0.0))
    gross0 = pos0 * rh0
    net5_0 = gross0 - (fee_bps * 1e-4) * turn0
    net2_0 = gross0 - (2.0 * 1e-4) * turn0
    act0 = pos0 != 0.0
    na0 = max(1, int(np.sum(act0)))

    # +1 bar latency check (shift return by +1 raw bar)
    idx_d1 = np.arange(0, len(p) - 1, horizon)
    pos_d1 = np.where(np.abs(p[idx_d1]) > th0, np.sign(p[idx_d1]), 0.0)
    turn_d1 = np.abs(np.diff(pos_d1, prepend=0.0))
    net5_d1 = pos_d1 * r[idx_d1 + 1] - (fee_bps * 1e-4) * turn_d1
    delay1_bps = float(np.sum(net5_d1) / max(1, int(np.sum(pos_d1 != 0.0))) * 1e4)

    # H1 vs H2
    mid = len(net5_0) // 2
    h1_bps = float(np.sum(net5_0[:mid]) / max(1, int(np.sum(act0[:mid]))) * 1e4)
    h2_bps = float(np.sum(net5_0[mid:]) / max(1, int(np.sum(act0[mid:]))) * 1e4)

    # Outlier drop top 3%
    act_net = net5_0[act0]
    if len(act_net) >= 20:
        drop3 = float(np.mean(np.sort(act_net)[:-max(1, int(len(act_net) * 0.03))]) * 1e4)
    else:
        drop3 = 0.0

    # OLS Alpha t-stat & Beta
    if np.std(rh0) > 1e-12 and len(rh0) > 20:
        beta = float(np.cov(net5_0, rh0)[0, 1] / np.var(rh0))
        alpha_arr = net5_0 - beta * rh0
        alpha_t = float(np.mean(alpha_arr) / ((np.std(alpha_arr) + 1e-12) / np.sqrt(len(alpha_arr))))
    else:
        beta, alpha_t = 0.0, 0.0

    # Bootstrap p-value & Circular Shift Placebo
    pval = block_bootstrap_pvalue(net5_0, block_len=max(4, min(12, len(net5_0) // 15)))
    rng = np.random.default_rng(19)
    real_sh_g = float(np.mean(gross0) / (np.std(gross0) + 1e-12))
    null_sh = []
    if len(pos0) > 20:
        lo_s = max(3, len(pos0) // 10)
        for _ in range(150):
            shf = int(rng.integers(lo_s, len(pos0) - lo_s))
            ng = np.roll(pos0, shf) * rh0
            null_sh.append(float(np.mean(ng) / (np.std(ng) + 1e-12)))
    placebo_win = float(np.mean(real_sh_g > np.array(null_sh))) if null_sh else 0.5

    eq = np.cumsum(net5_0)
    max_dd = float(np.min(eq - np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]))

    return {
        "model": name,
        "h": horizon,
        "n_act_p0": int(np.sum(act0)),
        "ph_mean_net5": round(float(np.mean(phase_net5)), 3),
        "ph_min_net5": round(float(np.min(phase_net5)), 3),
        "ph_pos_frac": round(float(np.mean(np.array(phase_net5) > 0.0)), 3),
        "ph_mean_ann_sh": round(float(np.mean(phase_sh)), 3),
        "net2_p0": round(float(np.sum(net2_0) / na0 * 1e4), 3),
        "h1_net5": round(h1_bps, 3),
        "h2_net5": round(h2_bps, 3),
        "delay1_net5": round(delay1_bps, 3),
        "drop_top3": round(drop3, 3),
        "alpha_t": round(alpha_t, 2),
        "beta": round(beta, 3),
        "boot_p": round(pval, 4),
        "placebo": round(placebo_win, 4),
        "max_dd": round(max_dd, 4),
    }


def run_15coin_transfer_audit(
    bundle_path: Path,
    data_dir: Path,
    ext_dir: Path,
    out_dir: Path,
    test_bars: int,
    fee_bps: float,
) -> None:
    """Evaluates BTC-discovered Champion Bundle ZERO-RE-EVOLUTION across all 15 coins!"""
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    horizon = int(bundle["horizon"])
    use_pos = bool(bundle["use_positioning"])
    genomes = [ArchitectureGenome.from_dict(g) for g in bundle["genomes"]]
    weights = np.array(bundle["sharpe_weights"], dtype=np.float64)
    weights /= np.sum(weights)

    print(f"\n=== 15-COIN ZERO-RE-EVOLUTION TRANSFER AUDIT ({bundle['tag']}, M={len(genomes)}, h={horizon}) ===")
    coin_rows = []
    panel_net5 = {}

    for sym in ALL_15_SYMBOLS:
        pq = data_dir / f"{sym}_1h.parquet"
        if not pq.exists():
            continue
        X, r_next, ts, _ = load_market_features(data_dir, ext_dir, sym, "1h", horizon, use_positioning=use_pos)
        if len(X) < test_bars + 2500:
            continue
        # Warm up inner-loop state causally on past 6000 bars, evaluate ONLY on final test_bars
        seg_start = max(0, len(X) - (test_bars + 6000))
        Xs, rs, tss = X[seg_start:], r_next[seg_start:], ts[seg_start:]
        eval_start = len(Xs) - test_bars

        member_ps = []
        for g in genomes:
            pf = execute_genome(g, Xs, rs, horizon=horizon)
            sd = float(np.std(pf[:eval_start])) + 1e-6
            member_ps.append(np.clip(pf / sd, -3.0, 3.0))
        p_ens = np.column_stack(member_ps) @ weights
        row = audit_one_stream(sym, p_ens[eval_start:], rs[eval_start:], horizon, 1.0, fee_bps, q_eval=0.0)
        coin_rows.append(row)

        # Store non-overlapping phase-0 net5 series indexed by timestamp for 15-coin equal-weight portfolio
        idx0 = np.arange(eval_start, len(Xs), horizon)
        pos0 = np.sign(p_ens[idx0])
        turn0 = np.abs(np.diff(pos0, prepend=0.0))
        net5_0 = pos0 * rs[idx0] - (fee_bps * 1e-4) * turn0
        panel_net5[sym] = pd.Series(net5_0, index=pd.to_datetime(tss[idx0], utc=True))

    if not coin_rows:
        print("[SKIP] No coins available for 15-coin transfer audit.")
        return

    cdf = pd.DataFrame(coin_rows).sort_values("ph_mean_ann_sh", ascending=False)
    print(cdf.to_string(index=False))
    cdf.to_csv(out_dir / "transfer_15coin_scorecard.csv", index=False)

    # Portfolio-level 15-coin equal-weight summary (massive statistical power test!)
    port_df = pd.DataFrame(panel_net5).dropna(how="all").fillna(0.0)
    port_ret = port_df.mean(axis=1).to_numpy(dtype=np.float64)
    ppy = 8760.0 / float(horizon)
    ann_sh = float(np.mean(port_ret) / (np.std(port_ret) + 1e-12) * np.sqrt(ppy))
    t_stat = float(np.mean(port_ret) / ((np.std(port_ret) + 1e-12) / np.sqrt(len(port_ret))))
    pval = block_bootstrap_pvalue(port_ret, block_len=8)
    eq = np.cumsum(port_ret)
    max_dd = float(np.min(eq - np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]))
    print(
        f"\n>>> 15-COIN EQUAL-WEIGHT PORTFOLIO (Zero Re-Evolution, 5 bps Taker): "
        f"coins={len(coin_rows)} periods={len(port_ret)} cum_net5={np.sum(port_ret):+.4f} "
        f"ann_sharpe={ann_sh:+.3f} t_stat={t_stat:+.2f} boot_p={pval:.4f} max_dd={max_dd:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 5 8-Dimension Stress Auditor + Full h-Phase Audit")
    parser.add_argument("--scan-dirs", nargs="+", required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--default-horizon", type=int, default=12)
    parser.add_argument("--bar-hours", type=float, default=1.0)
    parser.add_argument("--q-eval", type=float, default=0.0)
    parser.add_argument("--fee-bps", type=float, default=5.0)
    parser.add_argument("--bundle-path", type=str, default="")
    parser.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um")
    parser.add_argument("--ext-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_ext")
    parser.add_argument("--transfer-test-bars", type=int, default=7800)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for ds in args.scan_dirs:
        dp = Path(ds)
        if not dp.exists():
            continue
        for f in sorted(list(dp.glob("*.parquet")) + list(dp.glob("*.csv"))):
            if "_vol_" in f.name or "scorecard" in f.name:
                continue
            try:
                df = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
            except Exception:
                continue
            if "ret_next" not in df.columns or len(df) < 60:
                continue
            h = detect_horizon(f.name, args.default_horizon)
            r_all = df["ret_next"].to_numpy(dtype=np.float64)
            for pc in [c for c in df.columns if c.startswith("pred")]:
                p_all = df[pc].to_numpy(dtype=np.float64)
                if np.nanstd(p_all) < 1e-12:
                    continue
                rows.append(audit_one_stream(f"{f.stem}:{pc}", p_all, r_all, h, args.bar_hours, args.fee_bps, args.q_eval))

    if rows:
        sdf = pd.DataFrame(rows).sort_values("ph_mean_ann_sh", ascending=False).reset_index(drop=True)
        sdf.to_csv(out_dir / "wave5_stress_scorecard.csv", index=False)
        print(f"\n=== WAVE 5 8-DIMENSION STRESS & FULL-PHASE SCORECARD (q={args.q_eval:.2f}, fee={args.fee_bps} bps) ===")
        print(sdf.to_string(index=False))

    if args.bundle_path and Path(args.bundle_path).exists():
        run_15coin_transfer_audit(
            Path(args.bundle_path), Path(args.data_dir), Path(args.ext_dir),
            out_dir, args.transfer_test_bars, args.fee_bps,
        )


if __name__ == "__main__":
    main()
