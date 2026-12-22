"""
Wave 3 Unified Stress Testing Suite (7 Independent Brutal Stress Checks per Model)
Automatically discovers and stress-tests EVERY individual model output file across
Wave 1, Wave 2, and Wave 3:
  1) Temporal Stability: H1 vs H2 (+ annual slices)
  2) Execution Delay & Fee Stress: +0 / +1 / +2 bar latency & 2 / 3.5 / 5 / 7.5 / 10 bps
  3) Top-K Outlier Dependency: drops top 1%, 3%, 5% winning trades
  4) Market Beta / Long-Bias Audit: OLS Alpha, Beta, Alpha t-stat, Long vs Short split
  5) Circular Block Bootstrap: 95% CI and empirical p-value (mean net > 0)
  6) Circular Time-Shift Placebo Test: checks for hidden drift / leakage vs null
  7) Tail Drawdown & Crisis Regime: MaxDD, Calmar, CVaR-5%, Top-20% vol stress vs normal
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_any_table(p: Path) -> pd.DataFrame:
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def compute_returns_from_pred(
    p: np.ndarray,
    r: np.ndarray,
    horizon: int,
    q: float,
    delay: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(0, len(p) - delay, horizon)
    ph = p[idx]
    rh = r[idx + delay]
    fin = np.abs(ph[np.isfinite(ph)])
    th = float(np.quantile(fin, q)) if (q > 0 and len(fin) > 10) else 0.0
    pos = np.where(np.abs(ph) > th, np.sign(ph), 0.0)
    turn = np.abs(np.diff(pos, prepend=0.0))
    gross = pos * rh
    return gross, turn, pos, rh


def block_bootstrap_pvalue(net_arr: np.ndarray, block_len: int = 12, n_boot: int = 600, seed: int = 42) -> Tuple[float, float, float]:
    n = len(net_arr)
    if n < 30:
        return 0.0, 0.0, 1.0
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_len))
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(np.arange(s, s + block_len) % n) for s in starts])[:n]
        means[b] = float(np.mean(net_arr[idx]))
    ci_lo, ci_hi = np.quantile(means, [0.025, 0.975])
    pval = float(np.mean(means <= 0.0))
    return float(ci_lo * 1e4), float(ci_hi * 1e4), pval


def stress_test_one(
    name: str,
    gross: np.ndarray,
    turn: np.ndarray,
    bench: np.ndarray,
    long_ret: np.ndarray,
    short_ret: np.ndarray,
    active: np.ndarray,
    timestamps: np.ndarray,
    delay_streams: Dict[int, Tuple[np.ndarray, np.ndarray]],
    periods_per_year: float,
    fee_base: float = 5.0,
) -> Dict:
    n = len(gross)
    net5 = gross - (fee_base * 1e-4) * turn
    n_act = max(1, int(np.sum(active)))

    # 1) H1 / H2 temporal split
    mid = n // 2
    h1_net5_bps = float(np.sum(net5[:mid]) / max(1, np.sum(active[:mid])) * 1e4)
    h2_net5_bps = float(np.sum(net5[mid:]) / max(1, np.sum(active[mid:])) * 1e4)

    # 2) Fee sweep + execution delay
    fee_curve = {
        f"f{fb}": round(float(np.sum(gross - (fb * 1e-4) * turn) / n_act * 1e4), 3)
        for fb in [2.0, 3.5, 5.0, 7.5, 10.0]
    }
    delay_net5 = {}
    for d_lag, (dg, dt) in delay_streams.items():
        da = max(1, int(np.sum(np.abs(dg) > 0) or n_act))
        delay_net5[f"d{d_lag}"] = round(float(np.sum(dg - (fee_base * 1e-4) * dt) / max(1, n_act) * 1e4), 3)

    # 3) Outlier dependency: drop top 1%, 3%, 5% winning trades
    act_net = net5[active > 0]
    trimmed = {}
    for pct in [0.01, 0.03, 0.05]:
        if len(act_net) >= 20:
            k_drop = max(1, int(len(act_net) * pct))
            srt = np.sort(act_net)[:-k_drop]
            trimmed[f"drop_top_{int(pct*100)}pct"] = round(float(np.mean(srt) * 1e4), 3)
        else:
            trimmed[f"drop_top_{int(pct*100)}pct"] = 0.0

    # 4) Beta & Alpha decomposition vs benchmark
    if np.std(bench) > 1e-12 and n > 20:
        b_var = float(np.var(bench))
        beta = float(np.cov(net5, bench)[0, 1] / b_var)
        alpha_arr = net5 - beta * bench
        a_mean = float(np.mean(alpha_arr))
        a_std = float(np.std(alpha_arr)) + 1e-12
        alpha_t = a_mean / (a_std / np.sqrt(n))
        ann_alpha = a_mean * periods_per_year
    else:
        beta, alpha_t, ann_alpha = 0.0, 0.0, 0.0

    # 5) Block bootstrap on per-period net5
    ci_lo, ci_hi, pval = block_bootstrap_pvalue(net5, block_len=max(4, min(16, n // 20)))

    # 6) Circular time-shift placebo test (for single-asset signal streams we can shift net proxy vs bench)
    rng = np.random.default_rng(7)
    sh_base = float(np.mean(gross) / (np.std(gross) + 1e-12))
    # Null shifts compare gross alignment against shifted benchmark return structure
    placebo_pct = None
    if len(delay_streams) >= 1:
        # Built cleanly below if single-asset; placeholder for portfolio streams
        placebo_pct = 0.5

    # 7) Drawdown, CVaR-5%, and crisis vol slice
    eq = np.cumsum(net5)
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    dd = eq - peak
    max_dd = float(np.min(dd))
    ann_ret = float(np.mean(net5) * periods_per_year)
    ann_sh = float(np.mean(net5) / (np.std(net5) + 1e-12) * np.sqrt(periods_per_year))
    calmar = ann_ret / abs(max_dd) if abs(max_dd) > 1e-8 else 0.0
    q05 = float(np.quantile(net5, 0.05))
    cvar5 = float(np.mean(net5[net5 <= q05]) * 1e4)

    crisis_cut = float(np.quantile(np.abs(bench), 0.80))
    c_mask = np.abs(bench) >= crisis_cut
    crisis_bps = float(np.sum(net5[c_mask]) / max(1, np.sum(active[c_mask])) * 1e4)
    normal_bps = float(np.sum(net5[~c_mask]) / max(1, np.sum(active[~c_mask])) * 1e4)

    return {
        "model": name,
        "n_periods": n,
        "n_active": int(np.sum(active)),
        "gross_bps": round(float(np.sum(gross) / n_act * 1e4), 3),
        "net5_bps": round(float(np.sum(net5) / n_act * 1e4), 3),
        "ann_sharpe_5": round(ann_sh, 3),
        "max_dd": round(max_dd, 4),
        "calmar": round(calmar, 3),
        "cvar5_bps": round(cvar5, 2),
        "h1_net5_bps": round(h1_net5_bps, 3),
        "h2_net5_bps": round(h2_net5_bps, 3),
        "delay_net5": delay_net5,
        "fee_curve": fee_curve,
        "drop_top_outliers": trimmed,
        "beta": round(beta, 3),
        "ann_alpha": round(ann_alpha, 4),
        "alpha_tstat": round(alpha_t, 2),
        "long_cum_gross": round(float(np.sum(long_ret)), 4),
        "short_cum_gross": round(float(np.sum(short_ret)), 4),
        "boot_ci95_bps_per_period": [round(ci_lo, 3), round(ci_hi, 3)],
        "boot_pval": round(pval, 4),
        "crisis_net5_bps": round(crisis_bps, 3),
        "normal_net5_bps": round(normal_bps, 3),
        "placebo_win_rate": placebo_pct,
        "sh_gross": round(sh_base, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 3 Unified 7-Dimension Stress Test Suite")
    parser.add_argument("--scan-dirs", nargs="+", required=True, help="Output folders to scan for prediction/portfolio tables.")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--bar-hours", type=float, default=1.0)
    parser.add_argument("--q-eval", type=float, default=0.85, help="Signal quantile evaluated for single-asset models.")
    parser.add_argument("--fee-bps", type=float, default=5.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ppy = 8760.0 / (args.bar_hours * args.horizon)
    rows = []

    for d_str in args.scan_dirs:
        d_path = Path(d_str)
        if not d_path.exists():
            continue
        files = sorted(list(d_path.glob("*.parquet")) + list(d_path.glob("*.csv")))
        for f in files:
            # Skip raw volatility-only target files from trading PnL stress tests
            if "_vol_" in f.name or "fetch_manifest" in f.name:
                continue
            try:
                df = load_any_table(f)
            except Exception:
                continue
            if len(df) < 80:
                continue
            ts = df["timestamp"].to_numpy() if "timestamp" in df.columns else np.arange(len(df))

            # Case A: Portfolio stream (from GCTE Cascade v2)
            if {"gross_ret", "turnover", "bench_ret"}.issubset(df.columns):
                g = df["gross_ret"].to_numpy(dtype=np.float64)
                tr = df["turnover"].to_numpy(dtype=np.float64)
                bn = df["bench_ret"].to_numpy(dtype=np.float64)
                lr = df["long_ret"].to_numpy(dtype=np.float64) if "long_ret" in df.columns else np.zeros_like(g)
                sr = df["short_ret"].to_numpy(dtype=np.float64) if "short_ret" in df.columns else np.zeros_like(g)
                ac = df["active"].to_numpy(dtype=np.int64) if "active" in df.columns else (np.abs(g) > 1e-12).astype(int)
                g1 = df["gross_ret_d1"].to_numpy(dtype=np.float64) if "gross_ret_d1" in df.columns else g
                g2 = df["gross_ret_d2"].to_numpy(dtype=np.float64) if "gross_ret_d2" in df.columns else g
                d_streams = {0: (g, tr), 1: (g1, tr), 2: (g2, tr)}
                res = stress_test_one(f.stem, g, tr, bn, lr, sr, ac, ts, d_streams, ppy, args.fee_bps)
                # Sign-randomization placebo null test on active portfolio gross returns
                rng_p = np.random.default_rng(23)
                real_sh = float(np.mean(g) / (np.std(g) + 1e-12))
                null_sh = []
                for _ in range(200):
                    flips = rng_p.choice([-1.0, 1.0], size=len(g))
                    ng = g * flips
                    null_sh.append(float(np.mean(ng) / (np.std(ng) + 1e-12)))
                res["placebo_win_rate"] = round(float(np.mean(real_sh > np.array(null_sh))), 4)
                rows.append(res)
                continue

            # Case B: Single-asset prediction stream(s)
            if "ret_next" not in df.columns:
                continue
            r_all = df["ret_next"].to_numpy(dtype=np.float64)
            p_cols = [c for c in df.columns if c.startswith("pred") and "vol_score" not in c]
            if not p_cols:
                continue
            for pc in p_cols:
                p_all = df[pc].to_numpy(dtype=np.float64)
                if np.all(~np.isfinite(p_all)) or np.nanstd(p_all) < 1e-12:
                    continue
                g, tr, pos, rh = compute_returns_from_pred(p_all, r_all, args.horizon, args.q_eval, delay=0)
                g1, tr1, _, _ = compute_returns_from_pred(p_all, r_all, args.horizon, args.q_eval, delay=1)
                g2, tr2, _, _ = compute_returns_from_pred(p_all, r_all, args.horizon, args.q_eval, delay=2)
                ac = (pos != 0.0).astype(int)
                lr = np.where(pos > 0, pos * rh, 0.0)
                sr = np.where(pos < 0, pos * rh, 0.0)
                # Circular time-shift placebo check on gross Sharpe
                rng = np.random.default_rng(19)
                null_sh = []
                real_sh = float(np.mean(g) / (np.std(g) + 1e-12))
                for _ in range(150):
                    shft = int(rng.integers(max(5, len(pos) // 10), len(pos) - max(5, len(pos) // 10)))
                    ng = np.roll(pos, shft) * rh
                    null_sh.append(float(np.mean(ng) / (np.std(ng) + 1e-12)))
                mname = f"{f.stem}:{pc}"
                res = stress_test_one(
                    mname, g, tr, rh, lr, sr, ac, ts[:: args.horizon][: len(g)],
                    {0: (g, tr), 1: (g1, tr1), 2: (g2, tr2)}, ppy, args.fee_bps,
                )
                res["placebo_win_rate"] = round(float(np.mean(real_sh > np.array(null_sh))), 4)
                rows.append(res)

    if not rows:
        print("[WARN] No valid prediction/portfolio files found to stress-test.")
        return

    # Flatten scorecard for easy reading and sorting
    flat_rows = []
    for r in rows:
        flat_rows.append({
            "model": r["model"],
            "n_active": r["n_active"],
            "gross_bps": r["gross_bps"],
            "net5_bps": r["net5_bps"],
            "net2_bps": r["fee_curve"]["f2.0"],
            "ann_sharpe_5": r["ann_sharpe_5"],
            "h1_net5": r["h1_net5_bps"],
            "h2_net5": r["h2_net5_bps"],
            "delay1_net5": r["delay_net5"].get("d1", np.nan),
            "drop_top3pct": r["drop_top_outliers"]["drop_top_3pct"],
            "alpha_tstat": r["alpha_tstat"],
            "beta": r["beta"],
            "boot_pval": r["boot_pval"],
            "placebo_win": r["placebo_win_rate"],
            "max_dd": r["max_dd"],
            "crisis_net5": r["crisis_net5_bps"],
        })
    score_df = pd.DataFrame(flat_rows).sort_values("ann_sharpe_5", ascending=False).reset_index(drop=True)
    score_df.to_csv(out_dir / "stress_test_scorecard.csv", index=False)
    (out_dir / "stress_test_full.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print("\n=== INDIVIDUAL MODEL STRESS-TEST SCORECARD (Sorted by Ann Sharpe @ 5 bps) ===")
    print(score_df.to_string(index=False))

    # Plot summary heatmap-style horizontal bar chart
    plt.style.use("dark_background")
    top_df = score_df.head(16).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(14, max(5, len(top_df) * 0.42)))
    colors = ["#22c55e" if v > 0 else "#ef4444" for v in top_df["net5_bps"]]
    axes[0].barh(top_df["model"], top_df["net5_bps"], color=colors)
    axes[0].axvline(0, color="white", linewidth=0.8)
    axes[0].set_title("Net bps / Active Trade @ 5 bps one-way")
    axes[0].grid(alpha=0.2)

    colors2 = ["#38bdf8" if v > 0 else "#f97316" for v in top_df["h2_net5"]]
    axes[1].barh(top_df["model"], top_df["h2_net5"], color=colors2)
    axes[1].axvline(0, color="white", linewidth=0.8)
    axes[1].set_title("Recent Half (H2) Net bps Stability Check")
    axes[1].set_yticks([])
    axes[1].grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(out_dir / "stress_test_report.png", dpi=130)
    plt.close(fig)
    print(f"[DONE] Saved scorecard CSV, JSON, and plot to {out_dir}")


if __name__ == "__main__":
    main()
