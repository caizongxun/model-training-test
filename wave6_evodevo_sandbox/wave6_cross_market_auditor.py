"""
Wave 6 Step 3: Dual-Sealed Pure-Alpha Stress Auditor + 15-Coin Dollar-Neutral Portfolio
======================================================================================
Executes the strictest anti-illusion audit across our entire research program:
  1) 8-Dimension Pure-Alpha Stress Scorecard on Locked Holdout Test (h-phase clock
     audit, OLS pure Alpha t-stat, Beta audit, H1/H2, +1 bar delay, drop top-3%
     outliers, block bootstrap p-value, circular time-shift placebo)
  2) Dual-Sealed 15-Coin Zero-Re-Evolution Transfer Audit: separates performance on
     the 5 evolution coins vs the 10 COMPLETELY UNSEEN altcoins!
  3) 15-Coin STRICT CROSS-SECTIONAL DOLLAR-NEUTRAL PORTFOLIO (Long Top-K, Short Bottom-K):
     At every h-hour rebalance, net market Beta is structurally pinned to 0.000!
     Tests whether evolved developmental brains genuinely rank cross-sectional winners
     over losers after 5 bps Taker AND 2 bps Maker friction.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from evodevo_brain_lib import (
    EvoDevoGenome,
    develop_and_run_brain,
    load_market_features,
    make_synthetic_sandbox_world,
)

ALL_15_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT",
    "DOTUSDT", "UNIUSDT", "NEARUSDT", "ARBUSDT", "OPUSDT",
]


def detect_horizon(fname: str, default_h: int) -> int:
    m = re.search(r"_h(\d+)", fname)
    return int(m.group(1)) if m else default_h


def block_boot_pval(arr: np.ndarray, block_len: int = 8, n_boot: int = 600, seed: int = 42) -> float:
    n = len(arr)
    if n < 25:
        return 1.0
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block_len))
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, n, size=nb)
        idx = np.concatenate([(np.arange(s, s + block_len) % n) for s in starts])[:n]
        means[b] = float(np.mean(arr[idx]))
    return float(np.mean(means <= 0.0))


def audit_stream(name: str, p_all: np.ndarray, r_all: np.ndarray, horizon: int, fee_bps: float) -> dict:
    mask = np.isfinite(p_all) & np.isfinite(r_all)
    p, r = p_all[mask], r_all[mask]
    ppy = 8760.0 / float(horizon)

    ph_net5, ph_alpha5, ph_ash = [], [], []
    for off in range(horizon):
        idx = np.arange(off, len(p), horizon)
        ph, rh = p[idx], r[idx]
        pos = np.where(np.abs(ph) > 0.0, np.sign(ph), 0.0)
        turn = np.abs(np.diff(pos, prepend=0.0))
        net5 = pos * rh - (fee_bps * 1e-4) * turn
        beta = float(np.cov(net5, rh)[0, 1] / np.var(rh)) if (np.std(rh) > 1e-12 and len(rh) > 15) else 0.0
        a5 = net5 - beta * rh
        na = max(1, int(np.sum(pos != 0.0)))
        ph_net5.append(float(np.sum(net5) / na * 1e4))
        ph_alpha5.append(float(np.sum(a5) / na * 1e4))
        ph_ash.append(float(np.mean(a5) / (np.std(a5) + 1e-12) * np.sqrt(ppy)))

    idx0 = np.arange(0, len(p), horizon)
    ph0, rh0 = p[idx0], r[idx0]
    pos0 = np.where(np.abs(ph0) > 0.0, np.sign(ph0), 0.0)
    turn0 = np.abs(np.diff(pos0, prepend=0.0))
    gross0 = pos0 * rh0
    net5_0 = gross0 - (fee_bps * 1e-4) * turn0
    net2_0 = gross0 - (2.0 * 1e-4) * turn0
    act0 = pos0 != 0.0
    na0 = max(1, int(np.sum(act0)))

    beta0 = float(np.cov(net5_0, rh0)[0, 1] / np.var(rh0)) if (np.std(rh0) > 1e-12 and len(rh0) > 15) else 0.0
    alpha0 = net5_0 - beta0 * rh0
    alpha_t = float(np.mean(alpha0) / ((np.std(alpha0) + 1e-12) / np.sqrt(len(alpha0))))
    pval_alpha = block_boot_pval(alpha0, block_len=max(4, min(12, len(alpha0) // 15)))

    mid = len(alpha0) // 2
    h1_a = float(np.sum(alpha0[:mid]) / max(1, int(np.sum(act0[:mid]))) * 1e4)
    h2_a = float(np.sum(alpha0[mid:]) / max(1, int(np.sum(act0[mid:]))) * 1e4)

    # +1 bar latency
    idx_d1 = np.arange(0, len(p) - 1, horizon)
    pd1 = np.where(np.abs(p[idx_d1]) > 0.0, np.sign(p[idx_d1]), 0.0)
    td1 = np.abs(np.diff(pd1, prepend=0.0))
    n5_d1 = pd1 * r[idx_d1 + 1] - (fee_bps * 1e-4) * td1
    d1_bps = float(np.sum(n5_d1) / max(1, int(np.sum(pd1 != 0.0))) * 1e4)

    act_a = alpha0[act0]
    drop3 = float(np.mean(np.sort(act_a)[:-max(1, int(len(act_a) * 0.03))]) * 1e4) if len(act_a) >= 20 else 0.0

    # Placebo on gross Sharpe
    rng = np.random.default_rng(19)
    rsh = float(np.mean(gross0) / (np.std(gross0) + 1e-12))
    nsh = []
    if len(pos0) > 20:
        lo_s = max(3, len(pos0) // 10)
        for _ in range(150):
            shf = int(rng.integers(lo_s, len(pos0) - lo_s))
            ng = np.roll(pos0, shf) * rh0
            nsh.append(float(np.mean(ng) / (np.std(ng) + 1e-12)))
    placebo = float(np.mean(rsh > np.array(nsh))) if nsh else 0.5

    eq = np.cumsum(alpha0)
    max_dd = float(np.min(eq - np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]))

    return {
        "model": name,
        "h": horizon,
        "n_act": int(np.sum(act0)),
        "ph_net5": round(float(np.mean(ph_net5)), 3),
        "ph_alpha5": round(float(np.mean(ph_alpha5)), 3),
        "ph_min_a5": round(float(np.min(ph_alpha5)), 3),
        "ph_pos": round(float(np.mean(np.array(ph_alpha5) > 0.0)), 3),
        "ann_a_sh": round(float(np.mean(ph_ash)), 3),
        "net2_p0": round(float(np.sum(net2_0) / na0 * 1e4), 3),
        "h1_a5": round(h1_a, 3),
        "h2_a5": round(h2_a, 3),
        "d1_net5": round(d1_bps, 3),
        "drop3_a5": round(drop3, 3),
        "beta": round(beta0, 3),
        "alpha_t": round(alpha_t, 2),
        "p_alpha": round(pval_alpha, 4),
        "placebo": round(placebo, 4),
        "max_dd": round(max_dd, 4),
    }


def run_cross_market_and_cs_neutral_audit(
    bundle_path: Path,
    data_dir: Path,
    ext_dir: Path,
    out_dir: Path,
    test_bars: int,
    top_k: int,
    fee_bps: float,
) -> None:
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    horizon = int(bundle["horizon"])
    mode = bundle["mode"]
    use_pos = bool(bundle["use_positioning"])
    train_syms = set(bundle["train_symbols"])
    genomes = [EvoDevoGenome.from_dict(g) for g in bundle["genomes"]]
    weights = np.array(bundle["alpha_weights"], dtype=np.float64)
    weights /= np.sum(weights)

    if mode == "synthetic":
        syn = make_synthetic_sandbox_world(n_bars=3600, n_coins=6, seed=999)
        symbols_iter = [(k, X, r, ts) for k, (X, r, ts, _) in syn.items()]
        eval_len = 1000
    else:
        symbols_iter = []
        eval_len = test_bars
        for sym in ALL_15_SYMBOLS:
            pq = data_dir / f"{sym}_1h.parquet"
            if not pq.exists():
                continue
            X, r, ts, _, _ = load_market_features(data_dir, ext_dir, sym, "1h", horizon, use_positioning=use_pos)
            if len(X) < eval_len + 2500:
                continue
            symbols_iter.append((sym, X, r, ts))

    if not symbols_iter:
        print("[SKIP] No datasets for cross-market transfer audit.")
        return

    print(f"\n=== DUAL-SEALED CROSS-MARKET TRANSFER AUDIT ({bundle['tag']}, M={len(genomes)}, h={horizon}) ===")
    coin_rows = []
    sig_panel = {}
    ret_panel = {}

    for sym, X, r, ts in symbols_iter:
        # Causal infant+adolescence warmup on past 6000 bars, evaluate ONLY on final eval_len bars
        seg_start = max(0, len(X) - (eval_len + 6000))
        Xs, rs, tss = X[seg_start:], r[seg_start:], ts[seg_start:]
        ev_start = len(Xs) - eval_len

        m_preds = []
        for g in genomes:
            pf, _ = develop_and_run_brain(g, Xs, rs, horizon=horizon)
            sd = float(np.std(pf[:ev_start])) + 1e-6
            m_preds.append(np.clip(pf / sd, -3.0, 3.0))
        p_ens = np.column_stack(m_preds) @ weights

        tag_group = "TRAIN5" if sym in train_syms else "UNSEEN10"
        row = audit_stream(f"{sym}({tag_group})", p_ens[ev_start:], rs[ev_start:], horizon, fee_bps)
        row["group"] = tag_group
        coin_rows.append(row)

        idx_t = pd.to_datetime(tss[ev_start:], utc=True) if mode == "market" else tss[ev_start:]
        sig_panel[sym] = pd.Series(p_ens[ev_start:], index=idx_t)
        ret_panel[sym] = pd.Series(rs[ev_start:], index=idx_t)

    cdf = pd.DataFrame(coin_rows).sort_values("ann_a_sh", ascending=False)
    print(cdf.drop(columns=["group"]).to_string(index=False))
    cdf.to_csv(out_dir / "wave6_transfer_15coin_scorecard.csv", index=False)

    for grp in ["TRAIN5", "UNSEEN10"]:
        sub = cdf[cdf["group"] == grp]
        if len(sub) > 0:
            print(
                f"  >> [{grp:8s}] coins={len(sub):2d} | mean_alpha5={sub['ph_alpha5'].mean():+6.2f}bps "
                f"| mean_net5={sub['ph_net5'].mean():+6.2f}bps | mean_beta={sub['beta'].mean():+.3f} "
                f"| mean_alpha_t={sub['alpha_t'].mean():+.2f}"
            )

    # STRICT CROSS-SECTIONAL DOLLAR-NEUTRAL PORTFOLIO (Long Top-K, Short Bottom-K across ALL coins)
    S_df = pd.DataFrame(sig_panel).dropna()
    R_df = pd.DataFrame(ret_panel).reindex(S_df.index).dropna()
    S_df = S_df.reindex(R_df.index)
    if S_df.shape[1] >= 4 and len(S_df) >= 40:
        S_mat = S_df.to_numpy(dtype=np.float64)
        R_mat = R_df.to_numpy(dtype=np.float64)
        N_c = S_mat.shape[1]
        k_use = min(top_k, N_c // 2)
        ppy = 8760.0 / float(horizon)

        cs_phase_net5, cs_phase_net2, cs_phase_sh5, cs_phase_sh2 = [], [], [], []
        p0_net5, p0_ew = None, None
        for off in range(horizon):
            idx = np.arange(off, len(S_mat), horizon)
            Sh, Rh = S_mat[idx], R_mat[idx]
            W = np.zeros_like(Sh)
            for j in range(len(idx)):
                order = np.argsort(Sh[j])
                # Short bottom-k (total -0.5), Long top-k (total +0.5) => STRICT ZERO NET EXPOSURE!
                W[j, order[:k_use]] = -0.5 / k_use
                W[j, order[-k_use:]] = +0.5 / k_use
            turn = np.sum(np.abs(np.diff(W, axis=0, prepend=0.0)), axis=1)
            gross = np.sum(W * Rh, axis=1)
            net5 = gross - (fee_bps * 1e-4) * turn
            net2 = gross - (2.0 * 1e-4) * turn
            cs_phase_net5.append(float(np.mean(net5) * 1e4))
            cs_phase_net2.append(float(np.mean(net2) * 1e4))
            cs_phase_sh5.append(float(np.mean(net5) / (np.std(net5) + 1e-12) * np.sqrt(ppy)))
            cs_phase_sh2.append(float(np.mean(net2) / (np.std(net2) + 1e-12) * np.sqrt(ppy)))
            if off == 0:
                p0_net5 = net5
                p0_ew = np.mean(Rh, axis=1)

        beta_cs = float(np.cov(p0_net5, p0_ew)[0, 1] / (np.var(p0_ew) + 1e-12))
        t_cs = float(np.mean(p0_net5) / ((np.std(p0_net5) + 1e-12) / np.sqrt(len(p0_net5))))
        p_cs = block_boot_pval(p0_net5, block_len=8)
        eq_cs = np.cumsum(p0_net5)
        dd_cs = float(np.min(eq_cs - np.maximum.accumulate(np.concatenate([[0.0], eq_cs]))[1:]))

        print(
            f"\n>>> STRICT {N_c}-COIN CROSS-SECTIONAL DOLLAR-NEUTRAL PORTFOLIO (Long Top-{k_use} / Short Bot-{k_use}):\n"
            f"    beta={beta_cs:+.3f} | all-phase mean_net5={np.mean(cs_phase_net5):+6.2f}bps (min={np.min(cs_phase_net5):+6.2f}) "
            f"| mean_net2={np.mean(cs_phase_net2):+6.2f}bps\n"
            f"    all-phase ann_sharpe@5bps={np.mean(cs_phase_sh5):+.3f} | ann_sharpe@2bps={np.mean(cs_phase_sh2):+.3f} "
            f"| p0_tstat={t_cs:+.2f} | boot_p={p_cs:.4f} | max_dd={dd_cs:.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 6 Pure-Alpha Stress & 15-Coin Neutral Auditor")
    parser.add_argument("--scan-dirs", nargs="+", required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--default-horizon", type=int, default=12)
    parser.add_argument("--fee-bps", type=float, default=5.0)
    parser.add_argument("--bundle-path", type=str, default="")
    parser.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um")
    parser.add_argument("--ext-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_ext")
    parser.add_argument("--transfer-test-bars", type=int, default=7800)
    parser.add_argument("--cs-top-k", type=int, default=3)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for ds in args.scan_dirs:
        dp = Path(ds)
        if not dp.exists():
            continue
        for f in sorted(list(dp.glob("*.parquet")) + list(dp.glob("*.csv"))):
            if "scorecard" in f.name:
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
                rows.append(audit_stream(f"{f.stem}:{pc}", p_all, r_all, h, args.fee_bps))

    if rows:
        sdf = pd.DataFrame(rows).sort_values("ann_a_sh", ascending=False).reset_index(drop=True)
        sdf.to_csv(out_dir / "wave6_pure_alpha_scorecard.csv", index=False)
        print(f"\n=== WAVE 6 PURE-ALPHA 8-DIMENSION STRESS SCORECARD (fee={args.fee_bps} bps) ===")
        print(sdf.to_string(index=False))

    if args.bundle_path and Path(args.bundle_path).exists():
        run_cross_market_and_cs_neutral_audit(
            Path(args.bundle_path), Path(args.data_dir), Path(args.ext_dir),
            out_dir, args.transfer_test_bars, args.cs_top_k, args.fee_bps,
        )


if __name__ == "__main__":
    main()
