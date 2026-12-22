"""
Wave 7 Step 4: Dual-Sealed Tranche-Smoothed Pure-Alpha Portfolio Auditor
========================================================================
Completes Wave 7 verification with full portfolio-level statistical significance:
  1) Individual Locked-Test Pure-Alpha 8-Dimension Scorecard (Phase-0 + Tranche-Smoothed)
  2) Dual-Sealed 15-Coin Zero-Re-Evolution Transfer Audit (TRAIN5 vs UNSEEN10)
  3) 15-COIN EQUAL-WEIGHT TIME-SERIES PURE-ALPHA PORTFOLIO (Tranche-Smoothed, 5 bps & 2 bps):
     Computes portfolio-level OLS Alpha t-stat, Beta, Block Bootstrap p-value, and MaxDD!
  4) UNSEEN10-ONLY EQUAL-WEIGHT TIME-SERIES PURE-ALPHA PORTFOLIO:
     Strictly dual-sealed (10 unseen coins x final 30% unseen time) significance test!
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from cortical_evodevo_lib import (
    CorticalGenome,
    develop_and_run_cortical_brain,
    eval_single_phase_gp_alpha,
    eval_tranche_smoothed_alpha,
    load_modality_split_features,
    make_synthetic_cortical_world,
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


def audit_stream(name: str, p_all: np.ndarray, r_all: np.ndarray, horizon: int, gp_rate: float, fee_bps: float) -> dict:
    tr = eval_tranche_smoothed_alpha(p_all, r_all, horizon=horizon, gp_rate=gp_rate, fee_bps=fee_bps, n_tranches=4)
    p0 = eval_single_phase_gp_alpha(p_all, r_all, horizon=horizon, gp_rate=gp_rate, fee_bps=fee_bps, phase_offset=0)
    a0, g0, pos0, rh0 = p0["alpha_arr"], p0["gross_arr"], p0["pos_arr"], p0["rh_arr"]

    pval = block_boot_pval(a0, block_len=max(4, min(12, len(a0) // 15)))
    mid = len(a0) // 2
    act0 = np.abs(pos0) > 0.05
    h1_a = float(np.sum(a0[:mid]) / max(1.0, float(np.sum(np.abs(pos0[:mid])))) * 1e4)
    h2_a = float(np.sum(a0[mid:]) / max(1.0, float(np.sum(np.abs(pos0[mid:])))) * 1e4)

    # +1 bar latency check on phase-0
    idx_d1 = np.arange(0, len(p_all) - 1, horizon)
    d1_ev = eval_single_phase_gp_alpha(p_all[:-1], r_all[1:], horizon=horizon, gp_rate=gp_rate, fee_bps=fee_bps, phase_offset=0)

    # Placebo on gross Sharpe
    rng = np.random.default_rng(19)
    rsh = float(np.mean(g0) / (np.std(g0) + 1e-12))
    nsh = []
    if len(pos0) > 20:
        lo_s = max(3, len(pos0) // 10)
        for _ in range(150):
            shf = int(rng.integers(lo_s, len(pos0) - lo_s))
            ng = np.roll(pos0, shf) * rh0
            nsh.append(float(np.mean(ng) / (np.std(ng) + 1e-12)))
    plc = float(np.mean(rsh > np.array(nsh))) if nsh else 0.5

    return {
        "model": name,
        "h": horizon,
        "n_act": p0["n_active"],
        "tr_net5": tr["avg_ph_net5_bps"],
        "tr_alpha5": tr["avg_ph_alpha5_bps"],
        "min_a5": tr["min_ph_alpha5_bps"],
        "tr_ann_ash": tr["tranche_ann_ash"],
        "tr_a_t": tr["tranche_alpha_t"],
        "tr_net2": tr["avg_ph_net2_bps"],
        "h1_a5": round(h1_a, 2),
        "h2_a5": round(h2_a, 2),
        "d1_n5": d1_ev["net5_bps"],
        "drop3_a5": p0["trim3_alpha_bps"],
        "beta": tr["tranche_beta"],
        "p_alpha": round(pval, 4),
        "placebo": round(plc, 4),
        "max_dd": tr["max_dd"],
    }


def summarize_portfolio(label: str, net5_dict: dict, net2_dict: dict, bench_dict: dict, horizon: int) -> None:
    if not net5_dict:
        return
    df5 = pd.DataFrame(net5_dict).dropna(how="all").fillna(0.0)
    df2 = pd.DataFrame(net2_dict).reindex(df5.index).fillna(0.0)
    dfb = pd.DataFrame(bench_dict).reindex(df5.index).fillna(0.0)

    p5 = df5.mean(axis=1).to_numpy(dtype=np.float64)
    p2 = df2.mean(axis=1).to_numpy(dtype=np.float64)
    bm = dfb.mean(axis=1).to_numpy(dtype=np.float64)

    beta = float(np.cov(p5, bm)[0, 1] / (np.var(bm) + 1e-12)) if len(p5) > 20 else 0.0
    a5 = p5 - beta * bm
    a2 = p2 - beta * bm

    ppy = 8760.0 / float(horizon)
    ann_sh5 = float(np.mean(p5) / (np.std(p5) + 1e-12) * np.sqrt(ppy))
    ann_ash5 = float(np.mean(a5) / (np.std(a5) + 1e-12) * np.sqrt(ppy))
    ann_ash2 = float(np.mean(a2) / (np.std(a2) + 1e-12) * np.sqrt(ppy))
    alpha_t5 = float(np.mean(a5) / ((np.std(a5) + 1e-12) / np.sqrt(len(a5))))
    alpha_t2 = float(np.mean(a2) / ((np.std(a2) + 1e-12) / np.sqrt(len(a2))))
    p_a5 = block_boot_pval(a5, block_len=8)
    p_a2 = block_boot_pval(a2, block_len=8)
    eq5 = np.cumsum(p5)
    dd5 = float(np.min(eq5 - np.maximum.accumulate(np.concatenate([[0.0], eq5]))[1:]))

    print(
        f"\n>>> {label} (coins={df5.shape[1]}, periods={len(p5)}, Tranche-Smoothed GP):\n"
        f"    cum_net5={np.sum(p5):+.4f} | cum_net2={np.sum(p2):+.4f} | beta={beta:+.3f} | max_dd={dd5:.4f}\n"
        f"    @5bps Taker: ann_sh={ann_sh5:+.3f} | ann_alpha_sh={ann_ash5:+.3f} | alpha_t={alpha_t5:+.2f} | boot_p={p_a5:.4f}\n"
        f"    @2bps Maker: ann_alpha_sh={ann_ash2:+.3f} | alpha_t={alpha_t2:+.2f} | boot_p={p_a2:.4f}"
    )


def run_dual_sealed_transfer_portfolio(
    bundle_path: Path,
    data_dir: Path,
    ext_dir: Path,
    out_dir: Path,
    test_bars: int,
    fee_bps: float,
) -> None:
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    horizon = int(bundle["horizon"])
    mode = bundle["mode"]
    use_pos = bool(bundle["use_positioning"])
    train_syms = set(bundle["train_symbols"])
    genomes = [CorticalGenome.from_dict(g) for g in bundle["genomes"]]
    weights = np.array(bundle["precision_weights"], dtype=np.float64); weights /= np.sum(weights)
    gp_rate = float(bundle.get("mean_gp_rate", 0.65))

    if mode == "synthetic":
        syn = make_synthetic_cortical_world(n_bars=3400, n_coins=6, seed=909)
        items = [(k, Xp, Xz, r, ts) for k, (Xp, Xz, r, ts) in syn.items()]
        eval_len = 1000
    else:
        items = []
        eval_len = test_bars
        for sym in ALL_15_SYMBOLS:
            pq = data_dir / f"{sym}_1h.parquet"
            if not pq.exists():
                continue
            Xp, Xz, r, ts = load_modality_split_features(data_dir, ext_dir, sym, "1h", horizon, use_positioning=use_pos)
            if len(Xp) < eval_len + 2500:
                continue
            items.append((sym, Xp, Xz, r, ts))

    if not items:
        return

    print(f"\n=== DUAL-SEALED 15-COIN TRANSFER AUDIT ({bundle['tag']}, M={len(genomes)}, Gate={bundle['gate_mode']}, gp={gp_rate:.2f}) ===")
    rows = []
    all_n5, all_n2, all_bm = {}, {}, {}
    un_n5, un_n2, un_bm = {}, {}, {}

    k_tr = min(4, max(1, horizon))
    offsets = sorted(set([int(round(j * horizon / k_tr)) % horizon for j in range(k_tr)]))

    for sym, Xp, Xz, r, ts in items:
        seg_start = max(0, len(Xp) - (eval_len + 6000))
        Xps, Xzs, rs, tss = Xp[seg_start:], Xz[seg_start:], r[seg_start:], ts[seg_start:]
        ev_start = len(Xps) - eval_len

        m_ps = []
        for g in genomes:
            pf, _ = develop_and_run_cortical_brain(g, Xps, Xzs, rs, horizon=horizon)
            sd = float(np.std(pf[:ev_start])) + 1e-6
            m_ps.append(np.clip(pf / sd, -3.0, 3.0))
        p_ens = np.column_stack(m_ps) @ weights

        grp = "TRAIN5" if sym in train_syms else "UNSEEN10"
        row = audit_stream(f"{sym}({grp})", p_ens[ev_start:], rs[ev_start:], horizon, gp_rate, fee_bps)
        row["group"] = grp
        rows.append(row)

        # Build tranche-averaged portfolio return series for this coin
        res_tr = [eval_single_phase_gp_alpha(p_ens[ev_start:], rs[ev_start:], horizon, gp_rate, fee_bps, phase_offset=o) for o in offsets]
        mlen = min(len(x["net5_arr"]) for x in res_tr)
        c_n5 = np.mean([x["net5_arr"][:mlen] for x in res_tr], axis=0)
        c_n2 = np.mean([x["net2_arr"][:mlen] for x in res_tr], axis=0)
        c_bm = np.mean([x["rh_arr"][:mlen] for x in res_tr], axis=0)
        idx_t = pd.to_datetime(tss[ev_start : ev_start + mlen * horizon : horizon], utc=True) if mode == "market" else np.arange(mlen)

        all_n5[sym] = pd.Series(c_n5, index=idx_t[:mlen])
        all_n2[sym] = pd.Series(c_n2, index=idx_t[:mlen])
        all_bm[sym] = pd.Series(c_bm, index=idx_t[:mlen])
        if grp == "UNSEEN10":
            un_n5[sym] = all_n5[sym]
            un_n2[sym] = all_n2[sym]
            un_bm[sym] = all_bm[sym]

    cdf = pd.DataFrame(rows).sort_values("tr_ann_ash", ascending=False)
    print(cdf.drop(columns=["group"]).to_string(index=False))
    cdf.to_csv(out_dir / "wave7_transfer_15coin_scorecard.csv", index=False)

    for grp in ["TRAIN5", "UNSEEN10"]:
        sub = cdf[cdf["group"] == grp]
        if len(sub) > 0:
            print(
                f"  >> [{grp:8s}] coins={len(sub):2d} | mean_tr_alpha5={sub['tr_alpha5'].mean():+6.2f}bps "
                f"| mean_tr_net2={sub['tr_net2'].mean():+6.2f}bps | mean_beta={sub['beta'].mean():+.3f} | mean_a_t={sub['tr_a_t'].mean():+.2f}"
            )

    summarize_portfolio("ALL-COINS EQUAL-WEIGHT TIME-SERIES PURE-ALPHA PORTFOLIO", all_n5, all_n2, all_bm, horizon)
    summarize_portfolio("UNSEEN10-ONLY DUAL-SEALED TIME-SERIES PURE-ALPHA PORTFOLIO", un_n5, un_n2, un_bm, horizon)


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 7 Dual-Sealed Tranche Portfolio Auditor")
    parser.add_argument("--scan-dirs", nargs="+", required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--default-horizon", type=int, default=12)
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
            if "scorecard" in f.name:
                continue
            try:
                df = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
            except Exception:
                continue
            if "ret_next" not in df.columns or len(df) < 60:
                continue
            h = detect_horizon(f.name, args.default_horizon)
            gp = float(df["gp_rate"].iloc[0]) if "gp_rate" in df.columns else 0.70
            r_all = df["ret_next"].to_numpy(dtype=np.float64)
            for pc in [c for c in df.columns if c.startswith("pred")]:
                p_all = df[pc].to_numpy(dtype=np.float64)
                if np.nanstd(p_all) < 1e-12:
                    continue
                rows.append(audit_stream(f"{f.stem}:{pc}", p_all, r_all, h, gp, args.fee_bps))

    if rows:
        sdf = pd.DataFrame(rows).sort_values("tr_ann_ash", ascending=False).reset_index(drop=True)
        sdf.to_csv(out_dir / "wave7_tranche_alpha_scorecard.csv", index=False)
        print(f"\n=== WAVE 7 TRANCHE-SMOOTHED PURE-ALPHA SCORECARD (fee={args.fee_bps} bps) ===")
        print(sdf.to_string(index=False))

    if args.bundle_path and Path(args.bundle_path).exists():
        run_dual_sealed_transfer_portfolio(
            Path(args.bundle_path), Path(args.data_dir), Path(args.ext_dir),
            out_dir, args.transfer_test_bars, args.fee_bps,
        )


if __name__ == "__main__":
    main()
