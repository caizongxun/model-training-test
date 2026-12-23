"""
Wave 8 Step 3: Full-History Carry Auditor + 24h UTC Clock Heatmap + Game-Theoretic E-Process Allocator
======================================================================================================
Fixes & Breakthroughs over Wave 7 Auditor:
  1) FULL DEVELOPMENTAL HISTORY FIX: Runs every coin from bar 0 of its aligned 26,000-bar
     history (18,200 bars of full infancy -> pruning -> myelination -> 7,800 bars locked test),
     completely eliminating Wave 7's 6,000-bar truncation handicap!
  2) REAL 8-HOUR FUNDING CARRY ACCOUNTING: Explicitly reports Carry-Inclusive net5 / net2
     vs Price-Only net5_noc so the exact Carry contribution is transparent.
  3) 24-HOUR UTC CLOCK HEATMAP AUDIT: Scans every UTC decision hour (00..23 UTC) across all
     15 coins, then evaluates Funding-Aligned Dual-Tranche execution (00:00 & 01:00 UTC)
     against All-Day 4-Tranche execution!
  4) BREAKTHROUGH GAME-THEORETIC E-PROCESS PORTFOLIO: Compares static Equal-Weight against
     strictly causal E-Process (Test Supermartingale) capital allocation on both ALL-15
     and UNSEEN10-ONLY dual-sealed portfolios!
  5) ZERO-RETRAIN COMPATIBILITY: Works seamlessly on BOTH Wave 8 AND Wave 7 champion bundles!
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from wave8_cortical_lib import (
    CorticalClockGenome,
    develop_and_run_cortical_brain,
    e_process_adaptive_portfolio,
    eval_single_phase_carry_alpha,
    eval_tranche_carry_alpha,
    load_modality_split_with_funding,
    make_synthetic_funding_clock_world,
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


def audit_stream(name: str, p_all: np.ndarray, r_all: np.ndarray, f_all: np.ndarray, horizon: int, gp_rate: float, fee_bps: float) -> dict:
    tr = eval_tranche_carry_alpha(p_all, r_all, f_all, horizon=horizon, gp_rate=gp_rate, fee_bps=fee_bps, n_tranches=4)
    p0 = eval_single_phase_carry_alpha(p_all, r_all, f_all, horizon=horizon, gp_rate=gp_rate, fee_bps=fee_bps, phase_offset=0)
    a0, g0, pos0, rh0 = p0["alpha_arr"], p0["gross_arr"], p0["pos_arr"], p0["rh_arr"]
    pval = block_boot_pval(a0, block_len=max(4, min(12, len(a0) // 15)))
    mid = len(a0) // 2
    h1_a = float(np.sum(a0[:mid]) / max(1.0, float(np.sum(np.abs(pos0[:mid])))) * 1e4)
    h2_a = float(np.sum(a0[mid:]) / max(1.0, float(np.sum(np.abs(pos0[mid:])))) * 1e4)
    d1_ev = eval_single_phase_carry_alpha(p_all[:-1], r_all[1:], f_all[1:], horizon=horizon, gp_rate=gp_rate, fee_bps=fee_bps, phase_offset=0)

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
        "tr_noc5": tr["avg_ph_net5_noc_bps"],
        "tr_cry": tr["avg_ph_carry_bps"],
        "tr_a5": tr["avg_ph_alpha5_bps"],
        "tr_sh": tr["tranche_ann_ash"],
        "tr_at": tr["tranche_alpha_t"],
        "tr_n2": tr["avg_ph_net2_bps"],
        "h1_a5": round(h1_a, 2),
        "h2_a5": round(h2_a, 2),
        "d1_n5": d1_ev["net5_bps"],
        "drop3": p0["trim3_alpha_bps"],
        "beta": tr["tranche_beta"],
        "p_al": round(pval, 4),
        "plc": round(plc, 4),
        "dd": tr["max_dd"],
    }


def report_portfolio_stats(label: str, p5: np.ndarray, p2: np.ndarray, p5_noc: np.ndarray, bm: np.ndarray, horizon: int, n_coins: int) -> None:
    beta = float(np.cov(p5, bm)[0, 1] / (np.var(bm) + 1e-12)) if len(p5) > 20 else 0.0
    a5 = p5 - beta * bm
    a2 = p2 - beta * bm
    a5_noc = p5_noc - beta * bm
    ppy = 8760.0 / float(horizon)

    ann_sh5 = float(np.mean(p5) / (np.std(p5) + 1e-12) * np.sqrt(ppy))
    ann_ash5 = float(np.mean(a5) / (np.std(a5) + 1e-12) * np.sqrt(ppy))
    ann_ash5_noc = float(np.mean(a5_noc) / (np.std(a5_noc) + 1e-12) * np.sqrt(ppy))
    ann_ash2 = float(np.mean(a2) / (np.std(a2) + 1e-12) * np.sqrt(ppy))
    t5 = float(np.mean(a5) / ((np.std(a5) + 1e-12) / np.sqrt(len(a5))))
    t2 = float(np.mean(a2) / ((np.std(a2) + 1e-12) / np.sqrt(len(a2))))
    p_a5 = block_boot_pval(a5, block_len=8)
    p_a2 = block_boot_pval(a2, block_len=8)
    eq5 = np.cumsum(p5)
    dd5 = float(np.min(eq5 - np.maximum.accumulate(np.concatenate([[0.0], eq5]))[1:]))

    print(
        f"\n>>> {label} (coins={n_coins}, periods={len(p5)}):\n"
        f"    cum_net5(withCarry)={np.sum(p5):+.4f} | cum_net5(noCarry)={np.sum(p5_noc):+.4f} | cum_net2(withCarry)={np.sum(p2):+.4f} | beta={beta:+.3f} | max_dd={dd5:.4f}\n"
        f"    @5bps Taker (Carry): ann_sh={ann_sh5:+.3f} | ann_alpha_sh={ann_ash5:+.3f} (noCarry={ann_ash5_noc:+.3f}) | alpha_t={t5:+.2f} | boot_p={p_a5:.4f}\n"
        f"    @2bps Maker (Carry): ann_alpha_sh={ann_ash2:+.3f} | alpha_t={t2:+.2f} | boot_p={p_a2:.4f}"
    )


def run_full_history_transfer_audit(
    bundle_path: Path,
    data_dir: Path,
    ext_dir: Path,
    out_dir: Path,
    test_bars: int,
    fee_bps: float,
    gp_override: float = -1.0,
) -> None:
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    horizon = int(bundle["horizon"])
    mode = bundle["mode"]
    use_pos = bool(bundle["use_positioning"])
    train_syms = set(bundle["train_symbols"])
    genomes = [CorticalClockGenome.from_dict(g) for g in bundle["genomes"]]
    weights = np.array(bundle.get("precision_weights", bundle.get("alpha_weights", [1.0] * len(genomes))), dtype=np.float64)
    weights /= np.sum(weights)
    gp_rate = gp_override if gp_override > 0 else float(bundle.get("mean_gp_rate", 0.35))
    max_bars = int(bundle.get("max_bars", 26000))

    if mode == "synthetic":
        syn = make_synthetic_funding_clock_world(n_bars=3400, n_coins=8, seed=801)
        items = [(k, *syn[k]) for k in syn.keys()]
        eval_len = 1000
    else:
        items = []
        eval_len = test_bars
        for sym in ALL_15_SYMBOLS:
            pq = data_dir / f"{sym}_1h.parquet"
            if not pq.exists():
                continue
            Xp, Xz, r, ff, ts, hrs = load_modality_split_with_funding(data_dir, ext_dir, sym, "1h", horizon, use_positioning=use_pos)
            if len(Xp) < eval_len + 2500:
                continue
            if max_bars > 0 and len(Xp) > max_bars:
                Xp, Xz, r, ff, ts, hrs = Xp[-max_bars:], Xz[-max_bars:], r[-max_bars:], ff[-max_bars:], ts[-max_bars:], hrs[-max_bars:]
            items.append((sym, Xp, Xz, r, ff, ts, hrs))

    if not items:
        return

    print(
        f"\n=== FULL-HISTORY DUAL-SEALED 15-COIN AUDIT ({bundle['tag']}, M={len(genomes)}, "
        f"gp={gp_rate:.2f}, full_bars={len(items[0][1])}, test_bars={eval_len}) ==="
    )

    rows = []
    # Panels for 4-tranche All-Day AND Funding-Aligned Dual-Tranche (00:00 & 01:00 UTC)
    all_n5, all_n5_noc, all_n2, all_bm = {}, {}, {}, {}
    un_n5, un_n5_noc, un_n2, un_bm = {}, {}, {}, {}
    fa_n5, fa_n5_noc, fa_n2, fa_bm = {}, {}, {}, {}
    # 24-hour UTC clock heatmap accumulator
    utc_hour_alpha = {hr: [] for hr in range(min(24, max(1, horizon)))}

    k_tr = min(4, max(1, horizon))
    offsets_4 = sorted(set([int(round(j * horizon / k_tr)) % horizon for j in range(k_tr)]))

    for sym, Xp, Xz, r, ff, ts, hrs in items:
        ev_start = len(Xp) - eval_len
        # FULL DEVELOPMENTAL HISTORY: runs from bar 0 to end (zero truncation!)
        m_ps = []
        for g in genomes:
            pf, _ = develop_and_run_cortical_brain(g, Xp, Xz, r, ff, horizon=horizon)
            sd = float(np.std(pf[max(0, ev_start - 4000) : ev_start])) + 1e-6
            m_ps.append(np.clip(pf / sd, -3.0, 3.0))
        p_ens = np.column_stack(m_ps) @ weights

        grp = "TRAIN5" if sym in train_syms else "UNSEEN10"
        p_test, r_test, f_test, h_test = p_ens[ev_start:], r[ev_start:], ff[ev_start:], hrs[ev_start:]
        row = audit_stream(f"{sym}({grp})", p_test, r_test, f_test, horizon, gp_rate, fee_bps)
        row["group"] = grp
        rows.append(row)

        # 1) 4-tranche all-day return panel
        res_tr = [eval_single_phase_carry_alpha(p_test, r_test, f_test, horizon, gp_rate, fee_bps, phase_offset=o) for o in offsets_4]
        mlen = min(len(x["net5_arr"]) for x in res_tr)
        c_n5 = np.mean([x["net5_arr"][:mlen] for x in res_tr], axis=0)
        c_noc = np.mean([x["net5_noc_arr"][:mlen] for x in res_tr], axis=0)
        c_n2 = np.mean([x["net2_arr"][:mlen] for x in res_tr], axis=0)
        c_bm = np.mean([x["rh_arr"][:mlen] for x in res_tr], axis=0)
        idx_t = pd.to_datetime(ts[ev_start : ev_start + mlen * horizon : horizon], utc=True) if mode == "market" else np.arange(mlen)

        all_n5[sym] = pd.Series(c_n5, index=idx_t[:mlen])
        all_n5_noc[sym] = pd.Series(c_noc, index=idx_t[:mlen])
        all_n2[sym] = pd.Series(c_n2, index=idx_t[:mlen])
        all_bm[sym] = pd.Series(c_bm, index=idx_t[:mlen])
        if grp == "UNSEEN10":
            un_n5[sym], un_n5_noc[sym], un_n2[sym], un_bm[sym] = all_n5[sym], all_n5_noc[sym], all_n2[sym], all_bm[sym]

        # 2) 24h UTC Clock Heatmap & Funding-Aligned Dual-Tranche (first bar at 00:00 UTC + 01:00 UTC)
        if horizon >= 12:
            # Find offsets corresponding to UTC hours 0..horizon-1
            hour_to_off = {}
            for off in range(horizon):
                hr_val = int(h_test[off]) % horizon
                if hr_val not in hour_to_off:
                    hour_to_off[hr_val] = off
            for hr_k, off_k in hour_to_off.items():
                ev_h = eval_single_phase_carry_alpha(p_test, r_test, f_test, horizon, gp_rate, fee_bps, phase_offset=off_k)
                if hr_k in utc_hour_alpha:
                    utc_hour_alpha[hr_k].append(float(ev_h["alpha5_bps"]))
            # Funding-aligned dual-tranche: UTC 00:00 & 01:00 (offsets mapped to hr 0 and hr 1)
            fa_offs = [hour_to_off.get(0, 0), hour_to_off.get(1, min(1, horizon - 1))]
            res_fa = [eval_single_phase_carry_alpha(p_test, r_test, f_test, horizon, gp_rate, fee_bps, phase_offset=o) for o in fa_offs]
            ml_fa = min(len(idx_t), min(len(x["net5_arr"]) for x in res_fa))
            fa_n5[sym] = pd.Series(np.mean([x["net5_arr"][:ml_fa] for x in res_fa], axis=0), index=idx_t[:ml_fa])
            fa_n5_noc[sym] = pd.Series(np.mean([x["net5_noc_arr"][:ml_fa] for x in res_fa], axis=0), index=idx_t[:ml_fa])
            fa_n2[sym] = pd.Series(np.mean([x["net2_arr"][:ml_fa] for x in res_fa], axis=0), index=idx_t[:ml_fa])
            fa_bm[sym] = pd.Series(np.mean([x["rh_arr"][:ml_fa] for x in res_fa], axis=0), index=idx_t[:ml_fa])

    cdf = pd.DataFrame(rows).sort_values("tr_sh", ascending=False)
    print(cdf.drop(columns=["group"]).to_string(index=False))
    cdf.to_csv(out_dir / "wave8_fullhistory_15coin_scorecard.csv", index=False)

    for grp in ["TRAIN5", "UNSEEN10"]:
        sub = cdf[cdf["group"] == grp]
        if len(sub) > 0:
            print(
                f"  >> [{grp:8s}] coins={len(sub):2d} | mean_a5={sub['tr_a5'].mean():+6.2f} "
                f"(cry={sub['tr_cry'].mean():+5.2f}, noc={sub['tr_noc5'].mean():+6.2f}) "
                f"| mean_n2={sub['tr_n2'].mean():+6.2f} | beta={sub['beta'].mean():+.3f} | a_t={sub['tr_at'].mean():+.2f}"
            )

    # Print 24h UTC Clock Heatmap if horizon >= 12
    if horizon >= 12 and any(utc_hour_alpha.values()):
        print(f"\n=== UTC CLOCK HEATMAP (Mean Pure Alpha @5bps across {len(items)} coins by Decision Hour UTC) ===")
        hr_rows = []
        for hr in sorted(utc_hour_alpha.keys()):
            vals = utc_hour_alpha[hr]
            if vals:
                hr_rows.append({"utc_hr": f"{hr:02d}:00", "mean_a5_bps": round(float(np.mean(vals)), 2), "pos_coins": f"{sum(v > 0 for v in vals)}/{len(vals)}"})
        hdf = pd.DataFrame(hr_rows)
        print(hdf.to_string(index=False))
        hdf.to_csv(out_dir / "wave8_utc_clock_heatmap.csv", index=False)

    # Portfolio comparisons: Equal-Weight vs Breakthrough E-Process Adaptive Allocator!
    for label, d5, dnoc, d2, dbm in [
        ("ALL-COINS ALL-DAY 4-TRANCHE", all_n5, all_n5_noc, all_n2, all_bm),
        ("UNSEEN10-ONLY ALL-DAY 4-TRANCHE", un_n5, un_n5_noc, un_n2, un_bm),
        ("ALL-COINS FUNDING-ALIGNED (00/01 UTC DUAL-TRANCHE)", fa_n5, fa_n5_noc, fa_n2, fa_bm),
    ]:
        if not d5:
            continue
        df5 = pd.DataFrame(d5).dropna(how="all").fillna(0.0)
        dfnoc = pd.DataFrame(dnoc).reindex(df5.index).fillna(0.0)
        df2 = pd.DataFrame(d2).reindex(df5.index).fillna(0.0)
        dfbm = pd.DataFrame(dbm).reindex(df5.index).fillna(0.0)
        M5, Mnoc, M2, Mbm = df5.to_numpy(), dfnoc.to_numpy(), df2.to_numpy(), dfbm.to_numpy()

        # 1) Static Equal Weight
        report_portfolio_stats(f"{label} [EQUAL-WEIGHT]", M5.mean(axis=1), M2.mean(axis=1), Mnoc.mean(axis=1), Mbm.mean(axis=1), horizon, M5.shape[1])

        # 2) Breakthrough E-Process Supermartingale Adaptive Allocation (strictly causal!)
        ep5, W_ep = e_process_adaptive_portfolio(M5, Mbm, bet_frac=0.24, w_floor=0.02, decay=0.992)
        ep2 = np.sum(W_ep * M2, axis=1)
        ep_noc = np.sum(W_ep * Mnoc, axis=1)
        ep_bm = np.sum(W_ep * Mbm, axis=1)
        report_portfolio_stats(f"{label} [E-PROCESS ADAPTIVE]", ep5, ep2, ep_noc, ep_bm, horizon, M5.shape[1])
        # Show final learned E-Process coin allocation snapshot
        fin_w = sorted(zip(df5.columns, W_ep[-1]), key=lambda x: x[1], reverse=True)
        top_str = ", ".join([f"{k}:{v*100:.1f}%" for k, v in fin_w[:5]])
        bot_str = ", ".join([f"{k}:{v*100:.1f}%" for k, v in fin_w[-3:]])
        print(f"    [E-Process Final Weights] Top: {top_str} | Throttled: {bot_str}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 8 Full-History Carry, UTC Clock & E-Process Auditor")
    parser.add_argument("--scan-dirs", nargs="*", default=[])
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--default-horizon", type=int, default=24)
    parser.add_argument("--fee-bps", type=float, default=5.0)
    parser.add_argument("--bundle-path", type=str, default="")
    parser.add_argument("--gp-override", type=float, default=-1.0, help="Optional GP rate override (e.g. 0.30 for Wave 7 diagnostic).")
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
            if "scorecard" in f.name or "heatmap" in f.name:
                continue
            try:
                df = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
            except Exception:
                continue
            if "ret_next" not in df.columns or len(df) < 50:
                continue
            h = detect_horizon(f.name, args.default_horizon)
            gp = float(df["gp_rate"].iloc[0]) if "gp_rate" in df.columns else 0.35
            r_all = df["ret_next"].to_numpy(dtype=np.float64)
            f_all = df["fwd_fund"].to_numpy(dtype=np.float64) if "fwd_fund" in df.columns else np.zeros_like(r_all)
            for pc in [c for c in df.columns if c.startswith("pred")]:
                p_all = df[pc].to_numpy(dtype=np.float64)
                if np.nanstd(p_all) < 1e-12:
                    continue
                rows.append(audit_stream(f"{f.stem}:{pc}", p_all, r_all, f_all, h, gp, args.fee_bps))

    if rows:
        sdf = pd.DataFrame(rows).sort_values("tr_sh", ascending=False).reset_index(drop=True)
        sdf.to_csv(out_dir / "wave8_carry_alpha_scorecard.csv", index=False)
        print(f"\n=== WAVE 8 CARRY-INCLUSIVE PURE-ALPHA SCORECARD (fee={args.fee_bps} bps) ===")
        print(sdf.to_string(index=False))

    if args.bundle_path and Path(args.bundle_path).exists():
        run_full_history_transfer_audit(
            Path(args.bundle_path), Path(args.data_dir), Path(args.ext_dir),
            out_dir, args.transfer_test_bars, args.fee_bps, gp_override=args.gp_override,
        )


if __name__ == "__main__":
    main()
