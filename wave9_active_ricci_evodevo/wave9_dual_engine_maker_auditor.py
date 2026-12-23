"""
Wave 9 Step 4: Full-History Causal Dual-Anchor + Vol-Parity Capped E-Process + Active Inference EFE
               + Pessimistic Maker Simulator + Dual-Engine Orthogonal Synthesis Auditor
===================================================================================================
Complete production-grade auditor unifying all Wave 9 upgrades (also 100% compatible with Wave 7 bundles!):
  1) FULL 26,000-bar Developmental History (zero warmup truncation).
  2) STRICTLY CAUSAL VAL-SELECTED DUAL-ANCHOR (selects top-2 separated UTC hours on VAL only!)
     benchmarked against Theoretical Macro Dual-Anchor (00:00 + 14:00 UTC) and All-Day 4-Tranche.
  3) VOL-PARITY CAPPED E-PROCESS (`w_cap=0.16`, `w_floor=0.02`, uniform shrinkage) + Forman-Ricci
     Systemic Fragility Throttle + Active Inference EFE & Online ACI confidence sizing.
  4) PESSIMISTIC COMPETING-RISKS LIMIT-ORDER MAKER SIMULATOR (actual OHLC piercing fill rule,
     timeout Taker chase with adverse missed-move slippage, Favorable vs Toxic fill audit!).
  5) DUAL-ENGINE ORTHOGONAL SYNTHESIS: fuses Engine A (Time-Series h=24) with Engine B
     (Kuramoto+Ricci CS h=48) via Inverse-Volatility Risk Parity and reports exact cross-engine
     correlation rho_AB, combined Beta, Pessimistic-Maker Ann Alpha Sharpe, alpha_t & boot_p!
"""
import argparse
import json
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from wave9_active_ricci_lib import (
    CorticalClockGenome,
    compute_efe_aci_signal,
    compute_forman_ricci_fragility,
    develop_and_run_cortical_brain,
    eval_single_phase_carry_alpha,
    load_modality_split_full,
    make_synthetic_wave9_world,
    simulate_pessimistic_maker_stream,
    vol_parity_capped_e_process,
)

ALL_15_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT",
    "DOTUSDT", "UNIUSDT", "NEARUSDT", "ARBUSDT", "OPUSDT",
]


def block_boot_pval(arr: np.ndarray, block_len: int = 8, n_boot: int = 600, seed: int = 42) -> float:
    n = len(arr)
    if n < 20:
        return 1.0
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block_len))
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, n, size=nb)
        idx = np.concatenate([(np.arange(s, s + block_len) % n) for s in starts])[:n]
        means[b] = float(np.mean(arr[idx]))
    return float(np.mean(means <= 0.0))


def report_three_cost_portfolio(label: str, p5: np.ndarray, ppess: np.ndarray, p2: np.ndarray, bm: np.ndarray, horizon: int, n_coins: int, maker_info: str = "") -> dict:
    beta = float(np.cov(p5, bm)[0, 1] / (np.var(bm) + 1e-12)) if len(p5) > 15 else 0.0
    a5 = p5 - beta * bm
    ap = ppess - beta * bm
    a2 = p2 - beta * bm
    ppy = 8760.0 / float(horizon)

    sh5 = float(np.mean(a5) / (np.std(a5) + 1e-12) * np.sqrt(ppy))
    shp = float(np.mean(ap) / (np.std(ap) + 1e-12) * np.sqrt(ppy))
    sh2 = float(np.mean(a2) / (np.std(a2) + 1e-12) * np.sqrt(ppy))
    t5 = float(np.mean(a5) / ((np.std(a5) + 1e-12) / np.sqrt(len(a5))))
    tp = float(np.mean(ap) / ((np.std(ap) + 1e-12) / np.sqrt(len(ap))))
    t2 = float(np.mean(a2) / ((np.std(a2) + 1e-12) / np.sqrt(len(a2))))
    bp5 = block_boot_pval(a5, block_len=8)
    bpp = block_boot_pval(ap, block_len=8)
    bp2 = block_boot_pval(a2, block_len=8)

    eq_p = np.cumsum(ppess)
    dd_p = float(np.min(eq_p - np.maximum.accumulate(np.concatenate([[0.0], eq_p]))[1:])) if len(eq_p) > 0 else 0.0

    print(
        f"\n>>> {label} (coins={n_coins}, periods={len(p5)}, beta={beta:+.3f}, max_dd_pess={dd_p:.4f}):\n"
        f"    cum: @5bps={np.sum(p5):+.4f} | @PessMaker={np.sum(ppess):+.4f} | @2bps={np.sum(p2):+.4f} {maker_info}\n"
        f"    @5bps Taker    : ann_alpha_sh={sh5:+.3f} | alpha_t={t5:+.2f} | boot_p={bp5:.4f}\n"
        f"    @PessMaker Sim : ann_alpha_sh={shp:+.3f} | alpha_t={tp:+.2f} | boot_p={bpp:.4f}\n"
        f"    @2bps IdealMkr : ann_alpha_sh={sh2:+.3f} | alpha_t={t2:+.2f} | boot_p={bp2:.4f}"
    )
    return {"sh5": sh5, "shp": shp, "sh2": sh2, "t5": t5, "tp": tp, "bp5": bp5, "bpp": bpp, "beta": beta, "dd": dd_p}


def select_causal_val_dual_anchors(val_hour_scores: dict, min_sep: int = 6) -> Tuple[int, int]:
    """Selects top-2 UTC decision hours strictly on Validation, separated by at least min_sep hours."""
    hr_means = sorted([(hr, float(np.mean(vals))) for hr, vals in val_hour_scores.items() if vals], key=lambda x: x[1], reverse=True)
    if not hr_means:
        return (0, 14)
    h1 = hr_means[0][0]
    h2 = (h1 + 12) % 24
    for hr, _ in hr_means[1:]:
        dist = min(abs(hr - h1), 24 - abs(hr - h1))
        if dist >= min_sep:
            h2 = hr
            break
    return (h1, h2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 9 Dual-Engine, Capped E-Process & Pessimistic Maker Auditor")
    parser.add_argument("--bundle-path", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--cs-returns-path", type=str, default="", help="Optional locked CS returns parquet/csv for Dual-Engine synthesis.")
    parser.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um")
    parser.add_argument("--ext-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_ext")
    parser.add_argument("--transfer-test-bars", type=int, default=7800)
    parser.add_argument("--fee-bps", type=float, default=5.0)
    parser.add_argument("--gp-override", type=float, default=-1.0)
    parser.add_argument("--limit-offset-bps", type=float, default=0.0)
    parser.add_argument("--pierce-bps", type=float, default=4.0)
    parser.add_argument("--timeout-bars", type=int, default=2)
    parser.add_argument("--w-cap", type=float, default=0.16)
    parser.add_argument("--use-efe-aci", action="store_true", help="Enable Active Inference EFE + Online ACI continuous sizing.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = json.loads(Path(args.bundle_path).read_text(encoding="utf-8"))
    horizon = int(bundle["horizon"])
    mode = bundle["mode"]
    use_pos = bool(bundle["use_positioning"])
    train_syms = set(bundle["train_symbols"])
    genomes = [CorticalClockGenome.from_dict(g) for g in bundle["genomes"]]
    weights = np.array(bundle.get("precision_weights", bundle.get("alpha_weights", [1.0] * len(genomes))), dtype=np.float64)
    weights /= np.sum(weights)
    gp_rate = args.gp_override if args.gp_override > 0 else float(bundle.get("mean_gp_rate", 0.35))
    max_bars = int(bundle.get("max_bars", 26000))
    tr_frac = float(bundle.get("train_frac", 0.55))
    val_frac = float(bundle.get("val_frac", 0.15))

    if mode == "synthetic":
        syn = make_synthetic_wave9_world(n_bars=3400, n_coins=8, seed=901)
        items = [(k, *syn[k]) for k in syn.keys()]
        eval_len = 1000
    else:
        items = []
        eval_len = args.transfer_test_bars
        for sym in ALL_15_SYMBOLS:
            pq = Path(args.data_dir) / f"{sym}_1h.parquet"
            if not pq.exists():
                continue
            Xp, Xz, r, ff, ohlc, ts, hrs = load_modality_split_full(Path(args.data_dir), Path(args.ext_dir), sym, "1h", horizon, use_positioning=use_pos)
            if len(Xp) < eval_len + 2500:
                continue
            if max_bars > 0 and len(Xp) > max_bars:
                Xp, Xz, r, ff, ohlc, ts, hrs = Xp[-max_bars:], Xz[-max_bars:], r[-max_bars:], ff[-max_bars:], ohlc[-max_bars:], ts[-max_bars:], hrs[-max_bars:]
            items.append((sym, Xp, Xz, r, ff, ohlc, ts, hrs))

    assert len(items) >= 2, "Need at least 2 coins for portfolio audit."
    print(
        f"\n=== WAVE 9 FULL-HISTORY + PESSIMISTIC MAKER + CAPPED E-PROCESS AUDIT ===\n"
        f"    bundle={bundle['tag']} | M={len(genomes)} | h={horizon} | gp={gp_rate:.2f} | EFE_ACI={args.use_efe_aci} | w_cap={args.w_cap:.2f} | limit_off={args.limit_offset_bps}bps / to={args.timeout_bars}h"
    )

    # First pass: run full developmental history for every coin, collect VAL 24h UTC clock scores & 1h returns for Ricci!
    coin_runs = {}
    val_hour_scores = {hr: [] for hr in range(min(24, max(1, horizon)))}
    r1_series_dict = {}

    for sym, Xp, Xz, r, ff, ohlc, ts, hrs in items:
        T_c = len(Xp)
        ev_start = T_c - eval_len
        tr_end = int(T_c * tr_frac)
        val_end = min(ev_start, int(T_c * (tr_frac + val_frac)))

        m_ps = []
        for g in genomes:
            pf, _ = develop_and_run_cortical_brain(g, Xp, Xz, r, ff, horizon=horizon)
            sd = float(np.std(pf[tr_end:val_end])) + 1e-6 if val_end > tr_end + 50 else float(np.std(pf[:ev_start])) + 1e-6
            m_ps.append(np.clip(pf / sd, -3.0, 3.0))
        P_mat = np.column_stack(m_ps)

        if args.use_efe_aci:
            p_sig, _ = compute_efe_aci_signal(P_mat, weights, r, ff, horizon=horizon)
        else:
            p_sig = P_mat @ weights

        coin_runs[sym] = (p_sig, r, ff, ohlc, ts, hrs, ev_start)
        idx_ts = pd.to_datetime(ts, utc=True) if mode == "market" else np.arange(T_c)
        r1 = np.diff(np.log(np.clip(ohlc[:, 3], 1e-8, None)), prepend=np.log(np.clip(ohlc[0, 3], 1e-8, None)))
        r1_series_dict[sym] = pd.Series(r1, index=idx_ts)

        # Strictly on Validation [tr_end : val_end - horizon], score each UTC decision hour!
        if horizon >= 12 and val_end - tr_end > horizon * 20:
            p_v, r_v, f_v, h_v = p_sig[tr_end : val_end - horizon], r[tr_end : val_end - horizon], ff[tr_end : val_end - horizon], hrs[tr_end : val_end - horizon]
            hr_map = {}
            for off in range(horizon):
                hv = int(h_v[off]) % horizon
                if hv not in hr_map:
                    hr_map[hv] = off
            for hr_k, off_k in hr_map.items():
                ev_v = eval_single_phase_carry_alpha(p_v, r_v, f_v, horizon, gp_rate, args.fee_bps, phase_offset=off_k, continuous_aim=args.use_efe_aci)
                if hr_k in val_hour_scores:
                    val_hour_scores[hr_k].append(float(ev_v["alpha5_bps"]))

    # Compute Forman-Ricci Systemic Fragility Throttle across the aligned 15-coin panel
    df_r1 = pd.DataFrame(r1_series_dict).dropna(how="all").fillna(0.0)
    ricci_curv, ricci_throt_arr = compute_forman_ricci_fragility(df_r1.to_numpy(dtype=np.float64), win=72)
    ricci_throt_ser = pd.Series(ricci_throt_arr, index=df_r1.index)

    val_h1, val_h2 = select_causal_val_dual_anchors(val_hour_scores, min_sep=6) if horizon >= 12 else (0, 0)
    print(f"    [Causal VAL Dual-Anchor Selected]: {val_h1:02d}:00 & {val_h2:02d}:00 UTC | Macro Prior: 00:00 & 14:00 UTC | Mean Ricci Throttle={np.mean(ricci_throt_arr):.3f}")

    # Build 3 Tranche Regimes across all coins:
    #   (A) ALL_DAY_4TRANCHE
    #   (B) MACRO_DUAL_ANCHOR (00:00 + 14:00 UTC)
    #   (C) CAUSAL_VAL_DUAL_ANCHOR (val_h1 + val_h2 UTC)
    regimes = {
        "ALL_DAY_4TRANCHE": {"n5": {}, "pess": {}, "n2": {}, "bm": {}, "fills": [], "toxics": [], "ecosts": []},
        "MACRO_00_14_UTC": {"n5": {}, "pess": {}, "n2": {}, "bm": {}, "fills": [], "toxics": [], "ecosts": []},
        "CAUSAL_VAL_DUAL_UTC": {"n5": {}, "pess": {}, "n2": {}, "bm": {}, "fills": [], "toxics": [], "ecosts": []},
    }
    k_tr = min(4, max(1, horizon))
    offs_4 = sorted(set([int(round(j * horizon / k_tr)) % horizon for j in range(k_tr)]))

    for sym, (p_sig, r, ff, ohlc, ts, hrs, ev_start) in coin_runs.items():
        p_t, r_t, f_t, o_t, h_t = p_sig[ev_start:], r[ev_start:], ff[ev_start:], ohlc[ev_start:], hrs[ev_start:]
        ts_t = ts[ev_start:]
        hr_to_off = {}
        for off in range(min(horizon, len(h_t))):
            hv = int(h_t[off]) % horizon
            if hv not in hr_to_off:
                hr_to_off[hv] = off

        off_sets = {
            "ALL_DAY_4TRANCHE": offs_4,
            "MACRO_00_14_UTC": [hr_to_off.get(0, 0), hr_to_off.get(14 % horizon, min(1, horizon - 1))] if horizon >= 12 else [0],
            "CAUSAL_VAL_DUAL_UTC": [hr_to_off.get(val_h1 % horizon, 0), hr_to_off.get(val_h2 % horizon, min(1, horizon - 1))] if horizon >= 12 else [0],
        }

        for rname, offs in off_sets.items():
            res_std = [eval_single_phase_carry_alpha(p_t, r_t, f_t, horizon, gp_rate, args.fee_bps, phase_offset=o, continuous_aim=args.use_efe_aci) for o in offs]
            res_pm = [
                simulate_pessimistic_maker_stream(
                    p_t, r_t, f_t, o_t, horizon, gp_rate, phase_offset=o,
                    maker_fee_bps=2.0, taker_fee_bps=args.fee_bps,
                    limit_offset_bps=args.limit_offset_bps, pierce_bps=args.pierce_bps, timeout_bars=args.timeout_bars,
                    continuous_aim=args.use_efe_aci,
                )
                for o in offs
            ]
            ml = min(min(len(x["net5_arr"]) for x in res_std), min(len(x["net_pess_arr"]) for x in res_pm))
            c_n5 = np.mean([x["net5_arr"][:ml] for x in res_std], axis=0)
            c_n2 = np.mean([x["net2_arr"][:ml] for x in res_std], axis=0)
            c_ps = np.mean([x["net_pess_arr"][:ml] for x in res_pm], axis=0)
            c_bm = np.mean([x["rh_arr"][:ml] for x in res_std], axis=0)
            idx_p = pd.to_datetime(ts_t[: ml * horizon : horizon], utc=True) if mode == "market" else np.arange(ml)

            regimes[rname]["n5"][sym] = pd.Series(c_n5, index=idx_p[:ml])
            regimes[rname]["pess"][sym] = pd.Series(c_ps, index=idx_p[:ml])
            regimes[rname]["n2"][sym] = pd.Series(c_n2, index=idx_p[:ml])
            regimes[rname]["bm"][sym] = pd.Series(c_bm, index=idx_p[:ml])
            regimes[rname]["fills"].extend([x["maker_fill_rate"] for x in res_pm])
            regimes[rname]["toxics"].extend([x["toxic_fill_rate"] for x in res_pm])
            regimes[rname]["ecosts"].extend([x["eff_cost_bps"] for x in res_pm])

    # Audit each regime with Equal-Weight vs Vol-Parity Capped E-Process (+ Ricci Fragility Throttle)
    saved_ts_engine = {}
    for rname in ["ALL_DAY_4TRANCHE", "MACRO_00_14_UTC", "CAUSAL_VAL_DUAL_UTC"]:
        reg = regimes[rname]
        df5 = pd.DataFrame(reg["n5"]).dropna(how="all").fillna(0.0)
        dfp = pd.DataFrame(reg["pess"]).reindex(df5.index).fillna(0.0)
        df2 = pd.DataFrame(reg["n2"]).reindex(df5.index).fillna(0.0)
        dfb = pd.DataFrame(reg["bm"]).reindex(df5.index).fillna(0.0)
        r_th = ricci_throt_ser.reindex(df5.index, method="ffill").fillna(1.0).to_numpy()

        M5, Mp, M2, Mb = df5.to_numpy(), dfp.to_numpy(), df2.to_numpy(), dfb.to_numpy()
        mk_str = f"| MakerFill={np.mean(reg['fills'])*100:.1f}% Toxic={np.mean(reg['toxics'])*100:.1f}% EffCost={np.mean(reg['ecosts']):.2f}bps"

        # 1) Equal-Weight
        report_three_cost_portfolio(f"{rname} [ALL-COINS EQUAL-WEIGHT]", M5.mean(axis=1), Mp.mean(axis=1), M2.mean(axis=1), Mb.mean(axis=1), horizon, M5.shape[1], mk_str)

        # 2) Vol-Parity Capped E-Process + Forman-Ricci Fragility Throttle
        ep5, W_ep, V_ep = vol_parity_capped_e_process(M5, bet_frac=0.18, w_floor=0.02, w_cap=args.w_cap, shrink_uniform=0.15)
        epp = np.sum(W_ep * (Mp * V_ep), axis=1) * r_th
        ep5_r = ep5 * r_th
        ep2_r = np.sum(W_ep * (M2 * V_ep), axis=1) * r_th
        ep_bm = np.sum(W_ep * (Mb * V_ep), axis=1)
        report_three_cost_portfolio(f"{rname} [VOL-PARITY CAPPED E-PROCESS + RICCI]", ep5_r, epp, ep2_r, ep_bm, horizon, M5.shape[1], mk_str)

        fin_w = sorted(zip(df5.columns, W_ep[-1]), key=lambda x: x[1], reverse=True)
        print(f"    [Capped E-Process Weights (cap={args.w_cap*100:.0f}%)] Top4: " + ", ".join([f"{k}:{v*100:.1f}%" for k, v in fin_w[:4]]) + " | Bot3: " + ", ".join([f"{k}:{v*100:.1f}%" for k, v in fin_w[-3:]]))

        # Also check UNSEEN10-ONLY subset on Capped E-Process!
        un_cols = [c for c in df5.columns if c not in train_syms]
        if len(un_cols) >= 2 and rname in ("ALL_DAY_4TRANCHE", "MACRO_00_14_UTC"):
            u5, up, u2, ub = df5[un_cols].to_numpy(), dfp[un_cols].to_numpy(), df2[un_cols].to_numpy(), dfb[un_cols].to_numpy()
            uep5, uW, uV = vol_parity_capped_e_process(u5, bet_frac=0.18, w_floor=0.03, w_cap=max(0.20, args.w_cap), shrink_uniform=0.15)
            report_three_cost_portfolio(
                f"{rname} [UNSEEN10-ONLY CAPPED E-PROCESS]",
                uep5 * r_th, np.sum(uW * (up * uV), axis=1) * r_th, np.sum(uW * (u2 * uV), axis=1) * r_th,
                np.sum(uW * (ub * uV), axis=1), horizon, len(un_cols),
            )

        if rname == "MACRO_00_14_UTC":
            saved_ts_engine = {"index": df5.index, "ts_net5": ep5_r, "ts_pess": epp, "ts_net2": ep2_r, "bench": ep_bm}

    # Optional Step 5: DUAL-ENGINE ORTHOGONAL SYNTHESIS (Time-Series Engine A x Kuramoto-Ricci CS Engine B)
    if args.cs_returns_path and Path(args.cs_returns_path).exists() and saved_ts_engine:
        csp = Path(args.cs_returns_path)
        df_cs = pd.read_parquet(csp) if csp.suffix == ".parquet" else pd.read_csv(csp)
        if mode == "market":
            df_cs["timestamp"] = pd.to_datetime(df_cs["timestamp"], utc=True)
        df_cs = df_cs.set_index("timestamp").sort_index()

        df_ts = pd.DataFrame({
            "ts_net5": saved_ts_engine["ts_net5"],
            "ts_pess": saved_ts_engine["ts_pess"],
            "ts_net2": saved_ts_engine["ts_net2"],
            "bench": saved_ts_engine["bench"],
        }, index=saved_ts_engine["index"]).sort_index()

        # Align both engines on common calendar timeline (resample to CS period if CS horizon > TS horizon!)
        if mode == "market":
            # Sum TS daily returns inside each CS holding bucket via merge_asof / period reindex
            cs_idx = df_cs.index
            ts_cum5 = df_ts["ts_net5"].cumsum().reindex(cs_idx, method="ffill").fillna(0.0)
            ts_cump = df_ts["ts_pess"].cumsum().reindex(cs_idx, method="ffill").fillna(0.0)
            ts_cum2 = df_ts["ts_net2"].cumsum().reindex(cs_idx, method="ffill").fillna(0.0)
            bm_cum = df_ts["bench"].cumsum().reindex(cs_idx, method="ffill").fillna(0.0)
            a5, ap, a2, bm = ts_cum5.diff().fillna(0.0).to_numpy(), ts_cump.diff().fillna(0.0).to_numpy(), ts_cum2.diff().fillna(0.0).to_numpy(), bm_cum.diff().fillna(0.0).to_numpy()
            b5, bp, b2 = df_cs["cs_net5"].to_numpy(), df_cs["cs_pess"].to_numpy(), df_cs["cs_net2"].to_numpy()
            eff_h = max(horizon, int(round((cs_idx[1] - cs_idx[0]).total_seconds() / 3600.0))) if len(cs_idx) > 2 else horizon
        else:
            ml = min(len(df_ts), len(df_cs))
            a5, ap, a2, bm = df_ts["ts_net5"].to_numpy()[:ml], df_ts["ts_pess"].to_numpy()[:ml], df_ts["ts_net2"].to_numpy()[:ml], df_ts["bench"].to_numpy()[:ml]
            b5, bp, b2 = df_cs["cs_net5"].to_numpy()[:ml], df_cs["cs_pess"].to_numpy()[:ml], df_cs["cs_net2"].to_numpy()[:ml]
            eff_h = horizon

        rho_ab = float(np.corrcoef(ap, bp)[0, 1]) if (np.std(ap) > 1e-12 and np.std(bp) > 1e-12) else 0.0
        # Strictly causal rolling Inverse-Vol Risk-Parity blend between Engine A (TS) and Engine B (CS)
        sa = pd.Series(ap).rolling(30, min_periods=5).std().shift(1).bfill().clip(lower=1e-4).to_numpy()
        sb = pd.Series(bp).rolling(30, min_periods=5).std().shift(1).bfill().clip(lower=1e-4).to_numpy()
        wa = (1.0 / sa) / ((1.0 / sa) + (1.0 / sb))
        wb = 1.0 - wa
        print(f"\n=== DUAL-ENGINE ORTHOGONAL SYNTHESIS (Engine A: TS h={horizon} x Engine B: Kuramoto-Ricci CS, rho_AB={rho_ab:+.3f}, mean_wA={np.mean(wa):.2f}) ===")
        report_three_cost_portfolio(
            "DUAL-ENGINE RISK-PARITY ZERO-BETA PORTFOLIO",
            wa * a5 + wb * b5, wa * ap + wb * bp, wa * a2 + wb * b2, bm, eff_h, len(items),
        )


if __name__ == "__main__":
    main()
