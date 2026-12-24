"""
Wave 10 Step 4: Master Dual-Engine (TS h=24 x Multi-Scale Spectral CS h=24/48/72)
                + Fisher-Rao Capped Allocator + Target-Vol 10% + 4-Mode Execution Auditor
=========================================================================================
Production-grade final synthesis & verification suite:
  1) 100% Backward-Compatible with Wave 7, Wave 9, and Wave 10 TS champion bundles.
  2) Evaluates ALL FOUR realistic execution policies side-by-side:
       - IMMEDIATE_TAKER (5.0 bps)
       - LIMIT_CHASE     (Wave 9 baseline -> reveals 109bp chase trap)
       - WALK_AWAY_MAKER (4bp pierce -> 2bp Maker, else CANCEL without chasing!)
       - ADAPTIVE_ROUTER (Aligned breakout -> Immediate Taker; normal -> Walk-Away Maker)
       (+ IDEAL_2BPS theoretical lower bound for reference)
  3) Applies Fisher-Rao Information-Geometric Capped Simplex Allocator (`w_cap=0.16`)
     + Forman-Ricci Fragility Throttle + Causal Target-Volatility Calibration (`target_vol=10%`).
  4) Multi-Scale CS Blender: accepts 1 or more `--cs-returns-paths` (e.g., h=24, h=48, h=72)
     and fuses them by causal Inverse-Vol Risk Parity into Super-Engine B before orthogonal
     Dual-Engine Synthesis with Engine A!
"""
import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from wave10_koopman_thermo_lib import (
    CorticalThermoGenome,
    apply_causal_target_vol,
    compute_efe_aci_signal,
    compute_forman_ricci_fragility,
    develop_and_run_cortical_brain,
    fisher_rao_capped_allocator,
    load_modality_split_full,
    make_synthetic_wave10_world,
    simulate_four_execution_modes,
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


def report_four_mode_portfolio(label: str, modes_dict: dict, bm: np.ndarray, horizon: int, n_coins: int, target_vol: float, extra: str = "") -> None:
    ppy = 8760.0 / float(horizon)
    print(f"\n>>> {label} (coins={n_coins}, periods={len(bm)}, target_vol={target_vol*100:.0f}%) {extra}")
    for mkey, mname in [
        ("taker", "1. Immediate Taker (5bps) "),
        ("chase", "2. Limit+Chase (W9 Base)  "),
        ("walk",  "3. Walk-Away Maker (NoCh) "),
        ("adapt", "4. Adaptive Micro Router  "),
        ("ideal", "5. Ideal 2bps Reference   "),
    ]:
        raw_r = modes_dict[mkey]
        scaled_r, lev = apply_causal_target_vol(raw_r, horizon=horizon, target_ann_vol=target_vol, max_lev=4.0) if target_vol > 0 else (raw_r, np.ones_like(raw_r))
        beta = float(np.cov(scaled_r, bm)[0, 1] / (np.var(bm) + 1e-12)) if len(scaled_r) > 15 else 0.0
        alpha = scaled_r - beta * bm
        ann_sh = float(np.mean(alpha) / (np.std(alpha) + 1e-12) * np.sqrt(ppy))
        a_t = float(np.mean(alpha) / ((np.std(alpha) + 1e-12) / np.sqrt(len(alpha))))
        bp = block_boot_pval(alpha, block_len=8)
        eq = np.cumsum(scaled_r)
        dd = float(np.min(eq - np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:])) if len(eq) > 0 else 0.0
        print(
            f"    {mname} | cum={np.sum(scaled_r):+7.4f} | beta={beta:+.3f} | ann_alpha_sh={ann_sh:+.3f} "
            f"| alpha_t={a_t:+.2f} | boot_p={bp:.4f} | max_dd={dd:.4f} (avg_lev={np.mean(lev):.2f}x)"
        )


def load_and_blend_cs_engines(cs_paths: List[str], mode: str) -> pd.DataFrame:
    dfs = []
    for pstr in cs_paths:
        p = Path(pstr)
        if not p.exists():
            continue
        df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
        if mode == "market":
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.set_index("timestamp").sort_index()
        # Normalize legacy Wave 9 column names if present
        if "cs_net5" in df.columns and "cs_taker" not in df.columns:
            df["cs_taker"] = df["cs_net5"]
            df["cs_chase"] = df["cs_pess"]
            df["cs_walk"] = df["cs_pess"]
            df["cs_adapt"] = df["cs_pess"]
            df["cs_ideal2"] = df["cs_net2"]
        dfs.append(df)
    if not dfs:
        return pd.DataFrame()
    if len(dfs) == 1:
        return dfs[0]

    # Align multiple horizons onto the coarsest (slowest) grid via cumulative sum diff!
    base_idx = sorted(dfs, key=lambda d: len(d))[0].index
    cols = ["cs_taker", "cs_chase", "cs_walk", "cs_adapt", "cs_ideal2"]
    aligned_list = []
    for d in dfs:
        sub = {}
        for c in cols:
            if mode == "market":
                sub[c] = d[c].cumsum().reindex(base_idx, method="ffill").fillna(0.0).diff().fillna(0.0)
            else:
                sub[c] = pd.Series(d[c].to_numpy()[: len(base_idx)], index=base_idx)
        aligned_list.append(pd.DataFrame(sub, index=base_idx))

    # Causal rolling inverse-vol blend across horizons (e.g. h=24 + h=48 + h=72)
    blended = {c: np.zeros(len(base_idx), dtype=np.float64) for c in cols}
    inv_vols = []
    for adf in aligned_list:
        sv = adf["cs_walk"].rolling(24, min_periods=5).std().shift(1).bfill().clip(lower=1e-4).to_numpy()
        inv_vols.append(1.0 / sv)
    iv_sum = np.sum(inv_vols, axis=0)
    for k, adf in enumerate(aligned_list):
        wk = inv_vols[k] / iv_sum
        for c in cols:
            blended[c] += wk * adf[c].to_numpy()
    return pd.DataFrame(blended, index=base_idx)


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 10 Master Dual-Engine & 4-Mode Execution Auditor")
    parser.add_argument("--bundle-path", type=str, required=True)
    parser.add_argument("--cs-returns-paths", nargs="*", default=[], help="1 or more locked CS return files (h=24, h=48, h=72) for Multi-Scale Dual-Engine synthesis.")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um")
    parser.add_argument("--ext-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_ext")
    parser.add_argument("--transfer-test-bars", type=int, default=7800)
    parser.add_argument("--fee-bps", type=float, default=5.0)
    parser.add_argument("--gp-override", type=float, default=-1.0)
    parser.add_argument("--pierce-bps", type=float, default=4.0)
    parser.add_argument("--timeout-bars", type=int, default=2)
    parser.add_argument("--w-cap", type=float, default=0.16)
    parser.add_argument("--target-ann-vol", type=float, default=0.10, help="Causal Target Annualized Volatility (0.10 = 10%).")
    parser.add_argument("--use-efe-aci", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = json.loads(Path(args.bundle_path).read_text(encoding="utf-8"))
    horizon = int(bundle["horizon"])
    mode = bundle["mode"]
    use_pos = bool(bundle["use_positioning"])
    train_syms = set(bundle["train_symbols"])
    genomes = [CorticalThermoGenome.from_dict(g) for g in bundle["genomes"]]
    weights = np.array(bundle.get("precision_weights", bundle.get("alpha_weights", [1.0] * len(genomes))), dtype=np.float64)
    weights /= np.sum(weights)
    gp_rate = args.gp_override if args.gp_override > 0 else float(bundle.get("mean_gp_rate", 0.35))
    max_bars = int(bundle.get("max_bars", 26000))
    tr_frac = float(bundle.get("train_frac", 0.55))
    val_frac = float(bundle.get("val_frac", 0.15))

    if mode == "synthetic":
        syn = make_synthetic_wave10_world(n_bars=3400, n_coins=8, seed=1001)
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

    assert len(items) >= 2
    print(
        f"\n=== WAVE 10 MASTER 4-EXECUTION-MODE + FISHER-RAO + DUAL-ENGINE AUDITOR ===\n"
        f"    bundle={bundle['tag']} | M={len(genomes)} | h={horizon} | gp={gp_rate:.2f} | EFE_ACI={args.use_efe_aci} | w_cap={args.w_cap:.2f} | target_vol={args.target_ann_vol*100:.0f}%"
    )

    coin_runs = {}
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
        p_sig = compute_efe_aci_signal(P_mat, weights, r, ff, horizon=horizon)[0] if args.use_efe_aci else (P_mat @ weights)
        coin_runs[sym] = (p_sig, r, ff, ohlc, Xp[:, 0], ts, hrs, ev_start)

        idx_ts = pd.to_datetime(ts, utc=True) if mode == "market" else np.arange(T_c)
        r1 = np.diff(np.log(np.clip(ohlc[:, 3], 1e-8, None)), prepend=np.log(np.clip(ohlc[0, 3], 1e-8, None)))
        r1_series_dict[sym] = pd.Series(r1, index=idx_ts)

    df_r1 = pd.DataFrame(r1_series_dict).dropna(how="all").fillna(0.0)
    _, ricci_throt_arr = compute_forman_ricci_fragility(df_r1.to_numpy(dtype=np.float64), win=72)
    ricci_throt_ser = pd.Series(ricci_throt_arr, index=df_r1.index)

    # Evaluate BOTH All-Day 4-Tranche AND Macro Dual-Anchor (00:00 + 14:00 UTC)
    regimes = {
        "ALL_DAY_4TRANCHE": {k: {} for k in ["taker", "chase", "walk", "adapt", "ideal", "bm"]},
        "MACRO_00_14_UTC": {k: {} for k in ["taker", "chase", "walk", "adapt", "ideal", "bm"]},
    }
    meta_stats = {"ALL_DAY_4TRANCHE": {"waf": [], "wac": [], "adc": []}, "MACRO_00_14_UTC": {"waf": [], "wac": [], "adc": []}}
    k_tr = min(4, max(1, horizon))
    offs_4 = sorted(set([int(round(j * horizon / k_tr)) % horizon for j in range(k_tr)]))

    for sym, (p_sig, r, ff, ohlc, r1z, ts, hrs, ev_start) in coin_runs.items():
        p_t, r_t, f_t, o_t, rz_t, h_t, ts_t = p_sig[ev_start:], r[ev_start:], ff[ev_start:], ohlc[ev_start:], r1z[ev_start:], hrs[ev_start:], ts[ev_start:]
        hr_to_off = {}
        for off in range(min(horizon, len(h_t))):
            hv = int(h_t[off]) % horizon
            if hv not in hr_to_off:
                hr_to_off[hv] = off

        off_sets = {
            "ALL_DAY_4TRANCHE": offs_4,
            "MACRO_00_14_UTC": [hr_to_off.get(0, 0), hr_to_off.get(14 % horizon, min(1, horizon - 1))] if horizon >= 12 else [0],
        }
        for rname, offs in off_sets.items():
            res = [
                simulate_four_execution_modes(
                    p_t, r_t, f_t, o_t, rz_t, horizon, gp_rate, phase_offset=o,
                    maker_fee_bps=2.0, taker_fee_bps=args.fee_bps,
                    pierce_bps=args.pierce_bps, timeout_bars=args.timeout_bars,
                    continuous_aim=args.use_efe_aci,
                )
                for o in offs
            ]
            ml = min(len(x["net_taker"]) for x in res)
            idx_p = pd.to_datetime(ts_t[: ml * horizon : horizon], utc=True) if mode == "market" else np.arange(ml)
            for k_out, k_in in [("taker", "net_taker"), ("chase", "net_chase"), ("walk", "net_walk"), ("adapt", "net_adapt"), ("ideal", "net_ideal2"), ("bm", "rh_arr")]:
                regimes[rname][k_out][sym] = pd.Series(np.mean([x[k_in][:ml] for x in res], axis=0), index=idx_p[:ml])
            meta_stats[rname]["waf"].extend([x["wa_fill_rate"] for x in res])
            meta_stats[rname]["wac"].extend([x["wa_eff_cost_bps"] for x in res])
            meta_stats[rname]["adc"].extend([x["ad_eff_cost_bps"] for x in res])

    saved_ts_engine = {}
    for rname in ["ALL_DAY_4TRANCHE", "MACRO_00_14_UTC"]:
        reg = regimes[rname]
        dfs = {k: pd.DataFrame(reg[k]).dropna(how="all").fillna(0.0) for k in reg.keys()}
        idx_c = dfs["taker"].index
        for k in dfs:
            dfs[k] = dfs[k].reindex(idx_c).fillna(0.0)
        r_th = ricci_throt_ser.reindex(idx_c, method="ffill").fillna(1.0).to_numpy()

        ex_str = f"[WalkFill={np.mean(meta_stats[rname]['waf'])*100:.1f}% WalkCost={np.mean(meta_stats[rname]['wac']):.2f}bps AdaptCost={np.mean(meta_stats[rname]['adc']):.2f}bps]"

        # Equal-Weight
        ew_modes = {k: dfs[k].to_numpy().mean(axis=1) for k in ["taker", "chase", "walk", "adapt", "ideal"]}
        report_four_mode_portfolio(f"{rname} [ALL-15 EQUAL-WEIGHT]", ew_modes, dfs["bm"].to_numpy().mean(axis=1), horizon, dfs["taker"].shape[1], args.target_ann_vol, ex_str)

        # Fisher-Rao Information-Geometric Capped Allocator + Ricci Throttle
        fr_tk, W_fr, V_fr = fisher_rao_capped_allocator(dfs["taker"].to_numpy(), eta_fr=0.20, w_floor=0.02, w_cap=args.w_cap, shrink_uniform=0.15)
        fr_modes = {
            k: np.sum(W_fr * (dfs[k].to_numpy() * V_fr), axis=1) * r_th
            for k in ["taker", "chase", "walk", "adapt", "ideal"]
        }
        fr_bm = np.sum(W_fr * (dfs["bm"].to_numpy() * V_fr), axis=1)
        report_four_mode_portfolio(f"{rname} [ALL-15 FISHER-RAO CAPPED + RICCI]", fr_modes, fr_bm, horizon, dfs["taker"].shape[1], args.target_ann_vol, ex_str)

        # UNSEEN10-ONLY Fisher-Rao Capped
        un_cols = [c for c in dfs["taker"].columns if c not in train_syms]
        if len(un_cols) >= 2:
            _, uW, uV = fisher_rao_capped_allocator(dfs["taker"][un_cols].to_numpy(), eta_fr=0.20, w_floor=0.03, w_cap=max(0.20, args.w_cap), shrink_uniform=0.15)
            u_modes = {k: np.sum(uW * (dfs[k][un_cols].to_numpy() * uV), axis=1) * r_th for k in ["taker", "chase", "walk", "adapt", "ideal"]}
            u_bm = np.sum(uW * (dfs["bm"][un_cols].to_numpy() * uV), axis=1)
            report_four_mode_portfolio(f"{rname} [UNSEEN10-ONLY FISHER-RAO CAPPED]", u_modes, u_bm, horizon, len(un_cols), args.target_ann_vol)

        if rname == "MACRO_00_14_UTC":
            saved_ts_engine = {"index": idx_c, "modes": fr_modes, "bm": fr_bm}

    # MASTER DUAL-ENGINE SYNTHESIS (Engine A: TS h=24 x Super-Engine B: Multi-Scale Spectral CS!)
    if args.cs_returns_paths and saved_ts_engine:
        df_cs = load_and_blend_cs_engines(args.cs_returns_paths, mode=mode)
        if not df_cs.empty:
            df_ts = pd.DataFrame(
                {**saved_ts_engine["modes"], "bm": saved_ts_engine["bm"]},
                index=saved_ts_engine["index"],
            ).sort_index()
            cs_idx = df_cs.index
            k_map = [("taker", "cs_taker"), ("chase", "cs_chase"), ("walk", "cs_walk"), ("adapt", "cs_adapt"), ("ideal", "cs_ideal2")]
            A_m, B_m = {}, {}
            for kt, kc in k_map:
                if mode == "market":
                    A_m[kt] = df_ts[kt].cumsum().reindex(cs_idx, method="ffill").fillna(0.0).diff().fillna(0.0).to_numpy()
                    B_m[kt] = df_cs[kc].to_numpy()
                else:
                    ml = min(len(df_ts), len(df_cs))
                    A_m[kt] = df_ts[kt].to_numpy()[:ml]
                    B_m[kt] = df_cs[kc].to_numpy()[:ml]

            if mode == "market":
                bm_s = df_ts["bm"].cumsum().reindex(cs_idx, method="ffill").fillna(0.0).diff().fillna(0.0).to_numpy()
                eff_h = max(horizon, int(round((cs_idx[1] - cs_idx[0]).total_seconds() / 3600.0))) if len(cs_idx) > 2 else horizon
            else:
                bm_s = df_ts["bm"].to_numpy()[: len(A_m["walk"])]
                eff_h = horizon

            rho_ab = float(np.corrcoef(A_m["walk"], B_m["walk"])[0, 1]) if (np.std(A_m["walk"]) > 1e-12 and np.std(B_m["walk"]) > 1e-12) else 0.0
            sa = pd.Series(A_m["walk"]).rolling(24, min_periods=5).std().shift(1).bfill().clip(lower=1e-4).to_numpy()
            sb = pd.Series(B_m["walk"]).rolling(24, min_periods=5).std().shift(1).bfill().clip(lower=1e-4).to_numpy()
            wa = (1.0 / sa) / ((1.0 / sa) + (1.0 / sb))
            wb = 1.0 - wa
            dual_modes = {k: wa * A_m[k] + wb * B_m[k] for k in ["taker", "chase", "walk", "adapt", "ideal"]}
            report_four_mode_portfolio(
                f"MASTER DUAL-ENGINE ORTHOGONAL PORTFOLIO (TS h={horizon} x Multi-Scale CS[{len(args.cs_returns_paths)}])",
                dual_modes, bm_s, eff_h, len(items), args.target_ann_vol,
                extra=f"[rho_AB={rho_ab:+.3f}, mean_wA={np.mean(wa):.2f}]",
            )


if __name__ == "__main__":
    main()
