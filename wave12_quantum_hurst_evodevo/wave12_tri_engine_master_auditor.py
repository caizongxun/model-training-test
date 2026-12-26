"""
Wave 12 Step 4: Master Tri-Engine Synthesis + 4-Factor Empirical Crash Shield
                + Thermodynamic EPR (TUR) Q5 Leverage Multiplier + Hard Fallback Mute
=====================================================================================
  1) Uses balanced ALL_DAY_4TRANCHE (removes 00/14 UTC single-year overfit!).
  2) Applies 4-Factor Crash Shield (RealizedVol + TakerVarComp + Topo_H0 + Quantum S_VN).
  3) Applies Thermodynamic EPR (TUR) dynamic leverage (0.45x in Q2/Q3 chop, 1.35x in Q5 cascade!).
  4) HARD FALLBACK MUTE: if Engine A's `gate_mode` contains `MUTED` or `FALLBACK`, automatically
     mutes Engine A to 0% weight so failed validations NEVER drag down Engines B & C!
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

from wave12_quantum_hurst_lib import (
    CorticalThermoGenome, apply_fast_ewma_target_vol, compute_efe_aci_signal,
    compute_epr_tur_gate, compute_four_factor_crash_shield, compute_thermo_tur_leverage,
    develop_and_run_cortical_brain, eval_single_phase_carry_alpha,
    fisher_rao_capped_allocator, load_modality_split_full, make_synthetic_wave12_world,
)

ALL_15_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT", "DOTUSDT", "UNIUSDT", "NEARUSDT", "ARBUSDT", "OPUSDT"]

def block_boot_pval(arr: np.ndarray, block_len: int = 8, n_boot: int = 800, seed: int = 42) -> float:
    n = len(arr)
    if n < 20: return 1.0
    rng = np.random.default_rng(seed); nb = int(np.ceil(n / block_len))
    return float(np.mean([float(np.mean(arr[np.concatenate([(np.arange(s, s + block_len) % n) for s in rng.integers(0, n, size=nb)])[:n]])) <= 0.0 for _ in range(n_boot)]))

def report_stats(label: str, r5: np.ndarray, r2: np.ndarray, bm: np.ndarray, horizon: int) -> None:
    ppy = 8760.0 / float(horizon); beta = float(np.cov(r5, bm)[0, 1] / (np.var(bm) + 1e-12)) if len(r5) > 15 else 0.0
    a5 = r5 - beta * bm; a2 = r2 - beta * bm
    sh5 = float(np.mean(a5) / (np.std(a5) + 1e-12) * np.sqrt(ppy)); sh2 = float(np.mean(a2) / (np.std(a2) + 1e-12) * np.sqrt(ppy))
    t5 = float(np.mean(a5) / ((np.std(a5) + 1e-12) / np.sqrt(len(a5)))); bp5 = block_boot_pval(a5, 8); bp2 = block_boot_pval(a2, 8)
    eq5 = np.cumsum(r5); dd5 = float(np.min(eq5 - np.maximum.accumulate(np.concatenate([[0.0], eq5]))[1:]))
    print(f"  {label:44s} | cum5={np.sum(r5):+7.4f} | b={beta:+.3f} | @5bps sh={sh5:+.3f} (t={t5:+.2f}, p={bp5:.4f}) | @2bps sh={sh2:+.3f} (p={bp2:.4f}) | dd5={dd5:.4f}")

def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 12 Master Quantum-Hurst-Thermo Tri-Engine Auditor")
    parser.add_argument("--ts-bundle-path", type=str, default="")
    parser.add_argument("--engine-b-path", type=str, default=""); parser.add_argument("--engine-c-path", type=str, default="")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um")
    parser.add_argument("--ext-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_ext")
    parser.add_argument("--transfer-test-bars", type=int, default=7800); parser.add_argument("--fee-bps", type=float, default=5.0)
    parser.add_argument("--gp-override", type=float, default=-1.0); parser.add_argument("--w-cap", type=float, default=0.16)
    parser.add_argument("--target-ann-vol", type=float, default=0.10); parser.add_argument("--use-efe-aci", action="store_true")
    parser.add_argument("--mode", choices=["synthetic", "market"], default="market")
    args = parser.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    has_ts = bool(args.ts_bundle_path and Path(args.ts_bundle_path).exists())
    bundle = json.loads(Path(args.ts_bundle_path).read_text(encoding="utf-8")) if has_ts else None
    mode = bundle["mode"] if bundle else args.mode
    horizon = int(bundle["horizon"]) if bundle else (1 if mode == "synthetic" else 24)
    max_bars = int(bundle.get("max_bars", 26000)) if bundle else 26000

    if mode == "synthetic":
        syn = make_synthetic_wave12_world(n_bars=3400, n_coins=8, seed=1201); items = [(k, *syn[k][:7]) for k in syn.keys()]; eval_len = 1000
    else:
        items = []; eval_len = args.transfer_test_bars
        for sym in ALL_15_SYMBOLS:
            if not (Path(args.data_dir) / f"{sym}_1h.parquet").exists(): continue
            Xp, Xz, r, ff, ohlc, ts, hrs, _ = load_modality_split_full(Path(args.data_dir), Path(args.ext_dir), sym, "1h", horizon, True)
            if len(Xp) < eval_len + 2500: continue
            if max_bars > 0 and len(Xp) > max_bars: Xp, Xz, r, ff, ohlc, ts, hrs = Xp[-max_bars:], Xz[-max_bars:], r[-max_bars:], ff[-max_bars:], ohlc[-max_bars:], ts[-max_bars:], hrs[-max_bars:]
            items.append((sym, Xp, Xz, r, ff, ohlc, ts, hrs))

    # Build 4-Factor Crash Shield & Thermodynamic EPR (TUR) Leverage Multiplier across the 15-coin panel
    r1_d, imb_d, epr_d, bm_d = {}, {}, {}, {}
    for sym, Xp, Xz, r, ff, ohlc, ts, hrs in items:
        idx_ts = pd.to_datetime(ts, utc=True) if mode == "market" else np.arange(len(Xp))
        r1_d[sym] = pd.Series(np.diff(np.log(np.clip(ohlc[:, 3], 1e-8, None)), prepend=np.log(np.clip(ohlc[0, 3], 1e-8, None))), index=idx_ts)
        imb_d[sym] = pd.Series(Xp[:, 4], index=idx_ts); epr_d[sym] = pd.Series(compute_epr_tur_gate(Xp, Xz), index=idx_ts)
        bm_d[sym] = pd.Series(r, index=idx_ts)
    df_r1 = pd.DataFrame(r1_d).dropna(how="all").fillna(0.0); df_imb = pd.DataFrame(imb_d).reindex(df_r1.index).fillna(0.0); df_epr = pd.DataFrame(epr_d).reindex(df_r1.index).fillna(0.5)
    shield_arr, sh_diag = compute_four_factor_crash_shield(df_r1.to_numpy(), df_imb.to_numpy())
    tur_mult_arr = compute_thermo_tur_leverage(df_epr.mean(axis=1).to_numpy(), win=720)
    shield_ser = pd.Series(shield_arr, index=df_r1.index); tur_ser = pd.Series(tur_mult_arr, index=df_r1.index)

    engines = []; base_idx = None; eff_h = horizon; bench_s = None
    ts_muted = False
    if bundle is not None:
        gate_m = str(bundle.get("gate_mode", "STRICT_PASS"))
        ts_muted = ("MUTED" in gate_m) or ("FALLBACK" in gate_m)
        genomes = [CorticalThermoGenome.from_dict(g) for g in bundle["genomes"]]
        weights = np.array(bundle.get("precision_weights", [1.0] * len(genomes)), dtype=np.float64); weights /= np.sum(weights)
        gp_rate = args.gp_override if args.gp_override > 0 else float(bundle.get("mean_gp_rate", 0.35))
        tr_frac = float(bundle.get("train_frac", 0.55)); val_frac = float(bundle.get("val_frac", 0.15))
        k_tr = min(4, max(1, horizon)); offs_4 = sorted(set([int(round(j * horizon / k_tr)) % horizon for j in range(k_tr)]))
        n5_d, n2_d, bm_ts = {}, {}, {}
        for sym, Xp, Xz, r, ff, ohlc, ts, hrs in items:
            T_c = len(Xp); ev_start = T_c - eval_len; tr_end = int(T_c * tr_frac); val_end = min(ev_start, int(T_c * (tr_frac + val_frac)))
            m_ps = []
            for g in genomes:
                pf, _ = develop_and_run_cortical_brain(g, Xp, Xz, r, ff, horizon)
                sd = float(np.std(pf[tr_end:val_end])) + 1e-6 if val_end > tr_end + 50 else float(np.std(pf[:ev_start])) + 1e-6
                m_ps.append(np.clip(pf / sd, -3.0, 3.0))
            P_mat = np.column_stack(m_ps)
            p_sig = compute_efe_aci_signal(P_mat, weights, r, ff, horizon)[0] if args.use_efe_aci else (P_mat @ weights)
            res = [eval_single_phase_carry_alpha(p_sig[ev_start:], r[ev_start:], ff[ev_start:], horizon, gp_rate, args.fee_bps, phase_offset=o, continuous_aim=args.use_efe_aci) for o in offs_4]
            ml = min(len(x["net5_arr"]) for x in res); idx_p = pd.to_datetime(ts[ev_start : ev_start + ml * horizon : horizon], utc=True) if mode == "market" else np.arange(ml)
            n5_d[sym] = pd.Series(np.mean([x["net5_arr"][:ml] for x in res], axis=0), index=idx_p[:ml])
            n2_d[sym] = pd.Series(np.mean([x["net2_arr"][:ml] for x in res], axis=0), index=idx_p[:ml])
            bm_ts[sym] = pd.Series(np.mean([x["rh_arr"][:ml] for x in res], axis=0), index=idx_p[:ml])
        df5 = pd.DataFrame(n5_d).dropna(how="all").fillna(0.0); df2 = pd.DataFrame(n2_d).reindex(df5.index).fillna(0.0); dfb = pd.DataFrame(bm_ts).reindex(df5.index).fillna(0.0)
        sh_ts = shield_ser.reindex(df5.index, method="ffill").fillna(1.0).to_numpy()
        _, W_fr, V_fr = fisher_rao_capped_allocator(df5.to_numpy(), eta_fr=0.20, w_floor=0.02, w_cap=args.w_cap, shrink_uniform=0.15)
        engA_5 = pd.Series(np.sum(W_fr * (df5.to_numpy() * V_fr), axis=1) * sh_ts, index=df5.index)
        engA_2 = pd.Series(np.sum(W_fr * (df2.to_numpy() * V_fr), axis=1) * sh_ts, index=df5.index)
        bench_s = pd.Series(np.sum(W_fr * (dfb.to_numpy() * V_fr), axis=1), index=df5.index); base_idx = df5.index
        print(f"\n=== WAVE 12 MASTER AUDIT (4-Factor Shield={sh_diag}, EngineA_Gate={gate_m}, Muted={ts_muted}) ===")
        report_stats("Engine A Only (TS ALL_DAY_4TRANCHE)", engA_5.to_numpy(), engA_2.to_numpy(), bench_s.to_numpy(), horizon)
        if not ts_muted:
            engines.append(("A", engA_5, engA_2))
    else:
        print(f"\n=== WAVE 12 MASTER AUDIT (4-Factor Shield={sh_diag}, Engine B+C Mode) ===")

    for ename, pstr, c5, c2 in [("B", args.engine_b_path, "engB_net5", "engB_net2"), ("C", args.engine_c_path, "engC_net5", "engC_net2")]:
        if pstr and Path(pstr).exists():
            p = Path(pstr); df_e = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
            if mode == "market": df_e["timestamp"] = pd.to_datetime(df_e["timestamp"], utc=True)
            df_e = df_e.set_index("timestamp").sort_index(); engines.append((ename, df_e[c5], df_e[c2]))
            if base_idx is None or len(df_e) < len(base_idx):
                base_idx = df_e.index
                if mode == "market" and len(base_idx) > 2: eff_h = max(eff_h, int(round((base_idx[1] - base_idx[0]).total_seconds() / 3600.0)))
            if bench_s is None and "ew_bench" in df_e.columns: bench_s = df_e["ew_bench"]

    assert len(engines) >= 1, "No active engines passed validation gate!"
    aligned_5, aligned_2 = {}, {}
    for ename, s5, s2 in engines:
        if mode == "market" and len(s5) != len(base_idx):
            aligned_5[ename] = s5.cumsum().reindex(base_idx, method="ffill").fillna(0.0).diff().fillna(0.0).to_numpy()
            aligned_2[ename] = s2.cumsum().reindex(base_idx, method="ffill").fillna(0.0).diff().fillna(0.0).to_numpy()
        else:
            ml = min(len(base_idx), len(s5)); aligned_5[ename] = s5.to_numpy()[:ml]; aligned_2[ename] = s2.to_numpy()[:ml]
    ml_all = min(len(v) for v in aligned_5.values())
    for k in aligned_5: aligned_5[k] = aligned_5[k][:ml_all]; aligned_2[k] = aligned_2[k][:ml_all]
    bm_al = (bench_s.cumsum().reindex(base_idx, method="ffill").fillna(0.0).diff().fillna(0.0).to_numpy()[:ml_all]) if (mode == "market" and len(bench_s) != len(base_idx)) else bench_s.to_numpy()[:ml_all]
    tur_al = tur_ser.reindex(base_idx[:ml_all], method="ffill").fillna(1.0).to_numpy()

    names = [e[0] for e in engines]
    for nm in names:
        if nm != "A": report_stats(f"Engine {nm} Only (h={eff_h}, Unscaled)", aligned_5[nm], aligned_2[nm], bm_al, eff_h)
    if len(names) >= 2:
        print("\n--- Cross-Engine Correlation Matrix (@5bps Taker) ---")
        print(pd.DataFrame({f"Eng_{nm}": aligned_5[nm] for nm in names}).corr().round(3).to_string())

    hl_p = max(3.0, (14.0 * 24.0) / float(max(1, eff_h)))
    inv_vols = [1.0 / pd.Series(aligned_5[nm]).ewm(halflife=hl_p, min_periods=4).std().shift(1).bfill().clip(lower=1e-4).to_numpy() for nm in names]
    iv_sum = np.sum(inv_vols, axis=0); comb5 = np.zeros(ml_all); comb2 = np.zeros(ml_all)
    for k, nm in enumerate(names):
        wk = inv_vols[k] / iv_sum; comb5 += wk * aligned_5[nm]; comb2 += wk * aligned_2[nm]

    print(f"\n=== FINAL WAVE 12 {len(names)}-ENGINE ZERO-BETA PORTFOLIO (h={eff_h}, periods={ml_all}) ===")
    report_stats("SYNTHESIS [UNSCALED RAW]", comb5, comb2, bm_al, eff_h)
    report_stats("SYNTHESIS [+ THERMO_EPR (TUR) LEVERAGE]", comb5 * tur_al, comb2 * tur_al, bm_al, eff_h)
    sc5, lev5 = apply_fast_ewma_target_vol(comb5 * tur_al, horizon=eff_h, target_ann_vol=args.target_ann_vol, halflife_days=14.0)
    sc2, _ = apply_fast_ewma_target_vol(comb2 * tur_al, horizon=eff_h, target_ann_vol=args.target_ann_vol, halflife_days=14.0)
    report_stats(f"SYNTHESIS [+ TUR + 14d-EWMA {args.target_ann_vol*100:.0f}%Vol]", sc5, sc2, bm_al, eff_h)
    print(f"  [Diagnostics] avg_lev={np.mean(lev5):.2f}x | mean_weights=" + ", ".join([f"Eng_{nm}:{np.mean(inv_vols[k]/iv_sum)*100:.1f}%" for k, nm in enumerate(names)]))

if __name__ == "__main__":
    main()
