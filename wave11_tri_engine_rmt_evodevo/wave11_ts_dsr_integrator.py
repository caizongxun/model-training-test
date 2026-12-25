"""
Wave 11 Step 2 (Engine A Integrator): Hard Two-Half Symmetry + Search-Aware DSR + CSCV PBO Gate
===============================================================================================
"""
import argparse, json
from pathlib import Path
import numpy as np

from wave11_rmt_statarb_lib import (
    CorticalThermoGenome, compute_cscv_pbo, compute_deflated_sharpe_ratio,
    compute_efe_aci_signal, develop_and_run_cortical_brain, eval_tranche_carry_alpha,
    load_modality_split_full, make_synthetic_wave11_world,
)

def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 11 Hard-Symmetry DSR & CSCV PBO Integrator")
    parser.add_argument("--atlas-path", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um")
    parser.add_argument("--ext-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_ext")
    parser.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/wave11_tri_engine/integrated")
    parser.add_argument("--corr-cutoff", type=float, default=0.65); parser.add_argument("--max-members", type=int, default=5)
    parser.add_argument("--min-val-alpha", type=float, default=0.0); parser.add_argument("--min-val-hmin", type=float, default=-3.0)
    parser.add_argument("--min-val-dsr", type=float, default=0.55); parser.add_argument("--min-val-trades", type=int, default=40)
    parser.add_argument("--max-val-beta", type=float, default=0.16)
    args = parser.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    atlas = json.loads(Path(args.atlas_path).read_text(encoding="utf-8"))
    tag = atlas["tag"]; mode = atlas["mode"]; horizon = int(atlas["horizon"]); fee_bps = float(atlas["fee_bps"])
    tr_frac = float(atlas["splits"]["train_frac"]); val_frac = float(atlas["splits"]["val_frac"])
    n_trials = int(atlas.get("n_total_trials", len(atlas["species"]))); trial_sr_var = float(atlas.get("trial_sr_var", 0.02))

    coin_data = {}
    if mode == "synthetic":
        syn = make_synthetic_wave11_world(n_bars=3400, n_coins=8, seed=1101)
        for k in atlas["train_symbols"]: coin_data[k] = syn[k]
    else:
        max_bars = int(atlas["splits"]["max_bars"])
        for sym in atlas["train_symbols"]:
            if not (Path(args.data_dir) / f"{sym}_{atlas['interval']}.parquet").exists(): continue
            Xp, Xz, r, ff, ohlc, ts, hrs, rcp = load_modality_split_full(Path(args.data_dir), Path(args.ext_dir), sym, atlas["interval"], horizon, bool(atlas["use_positioning"]))
            if max_bars > 0 and len(Xp) > max_bars: Xp, Xz, r, ff, ohlc, ts, hrs, rcp = Xp[-max_bars:], Xz[-max_bars:], r[-max_bars:], ff[-max_bars:], ohlc[-max_bars:], ts[-max_bars:], hrs[-max_bars:], rcp[-max_bars:]
            coin_data[sym] = (Xp, Xz, r, ff, ohlc, ts, hrs, rcp)

    coins = list(coin_data.keys()); primary = coins[0]; min_tr_use = min(args.min_val_trades, 25 if mode == "synthetic" else args.min_val_trades)
    val_recs = []; cscv_cols = []
    for sp in atlas["species"]:
        g = CorticalThermoGenome.from_dict(sp["genome"])
        fits, alphas, betas, tr_shs, nacts, h_mins, tr_arrs = [], [], [], [], [], [], []; prim_vp = None
        for sym in coins:
            Xp, Xz, r, ff, *_ = coin_data[sym]; tr_end = int(len(Xp) * tr_frac); val_end = int(len(Xp) * (tr_frac + val_frac))
            p_tv, _ = develop_and_run_cortical_brain(g, Xp[:val_end], Xz[:val_end], r[:val_end], ff[:val_end], horizon=horizon)
            vs = slice(tr_end, val_end - horizon); vm = eval_tranche_carry_alpha(p_tv[vs], r[vs], ff[vs], horizon=horizon, gp_rate=g.gp_rate, fee_bps=fee_bps)
            fits.append(float(vm["alpha_fitness"])); alphas.append(float(vm["avg_ph_alpha5_bps"])); betas.append(float(vm["mean_abs_beta"]))
            tr_shs.append(float(vm["tranche_ann_ash"])); nacts.append(float(vm["mean_n_active"])); h_mins.append(min(float(vm["mean_h1_a5"]), float(vm["mean_h2_a5"]))); tr_arrs.append(vm["tr_alpha_arr"])
            if sym == primary: prim_vp = p_tv[vs]
        ml = min(len(a) for a in tr_arrs); pool_val_ret = np.mean([a[:ml] for a in tr_arrs], axis=0)
        dsr_val = compute_deflated_sharpe_ratio(pool_val_ret, n_trials=n_trials, trial_sr_var=trial_sr_var); cscv_cols.append(pool_val_ret)
        val_recs.append({"niche": sp["niche"], "genome": g, "val_preds": prim_vp, "val": {"val_fit": round(0.65 * float(np.mean(fits)) + 0.35 * float(np.min(fits)), 5), "val_alpha5": round(float(np.mean(alphas)), 3), "val_hmin_a5": round(float(np.mean(h_mins)), 2), "val_n_active": round(float(np.mean(nacts)), 1), "val_tr_ash": round(float(np.mean(tr_shs)), 3), "val_abs_beta": round(float(np.mean(betas)), 3), "val_dsr": round(dsr_val, 4)}})

    ml_c = min(len(c) for c in cscv_cols); pbo_val = compute_cscv_pbo(np.column_stack([c[:ml_c] for c in cscv_cols]), n_blocks=12)
    print(f"[W11-ONTOGENY] Validation Pool CSCV PBO = {pbo_val:.4f} (<0.45 ideal)")
    val_recs.sort(key=lambda x: x["val"]["val_fit"], reverse=True)
    strict_pass = [r for r in val_recs if r["val"]["val_alpha5"] > args.min_val_alpha and r["val"]["val_hmin_a5"] >= args.min_val_hmin and r["val"]["val_dsr"] >= args.min_val_dsr and r["val"]["val_n_active"] >= min_tr_use and r["val"]["val_abs_beta"] <= args.max_val_beta]
    gate_mode = "STRICT_DSR_SYMMETRY_PASS" if strict_pass else "FALLBACK_TOP2_WARNING"
    cands = strict_pass if strict_pass else ([r for r in val_recs if r["val"]["val_n_active"] >= min_tr_use and r["val"]["val_abs_beta"] <= 0.22][:2] or val_recs[:2])
    selected = []
    for rec in cands:
        if len(selected) >= args.max_members: break
        vp = rec["val_preds"]
        if vp is None or np.std(vp) < 1e-8 or any(abs(float(np.corrcoef(vp, sr["val_preds"])[0, 1])) > args.corr_cutoff for sr in selected): continue
        selected.append(rec)
    if not selected: selected = cands[:1]

    print(f"=== ADMITTED {len(selected)} SPECIES (Gate={gate_mode}, StrictPass={len(strict_pass)}/{len(val_recs)}, PBO={pbo_val:.3f}) ===")
    for i, rec in enumerate(selected):
        v = rec["val"]
        print(f"  #{i+1} [{rec['niche']:18s}] VAL a5={v['val_alpha5']:+6.2f} hmin={v['val_hmin_a5']:+5.1f} DSR={v['val_dsr']:.3f} sh={v['val_tr_ash']:+5.2f} | {rec['genome'].structural_signature()}")

    Xp, Xz, rp, ffp, *_ = coin_data[primary]; tr_end = int(len(Xp) * tr_frac); val_end = int(len(Xp) * (tr_frac + val_frac))
    val_sl = slice(tr_end, val_end - horizon); test_sl = slice(val_end, len(Xp))
    norm_streams, raw_scores, gp_rates = [], [], []
    for rec in selected:
        g = rec["genome"]; pf, _ = develop_and_run_cortical_brain(g, Xp, Xz, rp, ffp, horizon=horizon)
        norm_streams.append(np.clip(pf / (float(np.std(pf[val_sl])) + 1e-6), -3.0, 3.0))
        raw_scores.append(max(0.05, float(rec["val"]["val_tr_ash"]) + 0.5)); gp_rates.append(g.gp_rate)
    P_full = np.column_stack(norm_streams); w_prec = np.array(raw_scores); w_prec /= np.sum(w_prec); mean_gp = float(np.dot(w_prec, gp_rates))
    p_efe, _ = compute_efe_aci_signal(P_full, w_prec, rp, ffp, horizon=horizon)
    m_te = eval_tranche_carry_alpha(p_efe[test_sl], rp[test_sl], ffp[test_sl], horizon=horizon, gp_rate=mean_gp, fee_bps=fee_bps, continuous_aim=True)
    print(f"  [LOCKED TEST {primary} W11_EFE_ACI] a5={m_te['avg_ph_alpha5_bps']:+6.2f} sh={m_te['tranche_ann_ash']:+5.2f} t={m_te['tranche_alpha_t']:+.2f} |b|={m_te['mean_abs_beta']:.3f}")

    bundle = {"tag": tag, "mode": mode, "interval": atlas["interval"], "horizon": horizon, "fee_bps": fee_bps, "use_positioning": bool(atlas["use_positioning"]), "gate_mode": gate_mode, "val_pbo": pbo_val, "train_symbols": coins, "precision_weights": w_prec.tolist(), "mean_gp_rate": mean_gp, "max_bars": int(atlas["splits"].get("max_bars", 26000)), "train_frac": tr_frac, "val_frac": val_frac, "genomes": [rec["genome"].to_dict() for rec in selected]}
    (out_dir / f"{tag}_ts_champion_bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"[DONE] Saved Wave 11 TS bundle to {out_dir}")

if __name__ == "__main__":
    main()
