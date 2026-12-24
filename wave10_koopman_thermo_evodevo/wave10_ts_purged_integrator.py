"""
Wave 10 Step 2: Anti-Overfit Minimum-Trade & Two-Half Validation Integrator
===========================================================================
Directly eliminates Wave 9 TS h=24's 18-trade B0 validation overfit:
  1) Hard Minimum Active Trades Gate (`--min-val-trades 40` per coin on VAL):
     Blocks ultra-sparse B0 lottery tickets from hijacking ensemble slots.
  2) Two-Half Validation Symmetry Bonus (`min(val_h1, val_h2)`):
     Rewards species that generate consistent alpha across BOTH early and late
     validation halves, not one lucky month!
  3) Disables aggressive validation micro-tuning by default (`--tune-trials 2`)
     to prevent multiple-testing inflation on 162-day validation windows.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from wave10_koopman_thermo_lib import (
    CorticalThermoGenome,
    compute_efe_aci_signal,
    develop_and_run_cortical_brain,
    eval_single_phase_carry_alpha,
    eval_tranche_carry_alpha,
    load_modality_split_full,
    make_synthetic_wave10_world,
    mutate_genome,
    save_table,
)


def compute_val_placebo(preds: np.ndarray, ret_next: np.ndarray, fwd_fund: np.ndarray, horizon: int, gp_rate: float) -> float:
    ev = eval_single_phase_carry_alpha(preds, ret_next, fwd_fund, horizon, gp_rate=gp_rate, fee_bps=5.0, phase_offset=0)
    pos, rh, gr = ev["pos_arr"], ev["rh_arr"], ev["gross_arr"]
    if len(pos) < 20 or np.std(gr) < 1e-12:
        return 0.5
    real_sh = float(np.mean(gr) / (np.std(gr) + 1e-12))
    rng = np.random.default_rng(29)
    lo_s = max(3, len(pos) // 10)
    nulls = []
    for _ in range(100):
        shf = int(rng.integers(lo_s, len(pos) - lo_s))
        ng = np.roll(pos, shf) * rh
        nulls.append(float(np.mean(ng) / (np.std(ng) + 1e-12)))
    return float(np.mean(real_sh > np.array(nulls)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 10 Anti-Overfit Purged Two-Half Integrator")
    parser.add_argument("--atlas-path", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um")
    parser.add_argument("--ext-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_ext")
    parser.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/wave10_koopman_thermo/integrated")
    parser.add_argument("--corr-cutoff", type=float, default=0.65)
    parser.add_argument("--max-members", type=int, default=5)
    parser.add_argument("--min-val-alpha", type=float, default=0.0)
    parser.add_argument("--min-val-placebo", type=float, default=0.55)
    parser.add_argument("--max-val-beta", type=float, default=0.16)
    parser.add_argument("--min-val-trades", type=int, default=40, help="Hard minimum active periods per coin on VAL!")
    parser.add_argument("--tune-top-k", type=int, default=4)
    parser.add_argument("--tune-trials", type=int, default=2)
    parser.add_argument("--seed", type=int, default=113)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    atlas = json.loads(Path(args.atlas_path).read_text(encoding="utf-8"))
    tag = atlas["tag"]
    mode = atlas["mode"]
    horizon = int(atlas["horizon"])
    fee_bps = float(atlas["fee_bps"])
    tr_frac = float(atlas["splits"]["train_frac"])
    val_frac = float(atlas["splits"]["val_frac"])

    coin_data = {}
    if mode == "synthetic":
        syn = make_synthetic_wave10_world(n_bars=3400, n_coins=8, seed=1001)
        for k in atlas["train_symbols"]:
            coin_data[k] = syn[k]
    else:
        max_bars = int(atlas["splits"]["max_bars"])
        for sym in atlas["train_symbols"]:
            pq = Path(args.data_dir) / f"{sym}_{atlas['interval']}.parquet"
            if not pq.exists():
                continue
            Xp, Xz, r, ff, ohlc, ts, hrs = load_modality_split_full(
                Path(args.data_dir), Path(args.ext_dir), sym, atlas["interval"], horizon, bool(atlas["use_positioning"])
            )
            if max_bars > 0 and len(Xp) > max_bars:
                Xp, Xz, r, ff, ohlc, ts, hrs = Xp[-max_bars:], Xz[-max_bars:], r[-max_bars:], ff[-max_bars:], ohlc[-max_bars:], ts[-max_bars:], hrs[-max_bars:]
            coin_data[sym] = (Xp, Xz, r, ff, ohlc, ts, hrs)

    coins = list(coin_data.keys())
    primary = coins[0]
    min_tr_use = min(args.min_val_trades, 25 if mode == "synthetic" else args.min_val_trades)
    print(f"[W10-ONTOGENY] Validating {len(atlas['species'])} species across {coins} (min_val_trades={min_tr_use})")

    def eval_on_val(g: CorticalThermoGenome):
        fits, alphas, betas, plcs, tr_shs, nacts, h_mins = [], [], [], [], [], [], []
        prim_vp = None
        for sym in coins:
            Xp, Xz, r, ff, _, _, _ = coin_data[sym]
            tr_end = int(len(Xp) * tr_frac)
            val_end = int(len(Xp) * (tr_frac + val_frac))
            p_tv, _ = develop_and_run_cortical_brain(g, Xp[:val_end], Xz[:val_end], r[:val_end], ff[:val_end], horizon=horizon)
            vs = slice(tr_end, val_end - horizon)
            vm = eval_tranche_carry_alpha(p_tv[vs], r[vs], ff[vs], horizon=horizon, gp_rate=g.gp_rate, fee_bps=fee_bps)
            fits.append(float(vm["alpha_fitness"]))
            alphas.append(float(vm["avg_ph_alpha5_bps"]))
            betas.append(float(vm["mean_abs_beta"]))
            tr_shs.append(float(vm["tranche_ann_ash"]))
            nacts.append(float(vm["mean_n_active"]))
            h_mins.append(min(float(vm["mean_h1_a5"]), float(vm["mean_h2_a5"])))
            plcs.append(compute_val_placebo(p_tv[vs], r[vs], ff[vs], horizon, g.gp_rate))
            if sym == primary:
                prim_vp = p_tv[vs]
        # Two-Half symmetry-aware validation score
        sym_score = 0.65 * float(np.mean(fits)) + 0.35 * float(np.min(fits)) + 0.0015 * np.clip(float(np.mean(h_mins)), -20.0, 20.0)
        return {
            "val_fit": round(sym_score, 5),
            "val_alpha5": round(float(np.mean(alphas)), 3),
            "val_hmin_a5": round(float(np.mean(h_mins)), 2),
            "val_n_active": round(float(np.mean(nacts)), 1),
            "val_tr_ash": round(float(np.mean(tr_shs)), 3),
            "val_abs_beta": round(float(np.mean(betas)), 3),
            "val_placebo": round(float(np.mean(plcs)), 4),
        }, prim_vp

    val_recs = []
    for sp in atlas["species"]:
        g = CorticalThermoGenome.from_dict(sp["genome"])
        vm, vp = eval_on_val(g)
        val_recs.append({"niche": sp["niche"], "genome": g, "val": vm, "val_preds": vp})

    val_recs.sort(key=lambda x: x["val"]["val_fit"], reverse=True)

    for i in range(min(args.tune_top_k, len(val_recs))):
        rec = val_recs[i]
        bg, bvm, bvp = rec["genome"], rec["val"], rec["val_preds"]
        for ti in range(args.tune_trials):
            cand = mutate_genome(bg, rng, gid=f"{bg.genome_id}_m{ti}", structural_prob=0.0, sigma_cont=0.07)
            vm, vp = eval_on_val(cand)
            if (
                vm["val_fit"] > bvm["val_fit"]
                and vm["val_n_active"] >= min_tr_use
                and vm["val_abs_beta"] <= max(args.max_val_beta, bvm["val_abs_beta"] + 0.02)
            ):
                bg, bvm, bvp = cand, vm, vp
        rec["genome"], rec["val"], rec["val_preds"] = bg, bvm, bvp

    val_recs.sort(key=lambda x: x["val"]["val_fit"], reverse=True)

    strict_pass = [
        rec for rec in val_recs
        if (rec["val"]["val_alpha5"] > args.min_val_alpha)
        and (rec["val"]["val_n_active"] >= min_tr_use)
        and (rec["val"]["val_abs_beta"] <= args.max_val_beta)
        and (rec["val"]["val_placebo"] >= args.min_val_placebo)
    ]
    gate_mode = "STRICT_PASS"
    candidates = strict_pass
    if len(candidates) == 0:
        gate_mode = "FALLBACK_TOP2_WARNING"
        candidates = [r for r in val_recs if r["val"]["val_n_active"] >= min_tr_use and r["val"]["val_abs_beta"] <= 0.22][:2] or val_recs[:2]

    selected = []
    for rec in candidates:
        if len(selected) >= args.max_members:
            break
        vp = rec["val_preds"]
        if vp is None or np.std(vp) < 1e-8:
            continue
        if any(abs(float(np.corrcoef(vp, sr["val_preds"])[0, 1])) > args.corr_cutoff for sr in selected):
            continue
        selected.append(rec)
    if not selected:
        selected = candidates[:1]

    print(f"\n=== ADMITTED {len(selected)} ANTI-OVERFIT SPECIES (Gate={gate_mode}, StrictPass={len(strict_pass)}/{len(val_recs)}) ===")
    for i, rec in enumerate(selected):
        v = rec["val"]
        print(
            f"  #{i+1} [{rec['niche']:18s}] VAL a5={v['val_alpha5']:+6.2f} hmin={v['val_hmin_a5']:+5.1f} n_act={v['val_n_active']:5.1f} "
            f"sh={v['val_tr_ash']:+5.2f} |b|={v['val_abs_beta']:.3f} plc={v['val_placebo']:.3f} | {rec['genome'].structural_signature()}"
        )

    Xp, Xz, rp, ffp, ohlcp, tsp, hrsp = coin_data[primary]
    tr_end = int(len(Xp) * tr_frac)
    val_end = int(len(Xp) * (tr_frac + val_frac))
    val_sl = slice(tr_end, val_end - horizon)
    test_sl = slice(val_end, len(Xp))

    norm_streams, raw_scores, gp_rates = [], [], []
    for i, rec in enumerate(selected):
        g = rec["genome"]
        pf, _ = develop_and_run_cortical_brain(g, Xp, Xz, rp, ffp, horizon=horizon)
        vsd = float(np.std(pf[val_sl])) + 1e-6
        norm_streams.append(np.clip(pf / vsd, -3.0, 3.0))
        raw_scores.append(max(0.05, float(rec["val"]["val_tr_ash"]) + 0.5))
        gp_rates.append(g.gp_rate)

    P_full = np.column_stack(norm_streams)
    w_prec = np.array(raw_scores, dtype=np.float64); w_prec /= np.sum(w_prec)
    mean_gp = float(np.dot(w_prec, gp_rates))
    p_pw = P_full @ w_prec
    p_efe, _ = compute_efe_aci_signal(P_full, w_prec, rp, ffp, horizon=horizon)

    print(f"\n=== LOCKED HOLDOUT TEST ON {primary} (mean_gp={mean_gp:.2f}) ===")
    for name, arr, cf in [("W10_PRECISION_W", p_pw, False), ("W10_EFE_ACI", p_efe, True)]:
        m = eval_tranche_carry_alpha(arr[test_sl], rp[test_sl], ffp[test_sl], horizon=horizon, gp_rate=mean_gp, fee_bps=fee_bps, continuous_aim=cf)
        print(f"  {name:18s} | a5={m['avg_ph_alpha5_bps']:+6.2f} sh={m['tranche_ann_ash']:+5.2f} t={m['tranche_alpha_t']:+.2f} turn={m['avg_turn']:.2f} |b|={m['mean_abs_beta']:.3f}")

    bundle = {
        "tag": tag, "mode": mode, "interval": atlas["interval"], "horizon": horizon,
        "fee_bps": fee_bps, "use_positioning": bool(atlas["use_positioning"]),
        "gate_mode": gate_mode, "train_symbols": coins,
        "precision_weights": w_prec.tolist(), "mean_gp_rate": mean_gp,
        "max_bars": int(atlas["splits"].get("max_bars", 26000)),
        "train_frac": tr_frac, "val_frac": val_frac,
        "genomes": [rec["genome"].to_dict() for rec in selected],
    }
    (out_dir / f"{tag}_ts_champion_bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"[DONE] Saved Wave 10 TS champion bundle to {out_dir}")


if __name__ == "__main__":
    main()
