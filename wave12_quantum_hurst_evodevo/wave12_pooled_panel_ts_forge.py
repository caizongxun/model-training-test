"""
Wave 12 Step 1 (Engine A): Pooled 5-Coin Market-Residualized Panel TS Forge & DSR Integrator
============================================================================================
Fixes Wave 11's StrictPass=0/22 single-coin sample starvation:
  - Evolves & validates 6-Organ cortical brains on MARKET-RESIDUALIZED returns across 5
    institutional coins simultaneously, pooling validation returns into a single 5x-larger
    statistical sample for DSR & CSCV PBO!
  - Directly outputs `wave12_*_ts_champion_bundle.json` with explicit `gate_mode` so the
    Master Auditor automatically MUTES Engine A if `STRICT_PASS` is not achieved!
"""
import argparse, json, time
from pathlib import Path
from typing import Dict, Tuple
import numpy as np

from wave12_quantum_hurst_lib import (
    CONT_KEYS, ELITE_ORGANS, CorticalThermoGenome, compute_cscv_pbo,
    compute_deflated_sharpe_ratio, crossover_genomes, develop_and_run_cortical_brain,
    eval_tranche_carry_alpha, load_modality_split_full, make_synthetic_wave12_world,
    mutate_genome, random_genome,
)

INSTITUTIONAL_TRAIN_5 = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "LINKUSDT"]

def selectivity_bin(raw_fire_rate: float) -> int:
    if raw_fire_rate < 0.28: return 0
    if raw_fire_rate < 0.50: return 1
    if raw_fire_rate < 0.75: return 2
    return 3

def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 12 Engine A: Pooled Market-Residualized Panel TS Forge")
    parser.add_argument("--mode", choices=["synthetic", "market"], default="market")
    parser.add_argument("--train-symbols", nargs="+", default=INSTITUTIONAL_TRAIN_5)
    parser.add_argument("--interval", type=str, default="1h"); parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um")
    parser.add_argument("--ext-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_ext")
    parser.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/wave12_quantum_hurst/engine_a_ts")
    parser.add_argument("--max-bars", type=int, default=26000); parser.add_argument("--train-frac", type=float, default=0.55); parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--n-init-per-organ", type=int, default=3); parser.add_argument("--n-evo-steps", type=int, default=60)
    parser.add_argument("--min-val-dsr", type=float, default=0.55); parser.add_argument("--use-positioning", action="store_true")
    parser.add_argument("--fee-bps", type=float, default=5.0); parser.add_argument("--seed", type=int, default=1242)
    args = parser.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(args.seed)
    horizon = 1 if args.mode == "synthetic" else args.horizon
    tag = "wave12_synthetic" if args.mode == "synthetic" else f"wave12_5coin_pos_{args.interval}_h{horizon}"

    raw_worlds = {}
    if args.mode == "synthetic":
        syn = make_synthetic_wave12_world(n_bars=3400, n_coins=8, seed=1201)
        for k in ["SYN_0", "SYN_1", "SYN_2", "SYN_3"]: raw_worlds[k] = syn[k][:4]
    else:
        for sym in args.train_symbols:
            if not (Path(args.data_dir) / f"{sym}_{args.interval}.parquet").exists(): continue
            Xp, Xz, r, ff, *_ = load_modality_split_full(Path(args.data_dir), Path(args.ext_dir), sym, args.interval, horizon, args.use_positioning)
            if args.max_bars > 0 and len(Xp) > args.max_bars: Xp, Xz, r, ff = Xp[-args.max_bars:], Xz[-args.max_bars:], r[-args.max_bars:], ff[-args.max_bars:]
            raw_worlds[sym] = (Xp, Xz, r, ff)

    coins = list(raw_worlds.keys()); min_T = min(len(raw_worlds[c][0]) for c in coins)
    # Market-Residualized returns across the 5 training coins (strips common market beta during training!)
    mkt_mean = np.mean([raw_worlds[c][2][-min_T:] for c in coins], axis=0)
    worlds = {c: (raw_worlds[c][0][-min_T:], raw_worlds[c][1][-min_T:], raw_worlds[c][2][-min_T:] - 0.85 * mkt_mean, raw_worlds[c][3][-min_T:]) for c in coins}
    tr_end = int(min_T * args.train_frac); val_end = int(min_T * (args.train_frac + args.val_frac))
    print(f"[W12-ENG-A] tag={tag} coins={coins} T={min_T} | TRAIN=[0:{tr_end-horizon}] VAL=[{tr_end}:{val_end-horizon}]")

    archive: Dict[Tuple[str, int], dict] = {}; eval_count = 0; trial_srs = []; t0 = time.time()
    def eval_tr(g: CorticalThermoGenome) -> bool:
        nonlocal eval_count; eval_count += 1; fits, fires, shs = [], [], []
        for c in coins:
            Xp, Xz, r, ff = worlds[c]; p, diag = develop_and_run_cortical_brain(g, Xp[: tr_end - horizon], Xz[: tr_end - horizon], r[: tr_end - horizon], ff[: tr_end - horizon], horizon)
            warm = min(g.infant_bars, (tr_end - horizon) // 3)
            m = eval_tranche_carry_alpha(p[warm:], r[warm : tr_end - horizon], ff[warm : tr_end - horizon], horizon, g.gp_rate, args.fee_bps)
            fits.append(float(m["alpha_fitness"])); fires.append(float(diag["raw_fire_rate"])); shs.append(float(m["tranche_ann_ash"]))
        trial_srs.append(float(np.mean(shs)) / np.sqrt(8760.0 / float(horizon)))
        tf = 0.70 * float(np.mean(fits)) + 0.30 * float(np.min(fits)); niche = (g.sensory_organ, selectivity_bin(float(np.mean(fires))))
        if niche not in archive or tf > archive[niche]["train_fit"]:
            archive[niche] = {"niche": f"{niche[0]}_B{niche[1]}", "genome": g.to_dict(), "train_fit": round(tf, 5)}
            return True
        return False

    for org in ELITE_ORGANS:
        for k in range(args.n_init_per_organ):
            eval_tr(random_genome(rng, f"init_{org}_{k}", forced_organ=org, theta_hint=[0.64, 0.42, 0.18][k % 3]))
    for step in range(args.n_evo_steps):
        elites = list(archive.values()); kt = min(3, len(elites))
        i1 = max(rng.choice(len(elites), size=kt, replace=False), key=lambda i: elites[i]["train_fit"])
        if rng.random() < 0.35 and len(elites) >= 2:
            i2 = max(rng.choice(len(elites), size=kt, replace=False), key=lambda i: elites[i]["train_fit"])
            cand = mutate_genome(crossover_genomes(CorticalThermoGenome.from_dict(elites[i1]["genome"]), CorticalThermoGenome.from_dict(elites[i2]["genome"]), rng, f"cx_{step}"), rng, f"cx_{step}", 0.20, 0.08)
        else:
            cand = mutate_genome(CorticalThermoGenome.from_dict(elites[i1]["genome"]), rng, f"mut_{step}", 0.45, 0.12)
        eval_tr(cand)
        if (step + 1) % max(1, args.n_evo_steps // 3) == 0:
            print(f"  [W12-TS {step+1:2d}/{args.n_evo_steps}] niches={len(archive):2d}/24 | best_fit={max(v['train_fit'] for v in archive.values()):+.4f} | {time.time()-t0:.1f}s")

    # Pooled Panel Validation (5x larger sample size for DSR & CSCV PBO!)
    val_recs, cscv_cols = [], []
    for item in archive.values():
        g = CorticalThermoGenome.from_dict(item["genome"]); pooled_arrs, shs, hmins, betas = [], [], [], []
        for c in coins:
            Xp, Xz, r, ff = worlds[c]; p_tv, _ = develop_and_run_cortical_brain(g, Xp[:val_end], Xz[:val_end], r[:val_end], ff[:val_end], horizon)
            vs = slice(tr_end, val_end - horizon); vm = eval_tranche_carry_alpha(p_tv[vs], r[vs], ff[vs], horizon, g.gp_rate, args.fee_bps)
            pooled_arrs.append(vm["tr_alpha_arr"]); shs.append(float(vm["tranche_ann_ash"])); hmins.append(min(float(vm["mean_h1_a5"]), float(vm["mean_h2_a5"]))); betas.append(float(vm["mean_abs_beta"]))
        # Concatenate across all 5 residualized coins for pooled DSR (5x statistical degrees of freedom!)
        pooled_concat = np.concatenate(pooled_arrs)
        ml = min(len(a) for a in pooled_arrs); cscv_cols.append(np.mean([a[:ml] for a in pooled_arrs], axis=0))
        dsr = compute_deflated_sharpe_ratio(pooled_concat, n_trials=eval_count, trial_sr_var=float(np.var(trial_srs)))
        val_recs.append({"niche": item["niche"], "genome": g, "val_sh": round(float(np.mean(shs)), 3), "val_hmin": round(float(np.mean(hmins)), 2), "val_dsr": round(dsr, 4), "val_beta": round(float(np.mean(betas)), 3)})

    pbo = compute_cscv_pbo(np.column_stack([c[:min(len(x) for x in cscv_cols)] for c in cscv_cols]), n_blocks=10)
    val_recs.sort(key=lambda x: x["val_sh"], reverse=True)
    strict = [r for r in val_recs if r["val_sh"] > 0.15 and r["val_dsr"] >= args.min_val_dsr and r["val_beta"] <= 0.16][:4]
    gate_mode = "STRICT_POOLED_DSR_PASS" if strict else "MUTED_FALLBACK_ZERO_WEIGHT"
    selected = strict if strict else val_recs[:1]
    w_prec = np.array([max(0.05, r["val_sh"] + 0.5) for r in selected]); w_prec /= np.sum(w_prec)
    mean_gp = float(np.dot(w_prec, [r["genome"].gp_rate for r in selected]))
    print(f"=== WAVE 12 ENGINE A POOLED VALIDATION (Gate={gate_mode}, Pass={len(strict)}/{len(val_recs)}, PBO={pbo:.3f}) ===")
    for i, r in enumerate(selected):
        print(f"  #{i+1} [{r['niche']:18s}] VAL sh={r['val_sh']:+5.2f} hmin={r['val_hmin']:+5.1f} DSR={r['val_dsr']:.3f} | {r['genome'].structural_signature()}")

    bundle = {"tag": tag, "mode": args.mode, "interval": args.interval, "horizon": horizon, "fee_bps": args.fee_bps, "use_positioning": bool(args.use_positioning), "gate_mode": gate_mode, "val_pbo": pbo, "train_symbols": coins, "precision_weights": w_prec.tolist(), "mean_gp_rate": mean_gp, "max_bars": args.max_bars, "train_frac": args.train_frac, "val_frac": args.val_frac, "genomes": [r["genome"].to_dict() for r in selected]}
    (out_dir / f"{tag}_ts_champion_bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"[DONE] Saved Wave 12 Engine A bundle to {out_dir}")

if __name__ == "__main__":
    main()
