"""
Wave 11 Step 1 (Engine A Forge): Institutional 6-Organ ME-MAP-Elites with Honest Trial Ledger
=============================================================================================
"""
import argparse, json, time
from pathlib import Path
from typing import Dict, Tuple
import numpy as np

from wave11_rmt_statarb_lib import (
    CONT_KEYS, ELITE_ORGANS, CorticalThermoGenome, crossover_genomes,
    develop_and_run_cortical_brain, eval_tranche_carry_alpha,
    load_modality_split_full, make_synthetic_wave11_world, mutate_genome, random_genome,
)

INSTITUTIONAL_TRAIN_5 = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "LINKUSDT"]

def selectivity_bin(raw_fire_rate: float) -> int:
    if raw_fire_rate < 0.28: return 0
    if raw_fire_rate < 0.50: return 1
    if raw_fire_rate < 0.75: return 2
    return 3

class DiagonalCMAEmitter:
    def __init__(self, dim: int, sigma0: float = 0.15) -> None:
        self.dim = dim; self.diag_std = np.ones(dim) * sigma0; self.anchor = None; self.mean_u = None; self.stagnant = 0
    def sample(self, archive: Dict, rng: np.random.Generator, gid: str) -> CorticalThermoGenome:
        elites = sorted(archive.values(), key=lambda x: x["sandbox_metrics"]["total_fit"], reverse=True)
        if self.anchor is None or self.stagnant >= 6:
            pick = elites[int(rng.integers(0, min(5, len(elites))))]
            self.anchor = CorticalThermoGenome.from_dict(pick["genome"]); self.mean_u = self.anchor.to_cont_vec()
            self.diag_std = np.ones(self.dim) * 0.13; self.stagnant = 0
        return self.anchor.with_cont_vec(self.mean_u + rng.normal(0.0, 1.0, size=self.dim) * self.diag_std, gid=gid)
    def tell(self, cand: CorticalThermoGenome, improved: bool) -> None:
        if improved:
            u_new = cand.to_cont_vec(); self.mean_u = 0.55 * self.mean_u + 0.45 * u_new
            self.diag_std = np.clip(0.80 * self.diag_std + 0.25 * (np.abs(u_new - self.mean_u) + 0.025), 0.03, 0.26)
            self.anchor = cand; self.stagnant = 0
        else:
            self.diag_std = np.clip(self.diag_std * 0.94, 0.03, 0.26); self.stagnant += 1

def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 11 Trial-Ledger 6-Organ Phylogeny Forge")
    parser.add_argument("--mode", choices=["synthetic", "market"], default="market")
    parser.add_argument("--train-symbols", nargs="+", default=INSTITUTIONAL_TRAIN_5)
    parser.add_argument("--interval", type=str, default="1h")
    parser.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um")
    parser.add_argument("--ext-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_ext")
    parser.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/wave11_tri_engine")
    parser.add_argument("--horizon", type=int, default=24); parser.add_argument("--max-bars", type=int, default=26000)
    parser.add_argument("--train-frac", type=float, default=0.55); parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--n-init-per-organ", type=int, default=3); parser.add_argument("--n-evo-steps", type=int, default=72)
    parser.add_argument("--use-positioning", action="store_true"); parser.add_argument("--fee-bps", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=1142)
    args = parser.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(args.seed)
    sandbox_worlds = []
    if args.mode == "synthetic":
        syn = make_synthetic_wave11_world(n_bars=3400, n_coins=8, seed=1101); horizon = 1; tag = "wave11_synthetic"
        for k in ["SYN_0", "SYN_1", "SYN_2", "SYN_3"]:
            Xp, Xz, r, ff, *_ = syn[k]; tr_end = int(len(Xp) * args.train_frac) - horizon
            sandbox_worlds.append((k, Xp[:tr_end], Xz[:tr_end], r[:tr_end], ff[:tr_end]))
        splits_info = {"total": 3400, "train_frac": args.train_frac, "val_frac": args.val_frac}
    else:
        horizon = args.horizon; tag = f"wave11_5coin_{'pos' if args.use_positioning else 'px'}_{args.interval}_h{horizon}"
        for sym in args.train_symbols:
            if not (Path(args.data_dir) / f"{sym}_{args.interval}.parquet").exists(): continue
            Xp, Xz, r, ff, *_ = load_modality_split_full(Path(args.data_dir), Path(args.ext_dir), sym, args.interval, horizon, args.use_positioning)
            if args.max_bars > 0 and len(Xp) > args.max_bars: Xp, Xz, r, ff = Xp[-args.max_bars:], Xz[-args.max_bars:], r[-args.max_bars:], ff[-args.max_bars:]
            tr_end = int(len(Xp) * args.train_frac) - horizon; sandbox_worlds.append((sym, Xp[:tr_end], Xz[:tr_end], r[:tr_end], ff[:tr_end]))
        splits_info = {"max_bars": args.max_bars, "train_frac": args.train_frac, "val_frac": args.val_frac}

    assert len(sandbox_worlds) >= 2
    archive: Dict[Tuple[str, int], dict] = {}; cma_emitter = DiagonalCMAEmitter(len(CONT_KEYS), 0.15)
    emitter_names = ["sepCMA_improve", "crossover", "struct_mut", "curiosity"]; e_counts = np.ones(4); e_rewards = np.ones(4) * 0.25
    eval_count = 0; trial_sharpes = []; t0 = time.time()

    def eval_species(genome: CorticalThermoGenome, stage: str) -> bool:
        nonlocal eval_count; eval_count += 1; fits, alphas, betas, fires, shs, turns = [], [], [], [], [], []
        for _, Xp, Xz, r, ff in sandbox_worlds:
            preds, diag = develop_and_run_cortical_brain(genome, Xp, Xz, r, ff, horizon=horizon)
            warm = min(genome.infant_bars, len(Xp) // 3)
            m = eval_tranche_carry_alpha(preds[warm:], r[warm:], ff[warm:], horizon=horizon, gp_rate=genome.gp_rate, fee_bps=args.fee_bps)
            fits.append(float(m["alpha_fitness"])); alphas.append(float(m["avg_ph_alpha5_bps"])); betas.append(float(m["mean_abs_beta"]))
            fires.append(float(diag["raw_fire_rate"])); shs.append(float(m["tranche_ann_ash"])); turns.append(float(m["avg_turn"]))
        trial_sharpes.append(float(np.mean(shs)) / np.sqrt(8760.0 / float(horizon)))
        total_fit = 0.70 * float(np.mean(fits)) + 0.30 * float(np.min(fits)); mean_fire = float(np.mean(fires))
        niche = (genome.sensory_organ, selectivity_bin(mean_fire))
        improved = (niche not in archive) or (total_fit > archive[niche]["sandbox_metrics"]["total_fit"])
        if improved:
            archive[niche] = {"niche": f"{niche[0]}_B{niche[1]}", "genome": genome.to_dict(), "sandbox_metrics": {"total_fit": round(total_fit, 5), "mean_alpha5_bps": round(float(np.mean(alphas)), 3), "mean_tr_ann_ash": round(float(np.mean(shs)), 3), "mean_abs_beta": round(float(np.mean(betas)), 3), "raw_fire_rate": round(mean_fire, 4), "mean_turn": round(float(np.mean(turns)), 4)}, "eval_found": eval_count, "stage": stage}
        return improved

    for org in ELITE_ORGANS:
        for k in range(args.n_init_per_organ):
            eval_species(random_genome(rng, f"init_{org}_{k}", forced_organ=org, theta_hint=np.clip([0.66, 0.44, 0.20][k % 3] + float(rng.uniform(-0.04, 0.04)), 0.04, 0.76)), "init")
    for step in range(args.n_evo_steps):
        tp = float(np.sum(e_counts))
        e_idx = 0 if (e_counts[0] / tp) < 0.35 else int(np.argmax((e_rewards / e_counts) + 0.60 * np.sqrt(np.log(tp + 1.0) / e_counts)))
        elites = list(archive.values()); kt = min(3, len(elites))
        if e_idx == 0: cand = cma_emitter.sample(archive, rng, f"cma_{step}")
        elif e_idx == 1 and len(elites) >= 2:
            i1 = max(rng.choice(len(elites), size=kt, replace=False), key=lambda i: elites[i]["sandbox_metrics"]["total_fit"])
            i2 = max(rng.choice(len(elites), size=kt, replace=False), key=lambda i: elites[i]["sandbox_metrics"]["total_fit"])
            cand = mutate_genome(crossover_genomes(CorticalThermoGenome.from_dict(elites[i1]["genome"]), CorticalThermoGenome.from_dict(elites[i2]["genome"]), rng, f"cx_{step}"), rng, f"cx_{step}", 0.18, 0.08)
        elif e_idx == 2:
            i1 = max(rng.choice(len(elites), size=kt, replace=False), key=lambda i: elites[i]["sandbox_metrics"]["total_fit"])
            cand = mutate_genome(CorticalThermoGenome.from_dict(elites[i1]["genome"]), rng, f"mut_{step}", 0.52, 0.13)
        else:
            cand = mutate_genome(CorticalThermoGenome.from_dict(elites[int(rng.integers(0, len(elites)))]["genome"]), rng, f"cur_{step}", 0.68, 0.18)
        imp = eval_species(cand, emitter_names[e_idx]); e_counts[e_idx] += 1.0; e_rewards[e_idx] += (1.0 if imp else 0.0)
        if e_idx == 0: cma_emitter.tell(cand, imp)
        if (step + 1) % max(1, args.n_evo_steps // 4) == 0:
            print(f"  [W11-ME {step+1:3d}/{args.n_evo_steps}] niches={len(archive):2d}/24 | best_fit={max(v['sandbox_metrics']['total_fit'] for v in archive.values()):+.4f} | {time.time()-t0:.1f}s")

    sorted_sp = sorted(archive.values(), key=lambda x: x["sandbox_metrics"]["total_fit"], reverse=True)
    payload = {"tag": tag, "mode": args.mode, "interval": args.interval, "horizon": horizon, "fee_bps": args.fee_bps, "use_positioning": args.use_positioning, "train_symbols": args.train_symbols if args.mode == "market" else [w[0] for w in sandbox_worlds], "splits": splits_info, "n_total_trials": eval_count, "trial_sr_var": round(float(np.var(trial_sharpes)), 6), "n_species": len(sorted_sp), "species": sorted_sp}
    out_path = out_dir / f"{tag}_species_atlas.json"; out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[DONE] Saved Wave 11 atlas ({len(sorted_sp)}/24 niches, trials={eval_count}) to {out_path}")

if __name__ == "__main__":
    main()
