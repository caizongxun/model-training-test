"""
Wave 7 Step 1: ME-MAP-Elites (UCB Multi-Emitter) Modality-Split Phylogeny Forge
===============================================================================
Upgrades Wave 6 phylogeny with:
  1) 4-Emitter Heterogeneous Pool dynamically scheduled via UCB1 Bandit (Cully 2020):
       - E0: Adaptive sep-CMA Improvement Emitter (refines continuous developmental params)
       - E1: Structural Crossover Emitter (breeds hybrid cross-modal cortical architectures)
       - E2: Structural Mutation Emitter (explores organ/coupling/plasticity space)
       - E3: Curiosity Niche-Expansion Emitter (targets sparse/under-filled niches)
  2) Removes unphysical BTC_MIRROR world; evolves cleanly across 5 real major perpetuals
     (BTC/ETH/SOL/BNB/XRP) strictly on the first 55% EVO_TRAIN split using pure
     Beta-neutral Tranche-Smoothed Alpha fitness.
  3) Compact 5-Organ x 4-Selectivity = 20 Behavioral Niches -> much faster convergence!
"""
import argparse
import json
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from cortical_evodevo_lib import (
    CONT_KEYS,
    ELITE_ORGANS,
    CorticalGenome,
    crossover_genomes,
    develop_and_run_cortical_brain,
    eval_tranche_smoothed_alpha,
    load_modality_split_features,
    make_synthetic_cortical_world,
    mutate_genome,
    random_genome,
)

TRAIN_5_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"]


def activity_bin(act_ratio: float) -> int:
    if act_ratio < 0.18:
        return 0
    if act_ratio < 0.38:
        return 1
    if act_ratio < 0.65:
        return 2
    return 3


class DiagonalCMAEmitter:
    """Lightweight separable CMA-ES emitter adapting mean & diagonal step-size in [0,1]^D."""
    def __init__(self, dim: int, sigma0: float = 0.16) -> None:
        self.dim = dim
        self.sigma = sigma0
        self.diag_std = np.ones(dim, dtype=np.float64) * sigma0
        self.anchor_genome = None
        self.mean_u = None
        self.stagnant = 0

    def sample(self, archive: Dict, rng: np.random.Generator, gid: str) -> CorticalGenome:
        elites = sorted(archive.values(), key=lambda x: x["sandbox_metrics"]["total_fit"], reverse=True)
        if self.anchor_genome is None or self.stagnant >= 6:
            # Restart around one of the top-4 archive champions
            pick = elites[int(rng.integers(0, min(4, len(elites))))]
            self.anchor_genome = CorticalGenome.from_dict(pick["genome"])
            self.mean_u = self.anchor_genome.to_cont_vec()
            self.diag_std = np.ones(self.dim, dtype=np.float64) * 0.14
            self.stagnant = 0
        u_cand = self.mean_u + rng.normal(0.0, 1.0, size=self.dim) * self.diag_std
        return self.anchor_genome.with_cont_vec(u_cand, gid=gid)

    def tell(self, cand: CorticalGenome, improved: bool) -> None:
        if improved:
            u_new = cand.to_cont_vec()
            diff = np.abs(u_new - self.mean_u)
            self.mean_u = 0.55 * self.mean_u + 0.45 * u_new
            self.diag_std = np.clip(0.80 * self.diag_std + 0.25 * (diff + 0.03), 0.03, 0.28)
            self.anchor_genome = cand
            self.stagnant = 0
        else:
            self.diag_std = np.clip(self.diag_std * 0.94, 0.03, 0.28)
            self.stagnant += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 7 ME-MAP-Elites Cortical Phylogeny Forge")
    parser.add_argument("--mode", choices=["synthetic", "market"], default="market")
    parser.add_argument("--train-symbols", nargs="+", default=TRAIN_5_SYMBOLS)
    parser.add_argument("--interval", type=str, default="1h")
    parser.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um")
    parser.add_argument("--ext-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_ext")
    parser.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/wave7_cortical")
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--max-bars", type=int, default=26000)
    parser.add_argument("--train-frac", type=float, default=0.55)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--n-init-per-organ", type=int, default=3)
    parser.add_argument("--n-evo-steps", type=int, default=80)
    parser.add_argument("--use-positioning", action="store_true")
    parser.add_argument("--fee-bps", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    sandbox_worlds = []
    if args.mode == "synthetic":
        syn = make_synthetic_cortical_world(n_bars=3400, n_coins=4, seed=501)
        horizon = 1
        tag = "wave7_synthetic"
        for k, (Xp, Xz, r, ts) in syn.items():
            tr_end = int(len(Xp) * args.train_frac) - horizon
            sandbox_worlds.append((k, Xp[:tr_end], Xz[:tr_end], r[:tr_end]))
        splits_info = {"total": 3400, "train_frac": args.train_frac, "val_frac": args.val_frac}
    else:
        horizon = args.horizon
        ptag = "pos" if args.use_positioning else "px"
        tag = f"wave7_5coin_{ptag}_{args.interval}_h{horizon}"
        for sym in args.train_symbols:
            pq = Path(args.data_dir) / f"{sym}_{args.interval}.parquet"
            if not pq.exists():
                continue
            Xp, Xz, r, ts = load_modality_split_features(
                Path(args.data_dir), Path(args.ext_dir), sym, args.interval, horizon, args.use_positioning
            )
            if args.max_bars > 0 and len(Xp) > args.max_bars:
                Xp, Xz, r = Xp[-args.max_bars:], Xz[-args.max_bars:], r[-args.max_bars:]
            tr_end = int(len(Xp) * args.train_frac) - horizon
            sandbox_worlds.append((sym, Xp[:tr_end], Xz[:tr_end], r[:tr_end]))
        splits_info = {"max_bars": args.max_bars, "train_frac": args.train_frac, "val_frac": args.val_frac}

    assert len(sandbox_worlds) >= 2, "Need at least 2 worlds."
    print(f"[W7-PHYLOGENY] tag={tag} worlds={[w[0] for w in sandbox_worlds]} rows={len(sandbox_worlds[0][1])}")

    archive: Dict[Tuple[str, int], dict] = {}
    cma_emitter = DiagonalCMAEmitter(dim=len(CONT_KEYS), sigma0=0.16)
    emitter_names = ["sepCMA_improve", "crossover", "struct_mut", "curiosity"]
    e_counts = np.ones(4, dtype=np.float64)
    e_rewards = np.ones(4, dtype=np.float64) * 0.25
    eval_count = 0
    t0 = time.time()

    def eval_species(genome: CorticalGenome, stage: str) -> bool:
        nonlocal eval_count
        eval_count += 1
        fits, alphas, betas, acts, shs = [], [], [], [], []
        for _, Xp, Xz, r in sandbox_worlds:
            preds, _ = develop_and_run_cortical_brain(genome, Xp, Xz, r, horizon=horizon)
            warm = min(genome.infant_bars, len(Xp) // 3)
            m = eval_tranche_smoothed_alpha(preds[warm:], r[warm:], horizon=horizon, gp_rate=genome.gp_rate, fee_bps=args.fee_bps)
            fits.append(float(m["alpha_fitness"]))
            alphas.append(float(m["avg_ph_alpha5_bps"]))
            betas.append(float(m["mean_abs_beta"]))
            acts.append(float(m["active_ratio"]))
            shs.append(float(m["tranche_ann_ash"]))

        total_fit = 0.70 * float(np.mean(fits)) + 0.30 * float(np.min(fits))
        mean_act = float(np.mean(acts))
        niche = (genome.sensory_organ, activity_bin(mean_act))
        improved = (niche not in archive) or (total_fit > archive[niche]["sandbox_metrics"]["total_fit"])
        if improved:
            archive[niche] = {
                "niche": f"{niche[0]}_B{niche[1]}",
                "genome": genome.to_dict(),
                "sandbox_metrics": {
                    "total_fit": round(total_fit, 5),
                    "mean_alpha5_bps": round(float(np.mean(alphas)), 3),
                    "min_alpha5_bps": round(float(np.min(alphas)), 3),
                    "mean_tr_ann_ash": round(float(np.mean(shs)), 3),
                    "mean_abs_beta": round(float(np.mean(betas)), 3),
                    "mean_active_ratio": round(mean_act, 4),
                },
                "eval_found": eval_count,
                "stage": stage,
            }
        return improved

    # Phase 1: Seed all 5 elite physics organs
    for org in ELITE_ORGANS:
        for k in range(args.n_init_per_organ):
            eval_species(random_genome(rng, gid=f"init_{org}_{k}", forced_organ=org), "init")
    print(f"[W7-PHYLOGENY] Seeded {eval_count} species -> {len(archive)}/20 niches ({time.time()-t0:.1f}s)")

    # Phase 2: UCB1 Multi-Emitter MAP-Elites
    for step in range(args.n_evo_steps):
        total_pulls = float(np.sum(e_counts))
        ucb = (e_rewards / e_counts) + 0.65 * np.sqrt(np.log(total_pulls + 1.0) / e_counts)
        e_idx = int(np.argmax(ucb))
        elites = list(archive.values())
        kt = min(3, len(elites))

        if e_idx == 0:
            cand = cma_emitter.sample(archive, rng, gid=f"cma_{step}")
        elif e_idx == 1 and len(elites) >= 2:
            i1 = max(rng.choice(len(elites), size=kt, replace=False), key=lambda i: elites[i]["sandbox_metrics"]["total_fit"])
            i2 = max(rng.choice(len(elites), size=kt, replace=False), key=lambda i: elites[i]["sandbox_metrics"]["total_fit"])
            cand = crossover_genomes(CorticalGenome.from_dict(elites[i1]["genome"]), CorticalGenome.from_dict(elites[i2]["genome"]), rng, gid=f"cx_{step}")
            cand = mutate_genome(cand, rng, gid=f"cx_{step}", structural_prob=0.20, sigma_cont=0.09)
        elif e_idx == 2:
            i1 = max(rng.choice(len(elites), size=kt, replace=False), key=lambda i: elites[i]["sandbox_metrics"]["total_fit"])
            cand = mutate_genome(CorticalGenome.from_dict(elites[i1]["genome"]), rng, gid=f"mut_{step}", structural_prob=0.55, sigma_cont=0.14)
        else:
            # Curiosity: mutate a randomly picked under-represented niche to expand map
            pick = elites[int(rng.integers(0, len(elites)))]
            cand = mutate_genome(CorticalGenome.from_dict(pick["genome"]), rng, gid=f"cur_{step}", structural_prob=0.70, sigma_cont=0.20)

        imp = eval_species(cand, emitter_names[e_idx])
        e_counts[e_idx] += 1.0
        e_rewards[e_idx] += (1.0 if imp else 0.0)
        if e_idx == 0:
            cma_emitter.tell(cand, imp)

        if (step + 1) % max(1, args.n_evo_steps // 4) == 0:
            best_f = max(v["sandbox_metrics"]["total_fit"] for v in archive.values())
            print(
                f"  [ME-Evo {step+1:3d}/{args.n_evo_steps}] niches={len(archive):2d}/20 | "
                f"best_fit={best_f:+.4f} | emitter_pulls={e_counts.astype(int).tolist()} | {time.time()-t0:.1f}s"
            )

    sorted_sp = sorted(archive.values(), key=lambda x: x["sandbox_metrics"]["total_fit"], reverse=True)
    payload = {
        "tag": tag,
        "mode": args.mode,
        "interval": args.interval,
        "horizon": horizon,
        "fee_bps": args.fee_bps,
        "use_positioning": args.use_positioning,
        "train_symbols": args.train_symbols if args.mode == "market" else [w[0] for w in sandbox_worlds],
        "splits": splits_info,
        "n_species": len(sorted_sp),
        "emitter_stats": {emitter_names[i]: {"pulls": int(e_counts[i]), "wins": int(e_rewards[i])} for i in range(4)},
        "species": sorted_sp,
    }
    out_path = out_dir / f"{tag}_species_atlas.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\n=== TOP 10 EVOLVED MODALITY-SPLIT CORTICAL SPECIES (of {len(sorted_sp)}/20 niches) ===")
    for i, sp in enumerate(sorted_sp[:10]):
        sm = sp["sandbox_metrics"]
        print(
            f"  #{i+1:02d} [{sp['niche']:18s}] fit={sm['total_fit']:+.4f} tr_sh={sm['mean_tr_ann_ash']:+5.2f} "
            f"a5={sm['mean_alpha5_bps']:+6.2f} (min={sm['min_alpha5_bps']:+6.2f}) |b|={sm['mean_abs_beta']:.3f} | {sp['genome']['signature']}"
        )
    print(f"[DONE] Saved atlas to {out_path}")


if __name__ == "__main__":
    main()
