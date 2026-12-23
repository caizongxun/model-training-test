"""
Wave 9 Step 1: Fixed-GP Sparse+Dense Carry-Inclusive ME-MAP-Elites Phylogeny Forge
==================================================================================
Fixes Wave 8's 5/20 niche collapse (B3-only lockup):
  1) Uses clean exit GP simulator (`simulate_gp_positions_clean`) so sparse brains
     exit cleanly to 0.0 when gated off.
  2) Indexes MAP-Elites selectivity niches B0..B3 by RAW cortical gate firing rate
     (`raw_fire_rate`), restoring high-SNR sparse B0/B1/B2 champions alongside B3!
  3) Stratified theta seeding across all 4 activity regimes + 35% guaranteed sep-CMA
     quota on the balanced 5-coin sandbox (`BTC SOL LTC LINK ADA`).
"""
import argparse
import json
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from wave9_active_ricci_lib import (
    CONT_KEYS,
    ELITE_ORGANS,
    CorticalClockGenome,
    crossover_genomes,
    develop_and_run_cortical_brain,
    eval_tranche_carry_alpha,
    load_modality_split_full,
    make_synthetic_wave9_world,
    mutate_genome,
    random_genome,
)

BALANCED_TRAIN_5 = ["BTCUSDT", "SOLUSDT", "LTCUSDT", "LINKUSDT", "ADAUSDT"]


def selectivity_bin(raw_fire_rate: float) -> int:
    if raw_fire_rate < 0.22:
        return 0
    if raw_fire_rate < 0.45:
        return 1
    if raw_fire_rate < 0.72:
        return 2
    return 3


class DiagonalCMAEmitter:
    def __init__(self, dim: int, sigma0: float = 0.15) -> None:
        self.dim = dim
        self.diag_std = np.ones(dim, dtype=np.float64) * sigma0
        self.anchor = None
        self.mean_u = None
        self.stagnant = 0

    def sample(self, archive: Dict, rng: np.random.Generator, gid: str) -> CorticalClockGenome:
        elites = sorted(archive.values(), key=lambda x: x["sandbox_metrics"]["total_fit"], reverse=True)
        if self.anchor is None or self.stagnant >= 6:
            pick = elites[int(rng.integers(0, min(5, len(elites))))]
            self.anchor = CorticalClockGenome.from_dict(pick["genome"])
            self.mean_u = self.anchor.to_cont_vec()
            self.diag_std = np.ones(self.dim, dtype=np.float64) * 0.13
            self.stagnant = 0
        u_cand = self.mean_u + rng.normal(0.0, 1.0, size=self.dim) * self.diag_std
        return self.anchor.with_cont_vec(u_cand, gid=gid)

    def tell(self, cand: CorticalClockGenome, improved: bool) -> None:
        if improved:
            u_new = cand.to_cont_vec()
            diff = np.abs(u_new - self.mean_u)
            self.mean_u = 0.55 * self.mean_u + 0.45 * u_new
            self.diag_std = np.clip(0.80 * self.diag_std + 0.25 * (diff + 0.025), 0.03, 0.26)
            self.anchor = cand
            self.stagnant = 0
        else:
            self.diag_std = np.clip(self.diag_std * 0.94, 0.03, 0.26)
            self.stagnant += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 9 Fixed-GP Sparse+Dense Phylogeny Forge")
    parser.add_argument("--mode", choices=["synthetic", "market"], default="market")
    parser.add_argument("--train-symbols", nargs="+", default=BALANCED_TRAIN_5)
    parser.add_argument("--interval", type=str, default="1h")
    parser.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um")
    parser.add_argument("--ext-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_ext")
    parser.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/wave9_active_ricci")
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--max-bars", type=int, default=26000)
    parser.add_argument("--train-frac", type=float, default=0.55)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--n-init-per-organ", type=int, default=4)
    parser.add_argument("--n-evo-steps", type=int, default=70)
    parser.add_argument("--use-positioning", action="store_true")
    parser.add_argument("--fee-bps", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    sandbox_worlds = []
    if args.mode == "synthetic":
        syn = make_synthetic_wave9_world(n_bars=3400, n_coins=8, seed=901)
        horizon = 1
        tag = "wave9_synthetic"
        for k in ["SYN_0", "SYN_1", "SYN_2", "SYN_3"]:
            Xp, Xz, r, ff, ohlc, ts, hrs = syn[k]
            tr_end = int(len(Xp) * args.train_frac) - horizon
            sandbox_worlds.append((k, Xp[:tr_end], Xz[:tr_end], r[:tr_end], ff[:tr_end]))
        splits_info = {"total": 3400, "train_frac": args.train_frac, "val_frac": args.val_frac}
    else:
        horizon = args.horizon
        ptag = "pos" if args.use_positioning else "px"
        tag = f"wave9_5coin_{ptag}_{args.interval}_h{horizon}"
        for sym in args.train_symbols:
            pq = Path(args.data_dir) / f"{sym}_{args.interval}.parquet"
            if not pq.exists():
                continue
            Xp, Xz, r, ff, ohlc, ts, hrs = load_modality_split_full(
                Path(args.data_dir), Path(args.ext_dir), sym, args.interval, horizon, args.use_positioning
            )
            if args.max_bars > 0 and len(Xp) > args.max_bars:
                Xp, Xz, r, ff = Xp[-args.max_bars:], Xz[-args.max_bars:], r[-args.max_bars:], ff[-args.max_bars:]
            tr_end = int(len(Xp) * args.train_frac) - horizon
            sandbox_worlds.append((sym, Xp[:tr_end], Xz[:tr_end], r[:tr_end], ff[:tr_end]))
        splits_info = {"max_bars": args.max_bars, "train_frac": args.train_frac, "val_frac": args.val_frac}

    assert len(sandbox_worlds) >= 2, "Need at least 2 worlds."
    print(f"[W9-PHYLOGENY] tag={tag} worlds={[w[0] for w in sandbox_worlds]} rows={len(sandbox_worlds[0][1])}")

    archive: Dict[Tuple[str, int], dict] = {}
    cma_emitter = DiagonalCMAEmitter(dim=len(CONT_KEYS), sigma0=0.15)
    emitter_names = ["sepCMA_improve", "crossover", "struct_mut", "curiosity"]
    e_counts = np.ones(4, dtype=np.float64)
    e_rewards = np.ones(4, dtype=np.float64) * 0.25
    eval_count = 0
    t0 = time.time()

    def eval_species(genome: CorticalClockGenome, stage: str) -> bool:
        nonlocal eval_count
        eval_count += 1
        fits, alphas, carries, betas, fires, shs, turns = [], [], [], [], [], [], []
        for _, Xp, Xz, r, ff in sandbox_worlds:
            preds, diag = develop_and_run_cortical_brain(genome, Xp, Xz, r, ff, horizon=horizon)
            warm = min(genome.infant_bars, len(Xp) // 3)
            m = eval_tranche_carry_alpha(preds[warm:], r[warm:], ff[warm:], horizon=horizon, gp_rate=genome.gp_rate, fee_bps=args.fee_bps)
            fits.append(float(m["alpha_fitness"]))
            alphas.append(float(m["avg_ph_alpha5_bps"]))
            carries.append(float(m["avg_ph_carry_bps"]))
            betas.append(float(m["mean_abs_beta"]))
            fires.append(float(diag["raw_fire_rate"]))
            shs.append(float(m["tranche_ann_ash"]))
            turns.append(float(m["avg_turn"]))

        total_fit = 0.70 * float(np.mean(fits)) + 0.30 * float(np.min(fits))
        mean_fire = float(np.mean(fires))
        niche = (genome.sensory_organ, selectivity_bin(mean_fire))
        improved = (niche not in archive) or (total_fit > archive[niche]["sandbox_metrics"]["total_fit"])
        if improved:
            archive[niche] = {
                "niche": f"{niche[0]}_B{niche[1]}",
                "genome": genome.to_dict(),
                "sandbox_metrics": {
                    "total_fit": round(total_fit, 5),
                    "mean_alpha5_bps": round(float(np.mean(alphas)), 3),
                    "min_alpha5_bps": round(float(np.min(alphas)), 3),
                    "mean_carry_bps": round(float(np.mean(carries)), 3),
                    "mean_tr_ann_ash": round(float(np.mean(shs)), 3),
                    "mean_abs_beta": round(float(np.mean(betas)), 3),
                    "raw_fire_rate": round(mean_fire, 4),
                    "mean_turn": round(float(np.mean(turns)), 4),
                },
                "eval_found": eval_count,
                "stage": stage,
            }
        return improved

    # Stratified theta grid calibrated to normalized gate_norm in [0,1] -> populates B0, B1, B2, B3!
    theta_grid = [0.78, 0.58, 0.38, 0.14]
    for org in ELITE_ORGANS:
        for k in range(args.n_init_per_organ):
            th_h = theta_grid[k % len(theta_grid)] + float(rng.uniform(-0.03, 0.03))
            eval_species(random_genome(rng, gid=f"init_{org}_{k}", forced_organ=org, theta_hint=np.clip(th_h, 0.03, 0.86)), "init")
    print(f"[W9-PHYLOGENY] Seeded {eval_count} species -> {len(archive)}/20 niches ({time.time()-t0:.1f}s)")

    for step in range(args.n_evo_steps):
        total_pulls = float(np.sum(e_counts))
        if (e_counts[0] / total_pulls) < 0.35:
            e_idx = 0
        else:
            ucb = (e_rewards / e_counts) + 0.60 * np.sqrt(np.log(total_pulls + 1.0) / e_counts)
            e_idx = int(np.argmax(ucb))

        elites = list(archive.values())
        kt = min(3, len(elites))

        if e_idx == 0:
            cand = cma_emitter.sample(archive, rng, gid=f"cma_{step}")
        elif e_idx == 1 and len(elites) >= 2:
            i1 = max(rng.choice(len(elites), size=kt, replace=False), key=lambda i: elites[i]["sandbox_metrics"]["total_fit"])
            i2 = max(rng.choice(len(elites), size=kt, replace=False), key=lambda i: elites[i]["sandbox_metrics"]["total_fit"])
            cand = crossover_genomes(CorticalClockGenome.from_dict(elites[i1]["genome"]), CorticalClockGenome.from_dict(elites[i2]["genome"]), rng, gid=f"cx_{step}")
            cand = mutate_genome(cand, rng, gid=f"cx_{step}", structural_prob=0.18, sigma_cont=0.08)
        elif e_idx == 2:
            i1 = max(rng.choice(len(elites), size=kt, replace=False), key=lambda i: elites[i]["sandbox_metrics"]["total_fit"])
            cand = mutate_genome(CorticalClockGenome.from_dict(elites[i1]["genome"]), rng, gid=f"mut_{step}", structural_prob=0.52, sigma_cont=0.13)
        else:
            pick = elites[int(rng.integers(0, len(elites)))]
            cand = mutate_genome(CorticalClockGenome.from_dict(pick["genome"]), rng, gid=f"cur_{step}", structural_prob=0.68, sigma_cont=0.18)

        imp = eval_species(cand, emitter_names[e_idx])
        e_counts[e_idx] += 1.0
        e_rewards[e_idx] += (1.0 if imp else 0.0)
        if e_idx == 0:
            cma_emitter.tell(cand, imp)

        if (step + 1) % max(1, args.n_evo_steps // 4) == 0:
            best_f = max(v["sandbox_metrics"]["total_fit"] for v in archive.values())
            print(
                f"  [W9-ME {step+1:3d}/{args.n_evo_steps}] niches={len(archive):2d}/20 | "
                f"best_fit={best_f:+.4f} | pulls={e_counts.astype(int).tolist()} | {time.time()-t0:.1f}s"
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

    print(f"\n=== TOP 10 EVOLVED SPARSE+DENSE CORTICAL SPECIES (of {len(sorted_sp)}/20 niches) ===")
    for i, sp in enumerate(sorted_sp[:10]):
        sm = sp["sandbox_metrics"]
        print(
            f"  #{i+1:02d} [{sp['niche']:18s}] fit={sm['total_fit']:+.4f} fire={sm['raw_fire_rate']:.2f} "
            f"a5={sm['mean_alpha5_bps']:+6.2f} turn={sm['mean_turn']:.2f} |b|={sm['mean_abs_beta']:.3f} | {sp['genome']['signature']}"
        )
    print(f"[DONE] Saved Wave 9 atlas to {out_path}")


if __name__ == "__main__":
    main()
