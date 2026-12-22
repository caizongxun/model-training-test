"""
Wave 6 Step 1: Baldwinian Multi-Asset & Mirror-World Phylogeny Sandbox
======================================================================
Treats 5 major crypto perpetual markets (BTC/ETH/SOL/BNB/XRP) + their sign-flipped
Mirror Worlds as a dynamic multi-epoch evolutionary sandbox ("millions of years
of nature changing"):
  - Every candidate EvoDevoGenome is born TABULA RASA in each coin/world and
    undergoes its full infant-to-adult development (Infancy -> Pruning -> Adulthood)
  - Fitness is STRICTLY PURE BETA-NEUTRAL ALPHA averaged across all 5 coins AND
    verified against Sign-Flipped Mirror Worlds (destroying any chronic short/long bias)
  - MAP-Elites preserves up to 32 distinct evolved developmental species blueprints
    across (8 Primary Sensory Organs x 4 Selectivity Niches)
  - STRICT ZERO-LEAKAGE: Evolution ONLY sees EVO_TRAIN [0 : train_end - horizon]
    of the 5 training coins. The other 10 coins + VAL + LOCKED_TEST are 100% sealed!
"""
import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from evodevo_brain_lib import (
    PHYSICS_ORGANS,
    EvoDevoGenome,
    crossover_genomes,
    develop_and_run_brain,
    eval_multi_phase_alpha,
    load_market_features,
    make_synthetic_sandbox_world,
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 6 Baldwinian Multi-Coin Phylogeny Sandbox")
    parser.add_argument("--mode", choices=["synthetic", "market"], default="market")
    parser.add_argument("--train-symbols", nargs="+", default=TRAIN_5_SYMBOLS)
    parser.add_argument("--interval", type=str, default="1h")
    parser.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um")
    parser.add_argument("--ext-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_ext")
    parser.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/wave6_evodevo")
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--max-bars", type=int, default=26000)
    parser.add_argument("--train-frac", type=float, default=0.55)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--n-init-per-organ", type=int, default=3)
    parser.add_argument("--n-evo-steps", type=int, default=65)
    parser.add_argument("--mirror-check", action="store_true", help="Also run sign-flipped mirror BTC world to crush directional bias.")
    parser.add_argument("--use-positioning", action="store_true")
    parser.add_argument("--fee-bps", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # Load multi-coin evolutionary sandbox (Train segment ONLY!)
    sandbox_worlds = []  # list of (world_name, X_tr, r_tr)
    if args.mode == "synthetic":
        syn = make_synthetic_sandbox_world(n_bars=3600, n_coins=4, seed=401)
        horizon = 1
        tag = "wave6_synthetic"
        for k, (X, r, ts, fvec) in syn.items():
            tr_end = int(len(X) * args.train_frac) - horizon
            sandbox_worlds.append((k, X[:tr_end], r[:tr_end]))
        # Mirror world on SYN_0
        X0, r0, _, fv0 = syn["SYN_0"]
        tr_end = int(len(X0) * args.train_frac) - horizon
        sandbox_worlds.append(("SYN_0_MIRROR", X0[:tr_end] * fv0[None, :], -r0[:tr_end]))
        splits_info = {"total": 3600, "train_frac": args.train_frac, "val_frac": args.val_frac}
    else:
        horizon = args.horizon
        ptag = "pos" if args.use_positioning else "px"
        tag = f"wave6_5coin_{ptag}_{args.interval}_h{horizon}"
        first_mirror = None
        for sym in args.train_symbols:
            pq = Path(args.data_dir) / f"{sym}_{args.interval}.parquet"
            if not pq.exists():
                continue
            X, r, ts, pos_cols, fvec = load_market_features(
                Path(args.data_dir), Path(args.ext_dir), sym, args.interval, horizon, args.use_positioning
            )
            if args.max_bars > 0 and len(X) > args.max_bars:
                X, r = X[-args.max_bars:], r[-args.max_bars:]
            tr_end = int(len(X) * args.train_frac) - horizon
            sandbox_worlds.append((sym, X[:tr_end], r[:tr_end]))
            if first_mirror is None:
                first_mirror = (f"{sym}_MIRROR", X[:tr_end] * fvec[None, :], -r[:tr_end])
        if args.mirror_check and first_mirror is not None:
            sandbox_worlds.append(first_mirror)
        splits_info = {"max_bars": args.max_bars, "train_frac": args.train_frac, "val_frac": args.val_frac}

    assert len(sandbox_worlds) >= 2, "Need at least 2 worlds in sandbox."
    print(f"[PHYLOGENY] tag={tag} worlds={[w[0] for w in sandbox_worlds]} rows_per_world={len(sandbox_worlds[0][1])} dim={sandbox_worlds[0][1].shape[1]}")

    archive: Dict[Tuple[str, int], dict] = {}
    eval_count = 0
    t0 = time.time()

    def eval_species_in_sandbox(genome: EvoDevoGenome, stage: str) -> None:
        nonlocal eval_count
        eval_count += 1
        fits, alphas, betas, acts, reopens = [], [], [], [], []
        for wname, Xw, rw in sandbox_worlds:
            preds, diag = develop_and_run_brain(genome, Xw, rw, horizon=horizon)
            # Score post-infancy development so infant exploration isn't unfairly penalized
            warm = min(genome.infant_bars, len(Xw) // 3)
            m = eval_multi_phase_alpha(preds[warm:], rw[warm:], horizon=horizon, fee_bps=args.fee_bps)
            fits.append(float(m["alpha_fitness"]))
            alphas.append(float(m["avg_ph_alpha5_bps"]))
            betas.append(float(m["mean_abs_beta"]))
            acts.append(float(m["active_ratio"]))
            reopens.append(int(diag["reopen_events"]))

        # Baldwinian multi-world fitness: mean across worlds + worst-world robustness
        mean_fit = float(np.mean(fits))
        min_fit = float(np.min(fits))
        total_fit = 0.70 * mean_fit + 0.30 * min_fit
        mean_act = float(np.mean(acts))
        niche = (genome.sensory_organ, activity_bin(mean_act))

        summary_m = {
            "total_fit": round(total_fit, 5),
            "mean_world_fit": round(mean_fit, 5),
            "min_world_fit": round(min_fit, 5),
            "mean_alpha5_bps": round(float(np.mean(alphas)), 3),
            "min_alpha5_bps": round(float(np.min(alphas)), 3),
            "mean_abs_beta": round(float(np.mean(betas)), 3),
            "mean_active_ratio": round(mean_act, 4),
            "mean_reopens": round(float(np.mean(reopens)), 2),
        }
        if niche not in archive or total_fit > archive[niche]["sandbox_metrics"]["total_fit"]:
            archive[niche] = {
                "niche": f"{niche[0]}_B{niche[1]}",
                "genome": genome.to_dict(),
                "sandbox_metrics": summary_m,
                "eval_found": eval_count,
                "stage": stage,
            }

    # Phase 1: Seed all 8 exotic physics organs
    for org in PHYSICS_ORGANS:
        for k in range(args.n_init_per_organ):
            g = random_genome(rng, gid=f"init_{org}_{k}", forced_organ=org)
            eval_species_in_sandbox(g, "init")
    print(f"[PHYLOGENY] Seeded {eval_count} species -> {len(archive)}/32 niches filled ({time.time()-t0:.1f}s)")

    # Phase 2: MAP-Elites Open-Ended Structural Evolution
    for step in range(args.n_evo_steps):
        elites = list(archive.values())
        kt = min(3, len(elites))
        p1_idx = max(rng.choice(len(elites), size=kt, replace=False), key=lambda i: elites[i]["sandbox_metrics"]["total_fit"])
        p1 = EvoDevoGenome.from_dict(elites[p1_idx]["genome"])

        if len(elites) >= 2 and rng.random() < 0.38:
            p2_idx = max(rng.choice(len(elites), size=kt, replace=False), key=lambda i: elites[i]["sandbox_metrics"]["total_fit"])
            p2 = EvoDevoGenome.from_dict(elites[p2_idx]["genome"])
            child = crossover_genomes(p1, p2, rng, gid=f"evo_cx_{step}")
            child = mutate_genome(child, rng, gid=f"evo_cx_{step}", structural_prob=0.25)
            stage = "crossover"
        else:
            child = mutate_genome(p1, rng, gid=f"evo_mut_{step}", structural_prob=0.55)
            stage = "mutation"

        eval_species_in_sandbox(child, stage)
        if (step + 1) % max(1, args.n_evo_steps // 4) == 0:
            best_f = max(v["sandbox_metrics"]["total_fit"] for v in archive.values())
            print(f"  [Evo {step+1:3d}/{args.n_evo_steps}] niches={len(archive):2d}/32 | best_alpha_fit={best_f:+.4f} | {time.time()-t0:.1f}s")

    sorted_species = sorted(archive.values(), key=lambda x: x["sandbox_metrics"]["total_fit"], reverse=True)
    payload = {
        "tag": tag,
        "mode": args.mode,
        "interval": args.interval,
        "horizon": horizon,
        "fee_bps": args.fee_bps,
        "use_positioning": args.use_positioning,
        "train_symbols": args.train_symbols if args.mode == "market" else [w[0] for w in sandbox_worlds if "MIRROR" not in w[0]],
        "splits": splits_info,
        "n_species": len(sorted_species),
        "species": sorted_species,
    }
    out_path = out_dir / f"{tag}_species_atlas.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\n=== TOP 10 EVOLVED DEVELOPMENTAL SPECIES (of {len(sorted_species)} surviving blueprints) ===")
    for i, sp in enumerate(sorted_species[:10]):
        sm = sp["sandbox_metrics"]
        print(
            f"  #{i+1:02d} [{sp['niche']:18s}] fit={sm['total_fit']:+.4f} "
            f"alpha5={sm['mean_alpha5_bps']:+6.2f}bps (min={sm['min_alpha5_bps']:+6.2f}) "
            f"|beta|={sm['mean_abs_beta']:.3f} act={sm['mean_active_ratio']:.2f} | {sp['genome']['signature']}"
        )
    print(f"[DONE] Saved species atlas to {out_path}")


if __name__ == "__main__":
    main()
