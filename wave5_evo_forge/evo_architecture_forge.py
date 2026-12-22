"""
Wave 5 Step 1: MAP-Elites Quality-Diversity Architecture Forge
==============================================================
Evolves the foundational model architectures themselves via survival-of-the-fittest,
structural mutation (swapping exotic physics cores, breeding hybrid fusions, mutating
memory/gate/learning laws), and crossover between niches.

Instead of collapsing to 1 fragile model, maintains a 2D Behavioral Atlas:
  Axis 1: Primary Exotic Physics Universe (8 families)
  Axis 2: Trading Selectivity Niche (4 bins: <15%, 15-35%, 35-65%, >65%)
yielding up to 32 distinct surviving elite foundational frameworks!

STRICT ZERO-LEAKAGE PROTOCOL:
  Evolution ONLY touches the Train Segment [0 : train_end - horizon].
  Validation [train_end : val_end] and Holdout Test [val_end : N] are NEVER seen here.
"""
import argparse
import json
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from genome_physics_lib import (
    PHYSICS_CORES,
    ArchitectureGenome,
    crossover_genomes,
    eval_multi_phase_fitness,
    execute_genome,
    load_market_features,
    make_synthetic_multi_regime_data,
    mutate_genome,
    random_genome,
)


def activity_bin(act_ratio: float) -> int:
    if act_ratio < 0.15:
        return 0
    if act_ratio < 0.35:
        return 1
    if act_ratio < 0.65:
        return 2
    return 3


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 5 MAP-Elites Architecture Evolution Forge")
    parser.add_argument("--mode", choices=["synthetic", "market"], default="market")
    parser.add_argument("--symbol", type=str, default="BTCUSDT")
    parser.add_argument("--interval", type=str, default="1h")
    parser.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um")
    parser.add_argument("--ext-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_ext")
    parser.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/wave5_evo_forge")
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--max-bars", type=int, default=26000)
    parser.add_argument("--train-frac", type=float, default=0.50)
    parser.add_argument("--val-frac", type=float, default=0.20)
    parser.add_argument("--n-init-per-core", type=int, default=4, help="Initial random genomes per physics family.")
    parser.add_argument("--n-evo-steps", type=int, default=80, help="Evolutionary mutation/crossover evaluations.")
    parser.add_argument("--fee-bps", type=float, default=5.0)
    parser.add_argument("--use-positioning", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    if args.mode == "synthetic":
        X, ret_next, ts = make_synthetic_multi_regime_data(n_bars=4500, seed=301)
        horizon = 1
        tag = "wave5_synthetic"
        pos_cols = []
    else:
        X, ret_next, ts, pos_cols = load_market_features(
            Path(args.data_dir), Path(args.ext_dir), args.symbol, args.interval, args.horizon, args.use_positioning
        )
        if args.max_bars > 0 and len(X) > args.max_bars:
            X, ret_next, ts = X[-args.max_bars:], ret_next[-args.max_bars:], ts[-args.max_bars:]
        horizon = args.horizon
        ptag = "pos" if (args.use_positioning and pos_cols) else "px"
        tag = f"wave5_{args.symbol}_{ptag}_{args.interval}_h{horizon}"

    N = len(X)
    train_end = int(N * args.train_frac)
    val_end = int(N * (args.train_frac + args.val_frac))
    # Strict purged evolution slice
    tr_slice = slice(0, train_end - horizon)
    X_tr, r_tr = X[tr_slice], ret_next[tr_slice]
    warm = min(400, len(X_tr) // 5)

    print(
        f"[FORGE] tag={tag} total={N} dim={X.shape[1]} | "
        f"EVO_TRAIN=[0:{train_end - horizon}] VAL=[{train_end}:{val_end}] TEST=[{val_end}:{N}]"
    )

    archive: Dict[Tuple[str, int], dict] = {}
    history = []
    eval_count = 0
    t_start = time.time()

    def evaluate_and_insert(genome: ArchitectureGenome, gen_stage: str) -> None:
        nonlocal eval_count
        eval_count += 1
        preds = execute_genome(genome, X_tr, r_tr, horizon=horizon)
        metrics = eval_multi_phase_fitness(preds[warm:], r_tr[warm:], horizon=horizon, fee_bps=args.fee_bps)
        fit = float(metrics["fitness"])
        niche = (genome.physics_core, activity_bin(float(metrics["active_ratio"])))

        improved = False
        if niche not in archive or fit > archive[niche]["train_metrics"]["fitness"]:
            archive[niche] = {
                "niche": f"{niche[0]}_B{niche[1]}",
                "genome": genome.to_dict(),
                "train_metrics": metrics,
                "discovered_at_eval": eval_count,
                "stage": gen_stage,
            }
            improved = True

        history.append({
            "eval": eval_count,
            "stage": gen_stage,
            "core": genome.physics_core,
            "fusion": genome.fusion_op,
            "fitness": fit,
            "improved": improved,
            "archive_size": len(archive),
        })

    # Phase 1: Seed every exotic physics family so all 8 mathematical universes enter the gene pool
    for core in PHYSICS_CORES:
        for k in range(args.n_init_per_core):
            g = random_genome(rng, gid=f"init_{core}_{k}", forced_core=core)
            evaluate_and_insert(g, "init")
    print(f"[FORGE] Init done ({eval_count} evals, {len(archive)}/32 niches filled, {time.time()-t_start:.1f}s)")

    # Phase 2: MAP-Elites Evolutionary Loop (Tournament Selection + Structural Mutation + Hybrid Crossover)
    for step in range(args.n_evo_steps):
        elites = list(archive.values())
        # Tournament of 3 niches favors higher fitness while keeping exploration alive
        k_tourn = min(3, len(elites))
        picks = rng.choice(len(elites), size=k_tourn, replace=False)
        best_idx = max(picks, key=lambda idx: elites[idx]["train_metrics"]["fitness"])
        parent1 = ArchitectureGenome.from_dict(elites[best_idx]["genome"])

        if len(elites) >= 2 and rng.random() < 0.35:
            # Structural crossover between two different niches to breed hybrid architectures!
            picks2 = rng.choice(len(elites), size=k_tourn, replace=False)
            best_idx2 = max(picks2, key=lambda idx: elites[idx]["train_metrics"]["fitness"])
            parent2 = ArchitectureGenome.from_dict(elites[best_idx2]["genome"])
            child = crossover_genomes(parent1, parent2, rng, gid=f"evo_cx_{step}")
            # Apply light mutation after crossover
            child = mutate_genome(child, rng, gid=f"evo_cx_{step}", structural_prob=0.25)
            stage = "crossover"
        else:
            child = mutate_genome(parent1, rng, gid=f"evo_mut_{step}", structural_prob=0.55)
            stage = "mutation"

        evaluate_and_insert(child, stage)

        if (step + 1) % max(1, args.n_evo_steps // 4) == 0:
            top_fit = max(v["train_metrics"]["fitness"] for v in archive.values())
            print(
                f"  [Step {step+1:3d}/{args.n_evo_steps}] niches={len(archive):2d}/32 | "
                f"best_train_fit={top_fit:+.4f} | elapsed={time.time()-t_start:.1f}s"
            )

    # Sort surviving elites by train fitness
    sorted_elites = sorted(archive.values(), key=lambda x: x["train_metrics"]["fitness"], reverse=True)

    out_payload = {
        "tag": tag,
        "mode": args.mode,
        "symbol": args.symbol,
        "interval": args.interval,
        "horizon": horizon,
        "fee_bps": args.fee_bps,
        "use_positioning": args.use_positioning,
        "max_bars": args.max_bars,
        "splits": {"total": N, "train_end": train_end, "val_end": val_end},
        "total_evaluations": eval_count,
        "n_surviving_frameworks": len(sorted_elites),
        "elites": sorted_elites,
        "evolution_log": history,
    }

    arch_path = out_dir / f"{tag}_evolved_archive.json"
    arch_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    print(f"\n=== TOP 10 EVOLVED FOUNDATIONAL ARCHITECTURES (of {len(sorted_elites)} distinct survivors) ===")
    for i, item in enumerate(sorted_elites[:10]):
        tm = item["train_metrics"]
        sig = item["genome"]["signature"]
        print(
            f"  #{i+1:02d} [{item['niche']:18s}] fit={tm['fitness']:+.4f} "
            f"net5={tm['avg_phase_net5_bps']:+6.2f}bps (min_ph={tm['min_phase_net5_bps']:+6.2f}) "
            f"act={tm['active_ratio']:.2f} | {sig}"
        )
    print(f"[DONE] Saved evolved archive ({len(sorted_elites)} frameworks) to {arch_path}")


if __name__ == "__main__":
    main()
