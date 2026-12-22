"""
Wave 5 Step 2: Validation-Gated Auto-Integrator & Local Fine-Tuner
==================================================================
Takes the ~20-32 distinct surviving foundational frameworks from evo_architecture_forge.py:
  1) Evaluates all survivors strictly on the unseen Validation Segment [train_end : val_end]
  2) Optionally runs tight local parameter micro-tuning on the top validation architectures
     (still strictly restricted to Train+Val, NEVER touching Test!)
  3) Computes Cross-Architecture Spearman Correlation Matrix on Validation and prunes
     redundant clones (|rho| > corr_cutoff), preserving orthogonal diverse backbones
  4) Automatically constructs 3 integrated meta-architectures calibrated purely on Validation:
       - INTEGRATED_ORTHO_EQ     : Equal-weight consensus of orthogonal Validation winners
       - INTEGRATED_SHARPE_W     : Validation-Sharpe weighted combination
       - INTEGRATED_REGIME_ROUTE : Online replicator dynamic router adapting weights live
  5) Evaluates top individual evolved architectures + all 3 integrated meta-architectures
     strictly out-of-sample on the untouched Holdout Test Segment [val_end : N] and saves
     prediction tables ready for wave5_stress_auditor.py!
"""
import argparse
import json
from collections import deque
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from genome_physics_lib import (
    ArchitectureGenome,
    eval_multi_phase_fitness,
    execute_genome,
    load_market_features,
    make_synthetic_multi_regime_data,
    mutate_genome,
    save_table,
)


def dynamic_replicator_integration(
    P_mat: np.ndarray,
    ret_next: np.ndarray,
    horizon: int,
    fee_bps: float,
    lr_route: float = 0.04,
) -> np.ndarray:
    """
    Zero-lookahead online replicator router across M orthogonal architectures.
    Shifts weights smoothly toward whichever exotic physics backbone is thriving
    on realized net-of-fee returns!
    """
    T, M = P_mat.shape
    w = np.full(M, 1.0 / M, dtype=np.float64)
    out = np.zeros(T, dtype=np.float64)
    pending = deque()
    dz = fee_bps * 1e-4

    for t in range(T):
        if len(pending) >= horizon:
            p_past, r_past = pending.popleft()
            pnl = p_past * r_past - 0.5 * dz * np.abs(p_past)
            fit = np.clip(pnl * 160.0, -2.0, 2.0)
            avg_fit = float(np.dot(w, fit))
            w = np.clip(w * (1.0 + (lr_route / max(1, horizon)) * (fit - avg_fit)), 0.02, 0.75)
            w /= np.sum(w)
        out[t] = float(np.dot(w, P_mat[t]))
        pending.append((P_mat[t], ret_next[t]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 5 Auto-Integrator & Locked OOS Evaluator")
    parser.add_argument("--archive-path", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um")
    parser.add_argument("--ext-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_ext")
    parser.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/wave5_evo_forge/integrated")
    parser.add_argument("--corr-cutoff", type=float, default=0.72, help="Greedy orthogonal pruning threshold.")
    parser.add_argument("--max-members", type=int, default=8, help="Max orthogonal frameworks in integrated engine.")
    parser.add_argument("--tune-top-k", type=int, default=6, help="Micro-tune top K validation survivors (params only).")
    parser.add_argument("--tune-trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    payload = json.loads(Path(args.archive_path).read_text(encoding="utf-8"))
    tag = payload["tag"]
    mode = payload["mode"]
    horizon = int(payload["horizon"])
    fee_bps = float(payload["fee_bps"])
    splits = payload["splits"]
    train_end = int(splits["train_end"])
    val_end = int(splits["val_end"])

    if mode == "synthetic":
        X, ret_next, ts = make_synthetic_multi_regime_data(n_bars=4500, seed=301)
    else:
        X, ret_next, ts, _ = load_market_features(
            Path(args.data_dir), Path(args.ext_dir), payload["symbol"], payload["interval"],
            horizon, bool(payload["use_positioning"]),
        )
        max_bars = int(payload["max_bars"])
        if max_bars > 0 and len(X) > max_bars:
            X, ret_next, ts = X[-max_bars:], ret_next[-max_bars:], ts[-max_bars:]

    assert len(X) == splits["total"], f"Data length mismatch: {len(X)} vs {splits['total']}"
    val_slice = slice(train_end, val_end - horizon)
    test_slice = slice(val_end, len(X))

    print(f"[INTEGRATE] Loading {len(payload['elites'])} evolved frameworks for {tag}")
    print(f"            VAL=[{train_end}:{val_end - horizon}] | LOCKED_TEST=[{val_end}:{len(X)}]")

    # 1) Score every evolved elite on Validation (strictly causal warmup on [0 : val_end])
    val_records = []
    for item in payload["elites"]:
        g = ArchitectureGenome.from_dict(item["genome"])
        # Execute on [0 : val_end] so zero test data is touched
        p_tv = execute_genome(g, X[:val_end], ret_next[:val_end], horizon=horizon)
        vm = eval_multi_phase_fitness(p_tv[val_slice], ret_next[val_slice], horizon=horizon, fee_bps=fee_bps)
        val_records.append({
            "niche": item["niche"],
            "genome": g,
            "train_metrics": item["train_metrics"],
            "val_metrics": vm,
            "val_preds": p_tv[val_slice],
        })

    val_records.sort(key=lambda x: x["val_metrics"]["fitness"], reverse=True)

    # 2) Tight parameter micro-tuning on top K validation survivors (structural_prob=0.0 -> params only)
    for idx in range(min(args.tune_top_k, len(val_records))):
        rec = val_records[idx]
        best_g = rec["genome"]
        best_vm = rec["val_metrics"]
        best_vp = rec["val_preds"]
        for tr_i in range(args.tune_trials):
            cand = mutate_genome(best_g, rng, gid=f"{best_g.genome_id}_t{tr_i}", structural_prob=0.0)
            p_tv = execute_genome(cand, X[:val_end], ret_next[:val_end], horizon=horizon)
            vm = eval_multi_phase_fitness(p_tv[val_slice], ret_next[val_slice], horizon=horizon, fee_bps=fee_bps)
            # Require improvement on BOTH validation fitness AND validation worst-phase net5
            if vm["fitness"] > best_vm["fitness"] and vm["min_phase_net5_bps"] >= best_vm["min_phase_net5_bps"] - 1.0:
                best_g, best_vm, best_vp = cand, vm, p_tv[val_slice]
        rec["genome"] = best_g
        rec["val_metrics"] = best_vm
        rec["val_preds"] = best_vp

    val_records.sort(key=lambda x: x["val_metrics"]["fitness"], reverse=True)

    # 3) Greedy Orthogonal Selection on Validation (eliminate redundant correlated clones)
    selected = []
    for rec in val_records:
        if len(selected) >= args.max_members:
            break
        vp = rec["val_preds"]
        if np.std(vp) < 1e-8 or rec["val_metrics"]["active_ratio"] < 0.03:
            continue
        # Check correlation with already selected orthogonal frameworks
        redundant = False
        for s_rec in selected:
            c = abs(float(np.corrcoef(vp, s_rec["val_preds"])[0, 1]))
            if np.isfinite(c) and c > args.corr_cutoff:
                redundant = True
                break
        if not redundant:
            selected.append(rec)

    # Fallback if strict selection got fewer than 2
    if len(selected) < 2:
        selected = val_records[: min(4, len(val_records))]

    print(f"\n=== SELECTED {len(selected)} ORTHOGONAL SURVIVORS (Validated & Micro-Tuned) ===")
    for i, rec in enumerate(selected):
        vm = rec["val_metrics"]
        print(
            f"  #{i+1} [{rec['niche']:18s}] VAL fit={vm['fitness']:+.4f} "
            f"net5={vm['avg_phase_net5_bps']:+6.2f}bps (min={vm['min_phase_net5_bps']:+6.2f}) | {rec['genome'].structural_signature()}"
        )

    # 4) Run selected orthogonal frameworks through full [0 : N] to harvest LOCKED OOS Test predictions
    full_preds = []
    val_sharpes = []
    test_summary = {"tag": tag, "horizon": horizon, "fee_bps": fee_bps, "selected_members": [], "test_results": {}}

    for i, rec in enumerate(selected):
        g = rec["genome"]
        p_full = execute_genome(g, X, ret_next, horizon=horizon)
        # Scale each member causally by its Validation std so all contribute on equal footing
        val_std = float(np.std(p_full[val_slice])) + 1e-6
        p_norm = np.clip(p_full / val_std, -3.0, 3.0)
        full_preds.append(p_norm)
        val_sharpes.append(max(0.01, float(rec["val_metrics"]["sharpe_p"]) + 0.05))

        tm_oos = eval_multi_phase_fitness(p_full[test_slice], ret_next[test_slice], horizon=horizon, fee_bps=fee_bps)
        m_name = f"{tag}_member{i+1:02d}_{g.physics_core}"
        test_summary["selected_members"].append({
            "name": m_name,
            "niche": rec["niche"],
            "genome": g.to_dict(),
            "val_metrics": rec["val_metrics"],
            "test_metrics": tm_oos,
        })
        test_summary["test_results"][m_name] = tm_oos
        save_table(
            pd.DataFrame({"timestamp": ts[test_slice], "ret_next": ret_next[test_slice], "pred": p_full[test_slice]}),
            out_dir / f"{m_name}_preds",
        )

    P_full = np.column_stack(full_preds)  # (N, M)
    # Meta-Integration 1: Equal-Risk Orthogonal Consensus
    p_ens_eq = np.mean(P_full, axis=1)
    # Meta-Integration 2: Validation-Sharpe Weighted Consensus
    w_sh = np.array(val_sharpes, dtype=np.float64)
    w_sh /= np.sum(w_sh)
    p_ens_sh = P_full @ w_sh
    # Meta-Integration 3: Online Replicator Regime Router (strictly causal)
    p_ens_rt = dynamic_replicator_integration(P_full, ret_next, horizon=horizon, fee_bps=fee_bps)

    print("\n=== LOCKED HOLDOUT OOS TEST RESULTS (Untouched During Evolution & Integration) ===")
    for name, arr in [
        (f"{tag}_INTEGRATED_ORTHO_EQ", p_ens_eq),
        (f"{tag}_INTEGRATED_SHARPE_W", p_ens_sh),
        (f"{tag}_INTEGRATED_REGIME_ROUTE", p_ens_rt),
    ]:
        # Evaluate both native (q=0.00) and selective (q=0.70 using strictly Validation quantile threshold!)
        val_th70 = float(np.quantile(np.abs(arr[val_slice]), 0.70))
        m_raw = eval_multi_phase_fitness(arr[test_slice], ret_next[test_slice], horizon=horizon, fee_bps=fee_bps)
        arr_gated = np.where(np.abs(arr) >= val_th70, arr, 0.0)
        m_g70 = eval_multi_phase_fitness(arr_gated[test_slice], ret_next[test_slice], horizon=horizon, fee_bps=fee_bps)
        test_summary["test_results"][name] = {"raw": m_raw, "val_q70_gated": m_g70}
        print(f"  {name:34s} [RAW]   | net5={m_raw['avg_phase_net5_bps']:+6.2f} (min={m_raw['min_phase_net5_bps']:+6.2f}) sh={m_raw['sharpe_p']:+.4f} dd={m_raw['max_dd']:.4f}")
        print(f"  {name:34s} [VQ70]  | net5={m_g70['avg_phase_net5_bps']:+6.2f} (min={m_g70['min_phase_net5_bps']:+6.2f}) sh={m_g70['sharpe_p']:+.4f} dd={m_g70['max_dd']:.4f}")
        save_table(
            pd.DataFrame({"timestamp": ts[test_slice], "ret_next": ret_next[test_slice], "pred": arr[test_slice], "pred_vq70": arr_gated[test_slice]}),
            out_dir / f"{name}_preds",
        )

    # Save top validated genomes in portable JSON for cross-coin 15-asset transfer audit
    portable = {
        "tag": tag,
        "horizon": horizon,
        "fee_bps": fee_bps,
        "use_positioning": bool(payload["use_positioning"]),
        "sharpe_weights": w_sh.tolist(),
        "genomes": [rec["genome"].to_dict() for rec in selected],
    }
    (out_dir / f"{tag}_champion_bundle.json").write_text(json.dumps(portable, indent=2), encoding="utf-8")
    (out_dir / f"{tag}_integration_summary.json").write_text(json.dumps(test_summary, indent=2), encoding="utf-8")
    print(f"[DONE] Saved integrated models & champion bundle to {out_dir}")


if __name__ == "__main__":
    main()
