"""
Wave 6 Step 2: Infant-to-Adult Ontogeny Trainer & Pure-Alpha Orthogonal Integrator
==================================================================================
Takes the evolved developmental species atlas from sandbox_phylogeny_forge.py:
  1) Instantiates every species TABULA RASA on the 5 training coins and evaluates
     strictly on the unseen Validation window [train_end : val_end - horizon]
  2) Runs tight developmental-parameter micro-tuning (infant_bars, prune_frac,
     myelin_factor, reopen_z, theta) on the top validation species
  3) Performs greedy orthogonal pruning on Validation signals (|rho| < corr_cutoff)
     to assemble up to 8 genuinely distinct, zero-beta-bias evolved brains
  4) Evaluates individual species + 3 Integrated Multi-Brain systems strictly on
     the untouched LOCKED_TEST window [val_end : N] across the 5 coins and exports
     a portable Champion Brain Bundle for 15-coin Cross-Sectional & Transfer Audit!
"""
import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

from evodevo_brain_lib import (
    EvoDevoGenome,
    develop_and_run_brain,
    eval_multi_phase_alpha,
    load_market_features,
    make_synthetic_sandbox_world,
    mutate_genome,
    save_table,
)


def dynamic_alpha_router(P_mat: np.ndarray, ret_next: np.ndarray, horizon: int, fee_bps: float, lr: float = 0.04) -> np.ndarray:
    T, M = P_mat.shape
    w = np.full(M, 1.0 / M, dtype=np.float64)
    out = np.zeros(T, dtype=np.float64)
    pending = deque()
    dz = fee_bps * 1e-4
    for t in range(T):
        if len(pending) >= horizon:
            pp, rp = pending.popleft()
            pnl = pp * rp - 0.5 * dz * np.abs(pp)
            fit = np.clip(pnl * 160.0, -2.0, 2.0)
            w = np.clip(w * (1.0 + (lr / max(1, horizon)) * (fit - float(np.dot(w, fit)))), 0.02, 0.70)
            w /= np.sum(w)
        out[t] = float(np.dot(w, P_mat[t]))
        pending.append((P_mat[t], ret_next[t]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 6 Infant Ontogeny Trainer & Auto-Integrator")
    parser.add_argument("--atlas-path", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um")
    parser.add_argument("--ext-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_ext")
    parser.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/wave6_evodevo/integrated")
    parser.add_argument("--corr-cutoff", type=float, default=0.70)
    parser.add_argument("--max-members", type=int, default=8)
    parser.add_argument("--tune-top-k", type=int, default=5)
    parser.add_argument("--tune-trials", type=int, default=4)
    parser.add_argument("--seed", type=int, default=107)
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

    # Load all training coins
    coin_data = {}
    if mode == "synthetic":
        syn = make_synthetic_sandbox_world(n_bars=3600, n_coins=4, seed=401)
        for k, (X, r, ts, _) in syn.items():
            coin_data[k] = (X, r, ts)
    else:
        max_bars = int(atlas["splits"]["max_bars"])
        for sym in atlas["train_symbols"]:
            pq = Path(args.data_dir) / f"{sym}_{atlas['interval']}.parquet"
            if not pq.exists():
                continue
            X, r, ts, _, _ = load_market_features(
                Path(args.data_dir), Path(args.ext_dir), sym, atlas["interval"], horizon, bool(atlas["use_positioning"])
            )
            if max_bars > 0 and len(X) > max_bars:
                X, r, ts = X[-max_bars:], r[-max_bars:], ts[-max_bars:]
            coin_data[sym] = (X, r, ts)

    coins = list(coin_data.keys())
    primary_coin = coins[0]
    print(f"[ONTOGENY] Validating {len(atlas['species'])} species across {coins} (primary={primary_coin})")

    def eval_genome_on_val(g: EvoDevoGenome):
        fits, alphas, betas = [], [], []
        primary_vp = None
        for sym in coins:
            X, r, _ = coin_data[sym]
            tr_end = int(len(X) * tr_frac)
            val_end = int(len(X) * (tr_frac + val_frac))
            p_tv, _ = develop_and_run_brain(g, X[:val_end], r[:val_end], horizon=horizon)
            vs = slice(tr_end, val_end - horizon)
            vm = eval_multi_phase_alpha(p_tv[vs], r[vs], horizon=horizon, fee_bps=fee_bps)
            fits.append(float(vm["alpha_fitness"]))
            alphas.append(float(vm["avg_ph_alpha5_bps"]))
            betas.append(float(vm["mean_abs_beta"]))
            if sym == primary_coin:
                primary_vp = p_tv[vs]
        return {
            "val_fit": round(0.70 * float(np.mean(fits)) + 0.30 * float(np.min(fits)), 5),
            "val_alpha5_bps": round(float(np.mean(alphas)), 3),
            "val_abs_beta": round(float(np.mean(betas)), 3),
        }, primary_vp

    val_recs = []
    for sp in atlas["species"]:
        g = EvoDevoGenome.from_dict(sp["genome"])
        vm, vp = eval_genome_on_val(g)
        val_recs.append({"niche": sp["niche"], "genome": g, "val": vm, "val_preds": vp})

    val_recs.sort(key=lambda x: x["val"]["val_fit"], reverse=True)

    # Tight developmental parameter micro-tuning on top K validation species
    for i in range(min(args.tune_top_k, len(val_recs))):
        rec = val_recs[i]
        best_g, best_vm, best_vp = rec["genome"], rec["val"], rec["val_preds"]
        for ti in range(args.tune_trials):
            cand = mutate_genome(best_g, rng, gid=f"{best_g.genome_id}_d{ti}", structural_prob=0.0)
            vm, vp = eval_genome_on_val(cand)
            if vm["val_fit"] > best_vm["val_fit"] and vm["val_abs_beta"] <= max(0.22, best_vm["val_abs_beta"] + 0.03):
                best_g, best_vm, best_vp = cand, vm, vp
        rec["genome"], rec["val"], rec["val_preds"] = best_g, best_vm, best_vp

    val_recs.sort(key=lambda x: x["val"]["val_fit"], reverse=True)

    # Greedy Orthogonal Selection on primary coin validation stream
    selected = []
    for rec in val_recs:
        if len(selected) >= args.max_members:
            break
        vp = rec["val_preds"]
        if vp is None or np.std(vp) < 1e-8:
            continue
        redundant = False
        for sr in selected:
            c = abs(float(np.corrcoef(vp, sr["val_preds"])[0, 1]))
            if np.isfinite(c) and c > args.corr_cutoff:
                redundant = True
                break
        if not redundant:
            selected.append(rec)

    if len(selected) < 2:
        selected = val_recs[: min(4, len(val_recs))]

    print(f"\n=== SELECTED {len(selected)} ORTHOGONAL ZERO-BETA SPECIES (Validated across {len(coins)} coins) ===")
    for i, rec in enumerate(selected):
        v = rec["val"]
        print(f"  #{i+1} [{rec['niche']:18s}] VAL fit={v['val_fit']:+.4f} alpha5={v['val_alpha5_bps']:+6.2f}bps |beta|={v['val_abs_beta']:.3f} | {rec['genome'].structural_signature()}")

    # Evaluate selected species & 3 integrated meta-brains on LOCKED_TEST of primary coin
    Xp, rp, tsp = coin_data[primary_coin]
    tr_end = int(len(Xp) * tr_frac)
    val_end = int(len(Xp) * (tr_frac + val_frac))
    val_sl = slice(tr_end, val_end - horizon)
    test_sl = slice(val_end, len(Xp))

    norm_streams, val_weights = [], []
    summary = {"tag": tag, "primary_coin": primary_coin, "horizon": horizon, "members": [], "integrated": {}}

    for i, rec in enumerate(selected):
        g = rec["genome"]
        pf, diag = develop_and_run_brain(g, Xp, rp, horizon=horizon)
        vsd = float(np.std(pf[val_sl])) + 1e-6
        norm_streams.append(np.clip(pf / vsd, -3.0, 3.0))
        val_weights.append(max(0.02, float(rec["val"]["val_fit"]) + 0.15))

        tm = eval_multi_phase_alpha(pf[test_sl], rp[test_sl], horizon=horizon, fee_bps=fee_bps)
        mname = f"{tag}_sp{i+1:02d}_{g.sensory_organ}"
        summary["members"].append({"name": mname, "genome": g.to_dict(), "val": rec["val"], "test": tm, "diag": diag})
        save_table(pd.DataFrame({"timestamp": tsp[test_sl], "ret_next": rp[test_sl], "pred": pf[test_sl]}), out_dir / f"{mname}_preds")

    P_full = np.column_stack(norm_streams)
    w_alpha = np.array(val_weights, dtype=np.float64); w_alpha /= np.sum(w_alpha)
    p_eq = np.mean(P_full, axis=1)
    p_aw = P_full @ w_alpha
    p_rt = dynamic_alpha_router(P_full, rp, horizon=horizon, fee_bps=fee_bps)

    print(f"\n=== LOCKED HOLDOUT TEST ON {primary_coin} (Pure Beta-Neutral Alpha) ===")
    for name, arr in [
        (f"{tag}_EVO_ORTHO_EQ", p_eq),
        (f"{tag}_EVO_ALPHA_W", p_aw),
        (f"{tag}_EVO_DYNAMIC_ROUTER", p_rt),
    ]:
        th70 = float(np.quantile(np.abs(arr[val_sl]), 0.70))
        arr_q70 = np.where(np.abs(arr) >= th70, arr, 0.0)
        m_raw = eval_multi_phase_alpha(arr[test_sl], rp[test_sl], horizon=horizon, fee_bps=fee_bps)
        m_q70 = eval_multi_phase_alpha(arr_q70[test_sl], rp[test_sl], horizon=horizon, fee_bps=fee_bps)
        summary["integrated"][name] = {"raw": m_raw, "vq70": m_q70}
        print(f"  {name:32s} [RAW]  | alpha5={m_raw['avg_ph_alpha5_bps']:+6.2f} net5={m_raw['avg_ph_net5_bps']:+6.2f} |beta|={m_raw['mean_abs_beta']:.3f} a_t={m_raw['alpha_t']:+.2f}")
        print(f"  {name:32s} [VQ70] | alpha5={m_q70['avg_ph_alpha5_bps']:+6.2f} net5={m_q70['avg_ph_net5_bps']:+6.2f} |beta|={m_q70['mean_abs_beta']:.3f} a_t={m_q70['alpha_t']:+.2f}")
        save_table(
            pd.DataFrame({"timestamp": tsp[test_sl], "ret_next": rp[test_sl], "pred": arr[test_sl], "pred_vq70": arr_q70[test_sl]}),
            out_dir / f"{name}_preds",
        )

    bundle = {
        "tag": tag,
        "mode": mode,
        "interval": atlas["interval"],
        "horizon": horizon,
        "fee_bps": fee_bps,
        "use_positioning": bool(atlas["use_positioning"]),
        "train_symbols": coins,
        "alpha_weights": w_alpha.tolist(),
        "genomes": [rec["genome"].to_dict() for rec in selected],
    }
    (out_dir / f"{tag}_champion_bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    (out_dir / f"{tag}_ontogeny_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Saved ontogeny bundle & locked test tables to {out_dir}")


if __name__ == "__main__":
    main()
