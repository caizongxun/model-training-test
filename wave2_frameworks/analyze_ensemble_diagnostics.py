"""
Cross-Framework Diagnostics & Consensus Sniper Analyzer
Reads outputs from Wave 1 (five_frameworks/) and Wave 2 (wave2_frameworks/),
computes cross-model prediction correlation matrix, tests multi-paradigm consensus
(e.g., HLCFN_raw + XGB + HDC + Wave-2 engines), checks volatility naive baseline,
and performs first-half vs second-half regime stability split.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def load_table(path_no_ext: Path) -> pd.DataFrame:
    pq = path_no_ext.with_suffix(".parquet")
    cs = path_no_ext.with_suffix(".csv")
    if pq.exists():
        return pd.read_parquet(pq)
    if cs.exists():
        return pd.read_csv(cs)
    raise FileNotFoundError(f"Neither {pq} nor {cs} exists")


def score_series(p: np.ndarray, r: np.ndarray, horizon: int, q: float, fee_bps: float) -> dict:
    idx = np.arange(0, len(p), horizon)
    ph, rh = p[idx], r[idx]
    th = float(np.quantile(np.abs(ph), q)) if q > 0 else 0.0
    pos = np.where(np.abs(ph) > th, np.sign(ph), 0.0)
    turn = np.abs(np.diff(pos, prepend=0.0))
    gross = pos * rh
    net_5 = gross - (fee_bps * 1e-4) * turn
    net_2 = gross - (2.0 * 1e-4) * turn
    act = pos != 0.0
    n_act = int(np.sum(act))
    return {
        "n_active": n_act,
        "act_dir": round(float(np.mean(pos[act] == np.sign(rh[act]))) if n_act > 0 else 0.0, 5),
        "gross_bps": round(float(np.mean(gross[act]) * 1e4) if n_act > 0 else 0.0, 3),
        "net5_bps": round(float(np.sum(net_5) / max(n_act, 1) * 1e4) if n_act > 0 else 0.0, 3),
        "net2_bps": round(float(np.sum(net_2) / max(n_act, 1) * 1e4) if n_act > 0 else 0.0, 3),
        "cum_net5": round(float(np.sum(net_5)), 5),
        "cum_net2": round(float(np.sum(net_2)), 5),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Wave 1 & Wave 2 prediction files.")
    parser.add_argument(
        "--w1-dir",
        type=str,
        default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/five_frameworks",
    )
    parser.add_argument(
        "--w2-dir",
        type=str,
        default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/wave2_frameworks",
    )
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--fee-bps", type=float, default=5.0)
    args = parser.parse_args()

    w1 = Path(args.w1_dir)
    w2 = Path(args.w2_dir)

    # 1) Check Volatility Naive Always-Negative Baseline
    vol_base = w1 / "BTCUSDT_1h_vol_h4_predictions"
    if vol_base.with_suffix(".parquet").exists() or vol_base.with_suffix(".csv").exists():
        vdf = load_table(vol_base)
        r_vol = vdf["ret_next"].to_numpy()
        always_neg_acc = float(np.mean(r_vol < 0.0))
        print(f"=== Volatility Naive Always-Contraction Baseline ===")
        print(f"  fraction(fwd_vol < past_96h_std) = {always_neg_acc:.5f}")
        for col in [c for c in vdf.columns if c.startswith("pred_")]:
            p = vdf[col].to_numpy()
            acc = float(np.mean(np.sign(p) == np.sign(r_vol)))
            ic = float(spearmanr(p, r_vol).statistic)
            print(f"  {col:24s} | dir_acc={acc:.5f} (lift vs naive={acc - always_neg_acc:+.5f}) | spearman={ic:.5f}")

    # 2) Align all BTCUSDT_1h h=4 return prediction streams across Wave 1 & Wave 2
    streams = {}
    base_ret = w1 / "BTCUSDT_1h_ret_h4_predictions"
    if base_ret.with_suffix(".parquet").exists() or base_ret.with_suffix(".csv").exists():
        bdf = load_table(base_ret)
        bdf["timestamp"] = pd.to_datetime(bdf["timestamp"], utc=True)
        for col in ["pred_ridge_online", "pred_hlcfn_raw", "pred_hlcfn_hysteretic", "pred_xgb_control"]:
            if col in bdf.columns:
                streams[col.replace("pred_", "")] = bdf[["timestamp", "ret_next", col]].rename(columns={col: "pred"})

    single_files = {
        "hdc": w1 / "hdc_BTCUSDT_1h_h4_preds",
        "hodge_grad": w1 / "hodge_BTCUSDT_1h_h4_preds",
        "lv_ecology": w2 / "lv_ecology_BTCUSDT_1h_h4_preds",
        "ncd": w2 / "ncd_BTCUSDT_1h_h4_preds",
        "optn": w2 / "optn_BTCUSDT_1h_h4_preds",
        "wasserstein": w2 / "wasserstein_BTCUSDT_1h_h4_preds",
    }
    for name, path_stem in single_files.items():
        if path_stem.with_suffix(".parquet").exists() or path_stem.with_suffix(".csv").exists():
            df = load_table(path_stem)
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            pcol = "pred_grad" if name == "hodge_grad" else "pred"
            if pcol in df.columns:
                streams[name] = df[["timestamp", "ret_next", pcol]].rename(columns={pcol: "pred"})

    if len(streams) < 2:
        print("[INFO] Fewer than 2 aligned prediction files found; run Wave 1/2 market tests first.")
        return

    keys = list(streams.keys())
    merged = streams[keys[0]].rename(columns={"pred": f"p_{keys[0]}"})
    for k in keys[1:]:
        sub = streams[k][["timestamp", "pred"]].rename(columns={"pred": f"p_{k}"})
        merged = merged.merge(sub, on="timestamp", how="inner")
    merged = merged.dropna().sort_values("timestamp").reset_index(drop=True)
    print(f"\n=== Aligned Common Sample Across {len(keys)} Paradigms: {len(merged)} bars ===")

    p_cols = [f"p_{k}" for k in keys]
    corr_mat = merged[p_cols].corr(method="spearman")
    print("\n--- Cross-Paradigm Prediction Spearman Correlation ---")
    print(corr_mat.round(3).to_string())

    # Z-score standardize each model causally (expanding std) and build Equal-Rank Non-Backprop Consensus
    non_bp = [k for k in keys if k not in ("xgb_control", "ridge_online")]
    z_list = []
    for k in non_bp:
        s = merged[f"p_{k}"]
        zs = s / (s.expanding(min_periods=100).std().clip(lower=1e-9))
        z_list.append(zs.clip(-3.0, 3.0).fillna(0.0).to_numpy())

    r_all = merged["ret_next"].to_numpy()
    if z_list:
        ens_non_bp = np.mean(np.vstack(z_list), axis=0)
        print("\n=== Non-Backprop Multi-Paradigm Consensus (All Non-XGB/Non-Ridge Models) ===")
        for q in [0.0, 0.75, 0.85, 0.92]:
            m_all = score_series(ens_non_bp, r_all, args.horizon, q, args.fee_bps)
            mid = len(r_all) // 2
            m_h1 = score_series(ens_non_bp[:mid], r_all[:mid], args.horizon, q, args.fee_bps)
            m_h2 = score_series(ens_non_bp[mid:], r_all[mid:], args.horizon, q, args.fee_bps)
            print(f"  [q={q:.2f}] FULL={m_all}")
            print(f"           H1={m_h1['gross_bps']}bps (acc={m_h1['act_dir']}) | H2={m_h2['gross_bps']}bps (acc={m_h2['act_dir']})")

    if "hlcfn_raw" in keys and "xgb_control" in keys:
        p1 = merged["p_hlcfn_raw"].to_numpy()
        p2 = merged["p_xgb_control"].to_numpy()
        z1 = p1 / (np.std(p1) + 1e-12)
        z2 = p2 / (np.std(p2) + 1e-12)
        agree = np.where(np.sign(z1) == np.sign(z2), 0.5 * (z1 + z2), 0.0)
        print("\n=== Agreement Filter: HLCFN_raw & XGB_control Same-Sign Consensus ===")
        for q in [0.0, 0.80, 0.90]:
            print(f"  [q={q:.2f}] {score_series(agree, r_all, args.horizon, q, args.fee_bps)}")


if __name__ == "__main__":
    main()
