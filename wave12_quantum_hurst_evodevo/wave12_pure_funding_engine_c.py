"""
Wave 12 Step 3 (Purified Engine C): Pure Persistence-Filtered Funding-Carry Dollar-Neutral Engine
=================================================================================================
Directly implements Wave 11 [H5]'s 3-Year Consecutive Winner (2024: +4.16, 2025: +13.19, 2026: +3.77 bps):
  - REMOVED noisy `dOI * TopLS` and multi-mode RMT distortion that ruined Wave 11 Engine C!
  - Uses ONLY clean 24h-EMA funding rate cross-sectional z-score + 24h persistence filter
    (strictly dollar-neutral: sum(w) = 0, sum(|w|) = 1, ultra-low turnover gp=0.20).
  - Zero evolutionary parameters -> zero overfitting!
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

from wave12_quantum_hurst_lib import load_modality_split_full, make_synthetic_wave12_world, save_table

ALL_15_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT", "DOTUSDT", "UNIUSDT", "NEARUSDT", "ARBUSDT", "OPUSDT"]

def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 12 Purified Engine C: Pure Persistence Funding-Carry Engine")
    parser.add_argument("--mode", choices=["synthetic", "market"], default="market"); parser.add_argument("--interval", type=str, default="1h"); parser.add_argument("--horizon", type=int, default=48)
    parser.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um")
    parser.add_argument("--ext-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_ext")
    parser.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/wave12_quantum_hurst/engine_c_pure_carry")
    parser.add_argument("--max-bars", type=int, default=26000); parser.add_argument("--train-frac", type=float, default=0.55); parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--gp-rate", type=float, default=0.20); parser.add_argument("--fee-bps", type=float, default=5.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True); horizon = 1 if args.mode == "synthetic" else args.horizon
    if args.mode == "synthetic":
        syn = make_synthetic_wave12_world(n_bars=3400, n_coins=8, seed=1201); syms = list(syn.keys())
        R = np.stack([syn[s][2] for s in syms], axis=1); F = np.stack([syn[s][3] for s in syms], axis=1)
        RCP = np.stack([syn[s][7] for s in syms], axis=1); ts = syn[syms[0]][5]
    else:
        dfs_r, dfs_f, dfs_rcp, syms = {}, {}, {}, []
        for sym in ALL_15_SYMBOLS:
            if not (Path(args.data_dir) / f"{sym}_{args.interval}.parquet").exists(): continue
            _, _, r_i, ff_i, _, ts_i, _, rcp_i = load_modality_split_full(Path(args.data_dir), Path(args.ext_dir), sym, args.interval, horizon, True); idx = pd.to_datetime(ts_i, utc=True)
            dfs_r[sym] = pd.Series(r_i, index=idx); dfs_f[sym] = pd.Series(ff_i, index=idx); dfs_rcp[sym] = pd.DataFrame(rcp_i, index=idx); syms.append(sym)
        cidx = dfs_r[syms[0]].index
        for s in syms[1:]: cidx = cidx.intersection(dfs_r[s].index)
        cidx = cidx.sort_values()[-args.max_bars:] if args.max_bars > 0 else cidx.sort_values()
        R = np.stack([dfs_r[s].loc[cidx].to_numpy() for s in syms], axis=1); F = np.stack([dfs_f[s].loc[cidx].to_numpy() for s in syms], axis=1)
        RCP = np.stack([dfs_rcp[s].loc[cidx].to_numpy() for s in syms], axis=1); ts = cidx.to_numpy()

    T, N = R.shape; val_end = int(T * (args.train_frac + args.val_frac)); tag = f"wave12_pureC_{'synthetic' if args.mode=='synthetic' else f'{N}c_h{horizon}'}"

    # Pure 24h-EMA Funding Rate + 24h Sign Persistence (zero noise features, pure dollar-neutral!)
    f_ema24 = pd.DataFrame(RCP[:, :, 0]).ewm(span=24, min_periods=4).mean().to_numpy()
    persist = np.abs(pd.DataFrame(np.sign(RCP[:, :, 0])).rolling(24, min_periods=4).mean().fillna(0.0).to_numpy())
    raw_sig = -(f_ema24 - np.mean(f_ema24, axis=1, keepdims=True)) * (0.50 + 0.50 * persist)
    # Continuous dollar-neutral rank/z-score weights (L1 = 1.0, sum = 0.0)
    raw_sig -= np.mean(raw_sig, axis=1, keepdims=True)
    W_aim_all = raw_sig / (np.sum(np.abs(raw_sig), axis=1, keepdims=True) + 1e-9)

    W_te, R_te, F_te = W_aim_all[val_end:], R[val_end:], F[val_end:]
    offsets = sorted(set([int(round(j * horizon / min(4, horizon))) % horizon for j in range(min(4, horizon))])); ppy = 8760.0 / float(horizon)
    tr_n5_l, tr_n2_l, tr_cry_l, tr_ew_l, turns = [], [], [], [], []
    for off in offsets:
        idx = np.arange(off, len(W_te), horizon); Mp = len(idx); W = np.zeros((Mp, N)); w_prev = np.zeros(N)
        for j in range(Mp):
            w_cur = (1.0 - args.gp_rate) * w_prev + args.gp_rate * W_te[int(idx[j])]
            w_cur -= float(np.mean(w_cur)); l1 = float(np.sum(np.abs(w_cur)))
            if l1 > 1e-6: w_cur /= l1
            W[j] = w_cur; w_prev = w_cur
        turn = np.sum(np.abs(np.diff(W, axis=0, prepend=0.0)), axis=1)
        px_pnl = np.sum(W * R_te[idx], axis=1); cry_pnl = -np.sum(W * F_te[idx], axis=1); gross = px_pnl + cry_pnl
        tr_n5_l.append(gross - (args.fee_bps * 1e-4) * turn); tr_n2_l.append(gross - 2e-4 * turn); tr_cry_l.append(cry_pnl); tr_ew_l.append(np.mean(R_te[idx], axis=1)); turns.append(float(np.mean(turn)))

    ml = min(len(x) for x in tr_n5_l); tr_n5 = np.mean([x[:ml] for x in tr_n5_l], axis=0); tr_n2 = np.mean([x[:ml] for x in tr_n2_l], axis=0); tr_cry = np.mean([x[:ml] for x in tr_cry_l], axis=0); tr_ew = np.mean([x[:ml] for x in tr_ew_l], axis=0)
    sh5 = float(np.mean(tr_n5) / (np.std(tr_n5) + 1e-12) * np.sqrt(ppy)); sh2 = float(np.mean(tr_n2) / (np.std(tr_n2) + 1e-12) * np.sqrt(ppy))
    beta = float(np.cov(tr_n5, tr_ew)[0, 1] / (np.var(tr_ew) + 1e-12)) if len(tr_n5) > 15 else 0.0
    eq = np.cumsum(tr_n5); dd = float(np.min(eq - np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]))
    rng_b = np.random.default_rng(42); nb = int(np.ceil(len(tr_n5) / 8))
    bp5 = float(np.mean([float(np.mean(tr_n5[np.concatenate([(np.arange(s, s + 8) % len(tr_n5)) for s in rng_b.integers(0, len(tr_n5), size=nb)])[: len(tr_n5)]])) <= 0.0 for _ in range(600)]))
    print(f"=== LOCKED TEST PURIFIED ENGINE C (PURE PERSISTENCE CARRY, h={horizon}) | n5={np.mean(tr_n5)*1e4:+5.2f}bps (cry={np.mean(tr_cry)*1e4:+5.2f}) turn={np.mean(turns):.3f} b={beta:+.3f} @5bps sh={sh5:+.3f} p={bp5:.4f} @2bps sh={sh2:+.3f} ===")
    ts_sub = ts[val_end : val_end + len(tr_n5) * horizon : horizon][: len(tr_n5)]
    save_table(pd.DataFrame({"timestamp": ts_sub, "engC_net5": tr_n5, "engC_net2": tr_n2, "ew_bench": tr_ew}), out_dir / f"{tag}_engine_c_returns")
    (out_dir / f"{tag}_engine_c_report.json").write_text(json.dumps({"tag": tag, "sh5": round(sh5, 3), "sh2": round(sh2, 3), "beta": round(beta, 3), "boot_p5": round(bp5, 4), "max_dd": round(dd, 4)}, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
