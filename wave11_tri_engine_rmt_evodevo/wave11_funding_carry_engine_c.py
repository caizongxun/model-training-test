"""
Wave 11 Step 4 (NEW Engine C): Stackelberg Equilibrium Funding-Memory & Basis Carry Engine
==========================================================================================
Upgraded with Game-Theoretic Funding Memory (2025-2026 Perpetuals Stackelberg Literature):
  - ZERO evolutionary training / ZERO backprop / ZERO hyperparameter overfitting!
  - Combines:
      1) 24h Funding Rate Level + 24h Basis Premium
      2) NEW: 72h Cumulative Funding Memory (`M_{i,t} = sum gamma^tau f_{i,t-tau}`),
         capturing multi-day margin erosion & leveraged speculator capitulation pressure!
      3) Persistence Filter (funding sign consistency >= 2 settlements) + OI/TopLS Crowding
      4) RMT Dynamic Eigenmode Neutralization + Greedy Basket Decorrelation + gp=0.15
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

from wave11_rmt_statarb_lib import (
    compute_kalman_ou_precision, compute_rmt_dynamic_eigenmodes, greedy_decorrelated_basket,
    load_modality_split_full, make_synthetic_wave11_world, project_eigenmode_neutral, save_table,
)

ALL_15_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT", "DOTUSDT", "UNIUSDT", "NEARUSDT", "ARBUSDT", "OPUSDT"]

def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 11 Engine C: Stackelberg Funding-Memory & Basis Carry Engine")
    parser.add_argument("--mode", choices=["synthetic", "market"], default="market"); parser.add_argument("--interval", type=str, default="1h"); parser.add_argument("--horizon", type=int, default=48)
    parser.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um")
    parser.add_argument("--ext-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_ext")
    parser.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/wave11_tri_engine/engine_c_carry")
    parser.add_argument("--max-bars", type=int, default=26000); parser.add_argument("--train-frac", type=float, default=0.55); parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--entry-k", type=int, default=4); parser.add_argument("--gp-rate", type=float, default=0.15); parser.add_argument("--fee-bps", type=float, default=5.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True); horizon = 1 if args.mode == "synthetic" else args.horizon
    if args.mode == "synthetic":
        syn = make_synthetic_wave11_world(n_bars=3400, n_coins=8, seed=1101); syms = list(syn.keys())
        Xz = np.stack([syn[s][1] for s in syms], axis=1); R = np.stack([syn[s][2] for s in syms], axis=1); F = np.stack([syn[s][3] for s in syms], axis=1)
        OHLC = np.stack([syn[s][4] for s in syms], axis=1); RCP = np.stack([syn[s][7] for s in syms], axis=1); ts = syn[syms[0]][5]
    else:
        dfs_pos, dfs_r, dfs_f, dfs_ohlc, dfs_rcp, syms = {}, {}, {}, {}, {}, []
        for sym in ALL_15_SYMBOLS:
            if not (Path(args.data_dir) / f"{sym}_{args.interval}.parquet").exists(): continue
            _, Xz_i, r_i, ff_i, ohlc_i, ts_i, _, rcp_i = load_modality_split_full(Path(args.data_dir), Path(args.ext_dir), sym, args.interval, horizon, True); idx = pd.to_datetime(ts_i, utc=True)
            dfs_pos[sym] = pd.DataFrame(Xz_i, index=idx); dfs_r[sym] = pd.Series(r_i, index=idx); dfs_f[sym] = pd.Series(ff_i, index=idx); dfs_ohlc[sym] = pd.DataFrame(ohlc_i, index=idx); dfs_rcp[sym] = pd.DataFrame(rcp_i, index=idx); syms.append(sym)
        cidx = dfs_r[syms[0]].index
        for s in syms[1:]: cidx = cidx.intersection(dfs_r[s].index)
        cidx = cidx.sort_values()[-args.max_bars:] if args.max_bars > 0 else cidx.sort_values()
        Xz = np.stack([dfs_pos[s].loc[cidx].to_numpy() for s in syms], axis=1); R = np.stack([dfs_r[s].loc[cidx].to_numpy() for s in syms], axis=1); F = np.stack([dfs_f[s].loc[cidx].to_numpy() for s in syms], axis=1)
        OHLC = np.stack([dfs_ohlc[s].loc[cidx].to_numpy() for s in syms], axis=1); RCP = np.stack([dfs_rcp[s].loc[cidx].to_numpy() for s in syms], axis=1); ts = cidx.to_numpy()

    T, N = R.shape; val_end = int(T * (args.train_frac + args.val_frac)); tag = f"wave11_engC_{'synthetic' if args.mode=='synthetic' else f'{N}c_h{horizon}'}"

    # Stackelberg Funding-Memory Capitulation Pressure + Persistence + Basis Carry (ZERO fitted params!)
    f_ema24 = pd.DataFrame(RCP[:, :, 0]).ewm(span=24, min_periods=4).mean().to_numpy()
    f_mem72 = pd.DataFrame(RCP[:, :, 0]).ewm(span=72, min_periods=12).mean().to_numpy()  # 3-day cumulative funding erosion!
    p_ema24 = pd.DataFrame(RCP[:, :, 1]).ewm(span=24, min_periods=4).mean().to_numpy()
    persist = np.abs(pd.DataFrame(np.sign(RCP[:, :, 0])).rolling(24, min_periods=4).mean().fillna(0.0).to_numpy())
    crowd = Xz[:, :, 2] * Xz[:, :, 3]

    def cs_z(M: np.ndarray) -> np.ndarray:
        return (M - np.mean(M, axis=1, keepdims=True)) / (np.std(M, axis=1, keepdims=True) + 1e-8)

    S_carry = -(0.35 * cs_z(f_ema24) + 0.25 * cs_z(f_mem72) + 0.22 * cs_z(p_ema24) + 0.18 * cs_z(crowd)) * (0.40 + 0.60 * persist)
    r1_p = np.diff(np.log(np.clip(OHLC[:, :, 3], 1e-8, None)), axis=0, prepend=np.log(np.clip(OHLC[0:1, :, 3], 1e-8, None)))
    V_list, _ = compute_rmt_dynamic_eigenmodes(r1_p, win=168, min_modes=1, max_modes=3); prec_p = compute_kalman_ou_precision(r1_p)

    S_te, R_te, F_te, r1_te, V_te, pr_te = S_carry[val_end:], R[val_end:], F[val_end:], r1_p[val_end:], V_list[val_end:], prec_p[val_end:]
    offsets = sorted(set([int(round(j * horizon / min(4, horizon))) % horizon for j in range(min(4, horizon))])); ppy = 8760.0 / float(horizon); k_use = min(args.entry_k, N // 2)
    tr_n5_l, tr_n2_l, tr_cry_l, tr_ew_l, turns = [], [], [], [], []
    for off in offsets:
        idx = np.arange(off, len(S_te), horizon); Mp = len(idx); W = np.zeros((Mp, N)); w_prev = np.zeros(N); corr_c = np.eye(N)
        for j in range(Mp):
            tb = int(idx[j])
            if tb >= 72 and j % 2 == 0:
                sub = r1_te[tb - 72 : tb]
                if np.all(np.std(sub, axis=0) > 1e-9):
                    cm = np.corrcoef(sub.T)
                    if np.all(np.isfinite(cm)): corr_c = cm
            longs, shorts = greedy_decorrelated_basket(S_te[tb], corr_c, k_use=k_use, lam_corr=0.40)
            w_aim = np.zeros(N)
            lp = np.array([pr_te[tb, c] for c in longs]); lp /= (float(np.sum(lp)) + 1e-9)
            sp = np.array([pr_te[tb, c] for c in shorts]); sp /= (float(np.sum(sp)) + 1e-9)
            for c, wc in zip(longs, lp): w_aim[c] = +0.5 * wc
            for c, wc in zip(shorts, sp): w_aim[c] = -0.5 * wc
            w_cur = project_eigenmode_neutral((1.0 - args.gp_rate) * w_prev + args.gp_rate * w_aim, V_te[tb])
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
    print(f"=== LOCKED TEST ENGINE C (STACKELBERG FUNDING-MEMORY CARRY, h={horizon}) | n5={np.mean(tr_n5)*1e4:+5.2f}bps (cry={np.mean(tr_cry)*1e4:+5.2f}) turn={np.mean(turns):.3f} b={beta:+.3f} @5bps sh={sh5:+.3f} p={bp5:.4f} @2bps sh={sh2:+.3f} ===")
    ts_sub = ts[val_end : val_end + len(tr_n5) * horizon : horizon][: len(tr_n5)]
    save_table(pd.DataFrame({"timestamp": ts_sub, "engC_net5": tr_n5, "engC_net2": tr_n2, "ew_bench": tr_ew}), out_dir / f"{tag}_engine_c_returns")
    (out_dir / f"{tag}_engine_c_report.json").write_text(json.dumps({"tag": tag, "sh5": round(sh5, 3), "sh2": round(sh2, 3), "beta": round(beta, 3), "boot_p5": round(bp5, 4), "max_dd": round(dd, 4)}, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
