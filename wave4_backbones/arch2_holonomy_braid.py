"""
Novel Backbone 2: Non-Abelian SO(6) Lie-Group Parallel-Transport & Holonomy Engine
Geometric Universe:
  Hidden sequence state is an orthogonal rotation frame R_t in the non-Abelian Lie
  Group SO(6) rather than a commutative vector in R^d. Closed loops of market events
  leave a nonzero antisymmetric curvature residue (Holonomy: 0.5*(R_t - R_t^T)),
  encoding strict non-commutative order (A then B != B then A).
  Uses vectorized batched Cayley transforms + fast Newton-Schulz SO(6) retraction,
  local Lie-algebra bivector alignment with Benna-Fusi slow-anchor consolidation,
  and a purged walk-forward evolutionary outer loop.
"""
import argparse
import json
from collections import deque
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def save_table(df: pd.DataFrame, path_no_ext: Path) -> None:
    try:
        df.to_parquet(path_no_ext.with_suffix(".parquet"), index=False)
    except ImportError:
        df.to_csv(path_no_ext.with_suffix(".csv"), index=False)


def load_market_features(
    data_dir: Path,
    ext_dir: Path,
    symbol: str,
    interval: str,
    horizon: int,
    use_positioning: bool,
    vol_win: int = 96,
):
    dp = data_dir / f"{symbol}_{interval}.parquet"
    df = pd.read_parquet(dp)
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], utc=True) if "close_time" in df.columns else df["open_time"]
    df = df.sort_values("open_time").reset_index(drop=True)

    close = df["close"].astype("float64")
    open_p, high, low, vol = (
        df["open"].astype("float64"),
        df["high"].astype("float64"),
        df["low"].astype("float64"),
        df["volume"].astype("float64"),
    )
    lr = np.log(close / close.shift(1))
    rng = (high - low).clip(lower=1e-12)
    imb = (
        (2.0 * df["taker_buy_base"].astype("float64") / (vol + 1e-12)) - 1.0
        if "taker_buy_base" in df.columns
        else (close - open_p) / rng
    )
    qv = np.log1p((df["quote_volume"].astype("float64") if "quote_volume" in df.columns else vol * close).clip(lower=0.0))
    rstd = lr.rolling(vol_win, min_periods=20).std().clip(lower=1e-8)

    feats = {
        "ret1": np.tanh(lr / (2.0 * rstd)),
        "ret4": np.tanh(lr.rolling(4).sum() / (4.0 * rstd)),
        "ret16": np.tanh(lr.rolling(16).sum() / (8.0 * rstd)),
        "body": ((close - open_p) / rng).clip(-1.0, 1.0),
        "imb": imb.clip(-1.0, 1.0),
        "imb_ma": imb.rolling(8).mean().clip(-1.0, 1.0),
        "vol_z": np.tanh((qv - qv.rolling(vol_win, min_periods=20).mean()) / (2.0 * qv.rolling(vol_win, min_periods=20).std().clip(lower=1e-8))),
        "rng_z": np.tanh((rng / close - (rng / close).rolling(vol_win, min_periods=20).mean()) / (2.0 * (rng / close).rolling(vol_win, min_periods=20).std().clip(lower=1e-8))),
    }

    pos_cols = []
    if use_positioning and ext_dir.exists():
        fp = ext_dir / f"{symbol}_funding.parquet"
        if fp.exists():
            ff = pd.read_parquet(fp)
            ff["funding_time"] = pd.to_datetime(ff["funding_time"], utc=True)
            df = pd.merge_asof(df, ff.sort_values("funding_time")[["funding_time", "funding_rate"]], left_on="close_time", right_on="funding_time", direction="backward")
            fs = df["funding_rate"].rolling(vol_win, min_periods=20).std().clip(lower=1e-8)
            feats["fund_z"] = np.tanh((df["funding_rate"] - df["funding_rate"].rolling(vol_win, min_periods=20).mean()) / (2.0 * fs)).fillna(0.0)
            pos_cols.append("fund_z")
        pp = ext_dir / f"{symbol}_premium_{interval}.parquet"
        if pp.exists():
            pf = pd.read_parquet(pp)
            pf["close_time"] = pd.to_datetime(pf["close_time"], utc=True)
            df = pd.merge_asof(df, pf.sort_values("close_time")[["close_time", "close"]].rename(columns={"close": "prem"}), on="close_time", direction="backward")
            ps = df["prem"].rolling(vol_win, min_periods=20).std().clip(lower=1e-8)
            feats["prem_z"] = np.tanh((df["prem"] - df["prem"].rolling(vol_win, min_periods=20).mean()) / (2.0 * ps)).fillna(0.0)
            pos_cols.append("prem_z")
        mp = ext_dir / f"{symbol}_metrics_1h.parquet"
        if mp.exists():
            mf = pd.read_parquet(mp)
            mf["available_time"] = pd.to_datetime(mf["available_time"], utc=True)
            df = pd.merge_asof(df, mf.sort_values("available_time"), left_on="close_time", right_on="available_time", direction="backward")
            oi_d = np.log((df["sum_open_interest"] + 1e-6) / (df["sum_open_interest"].shift(4) + 1e-6))
            feats["oi_d_z"] = np.tanh(oi_d / (2.0 * oi_d.rolling(vol_win, min_periods=20).std().clip(lower=1e-8))).fillna(0.0)
            pos_cols.append("oi_d_z")
            for cname, fname in [
                ("sum_toptrader_long_short_ratio", "top_ls_z"),
                ("count_long_short_ratio", "glob_ls_z"),
                ("sum_taker_long_short_vol_ratio", "taker_ls_z"),
            ]:
                if cname in df.columns:
                    lv = np.log(df[cname].clip(lower=1e-4))
                    ls = lv.rolling(vol_win, min_periods=20).std().clip(lower=1e-8)
                    feats[fname] = np.tanh((lv - lv.rolling(vol_win, min_periods=20).mean()) / (2.0 * ls)).fillna(0.0)
                    pos_cols.append(fname)

    feat_df = pd.DataFrame(feats)
    ret_next = np.log(close.shift(-horizon) / close)
    valid = feat_df.notna().all(axis=1) & ret_next.notna()
    return (
        feat_df.loc[valid].to_numpy(dtype=np.float64),
        ret_next.loc[valid].to_numpy(dtype=np.float64),
        df.loc[valid, "open_time"].to_numpy(),
        pos_cols,
    )


def eval_net_utility(preds: np.ndarray, ret_next: np.ndarray, horizon: int, fee_bps: float, thresh: float = 0.0) -> dict:
    mask = np.isfinite(preds) & np.isfinite(ret_next)
    p, r = preds[mask], ret_next[mask]
    if len(p) < 40:
        return {"n_active": 0, "fitness": -99.0}
    idx = np.arange(0, len(p), horizon)
    ph, rh = p[idx], r[idx]
    pos = np.where(np.abs(ph) > thresh, np.sign(ph), 0.0)
    turn = np.abs(np.diff(pos, prepend=0.0))
    gross = pos * rh
    net5 = gross - (fee_bps * 1e-4) * turn
    net2 = gross - (2.0 * 1e-4) * turn

    act = pos != 0.0
    na = int(np.sum(act))
    act_ratio = float(na / len(idx))
    std5 = float(np.std(net5))
    sh5 = (float(np.mean(net5)) / std5) if std5 > 1e-12 else 0.0
    eq = np.cumsum(net5)
    dd = eq - np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    max_dd = float(np.min(dd))

    mid = len(net5) // 2
    s1 = float(np.mean(net5[:mid]) / (np.std(net5[:mid]) + 1e-12)) if mid > 10 else 0.0
    s2 = float(np.mean(net5[mid:]) / (np.std(net5[mid:]) + 1e-12)) if mid > 10 else 0.0
    act_pen = 0.25 if act_ratio < 0.03 else 0.0
    fitness = sh5 - 0.15 * abs(max_dd) - 0.20 * abs(s1 - s2) - act_pen

    return {
        "n_periods": int(len(idx)),
        "n_active": na,
        "active_ratio": round(act_ratio, 4),
        "pearson_ic": round(float(np.corrcoef(p, r)[0, 1]), 5) if np.std(p) > 1e-12 else 0.0,
        "spearman_ic": round(float(spearmanr(p, r).statistic), 5) if np.std(p) > 1e-12 else 0.0,
        "act_dir": round(float(np.mean(pos[act] == np.sign(rh[act]))) if na > 0 else 0.0, 5),
        "gross_bps": round(float(np.mean(gross[act]) * 1e4) if na > 0 else 0.0, 3),
        "net5_bps": round(float(np.sum(net5) / max(na, 1) * 1e4) if na > 0 else 0.0, 3),
        "net2_bps": round(float(np.sum(net2) / max(na, 1) * 1e4) if na > 0 else 0.0, 3),
        "cum_net5": round(float(np.sum(net5)), 5),
        "avg_turn": round(float(np.mean(turn)), 4),
        "sharpe_p": round(sh5, 4),
        "max_dd": round(max_dd, 4),
        "fitness": round(float(fitness), 5),
    }



def build_feature_to_so_proj(n_features: int, d_group: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pairs_i, pairs_j = np.triu_indices(d_group, k=1)
    P = len(pairs_i)
    proj = np.zeros((n_features, P), dtype=np.float64)
    # Assign non-commuting plane pairs so distinct features share one axis and generate nonzero Lie brackets!
    for k in range(n_features):
        p1 = k % P
        p2 = (k * 3 + 4) % P
        proj[k, p1] = 1.0
        proj[k, p2] = 0.5 * (1.0 if k % 2 == 0 else -1.0)
    proj /= (np.linalg.norm(proj, axis=1, keepdims=True) + 1e-9)
    return proj, pairs_i, pairs_j


def batched_cayley_so(X: np.ndarray, proj: np.ndarray, pairs_i: np.ndarray, pairs_j: np.ndarray, d: int, omega_scale: float) -> np.ndarray:
    """Computes exact SO(d) Cayley rotation matrices U_t for all T bars in one vectorized call."""
    T = len(X)
    xc = np.clip(X, -1.0, 1.0)
    coeffs = (xc @ proj) * omega_scale  # (T, P)
    Om = np.zeros((T, d, d), dtype=np.float64)
    Om[:, pairs_i, pairs_j] = coeffs
    Om[:, pairs_j, pairs_i] = -coeffs
    Id = np.eye(d, dtype=np.float64)[None, :, :]
    # Exact orthogonal U = (I + 0.5*Om)^{-1} (I - 0.5*Om)
    return np.linalg.solve(Id + 0.5 * Om, Id - 0.5 * Om)


def run_holonomy_pass(X: np.ndarray, ret_next: np.ndarray, horizon: int, params: dict) -> np.ndarray:
    d = 6
    Id = np.eye(d, dtype=np.float64)
    Id3 = 3.0 * Id
    gamma = float(params["gamma_damp"])
    one_m_g = 1.0 - gamma
    lr_M = float(params["lr_M"])
    theta_hol = float(params["theta_hol"])
    dz = float(params["deadzone_bps"]) * 1e-4

    proj, pi, pj = build_feature_to_so_proj(X.shape[1], d)
    U_all = batched_cayley_so(X, proj, pi, pj, d, float(params["omega_scale"]))

    R = Id.copy()
    M_fast = np.zeros((d, d), dtype=np.float64)
    M_slow = np.zeros((d, d), dtype=np.float64)

    n = len(X)
    preds = np.zeros(n, dtype=np.float64)
    pending = deque()

    for t in range(n):
        if len(pending) >= horizon:
            tw_p, out_p, r_p = pending.popleft()
            if t % horizon == 0:
                if abs(r_p) <= dz:
                    target = 0.0
                else:
                    target = float(np.sign(r_p) * np.tanh((abs(r_p) - dz) / (2.5 * dz + 1e-6)))
                err = target - out_p
                pain = 2.0 if (out_p * r_p < 0.0 and abs(r_p) > dz) else 1.0
                dM = lr_M * pain * err * tw_p - 0.008 * (M_fast - M_slow)
                M_fast = np.clip(M_fast + dM, -3.0, 3.0)
                M_fast = 0.5 * (M_fast - M_fast.T)
                M_slow = 0.996 * M_slow + 0.004 * M_fast

        # Geodesic parallel transport + 2-step Newton-Schulz exact SO(6) retraction
        Rp = one_m_g * (R @ U_all[t]) + gamma * Id
        Rp = 0.5 * Rp @ (Id3 - Rp.T @ Rp)
        R = 0.5 * Rp @ (Id3 - Rp.T @ Rp)

        twist = 0.5 * (R - R.T)
        geo_dist = float(np.linalg.norm(R - Id))
        if geo_dist < theta_hol:
            out = 0.0
        else:
            out = float(np.tanh(float(np.sum(M_fast * twist))))

        preds[t] = out
        pending.append((twist, out, ret_next[t]))
    return preds


def walkforward_dual_loop(
    X: np.ndarray,
    ret_next: np.ndarray,
    horizon: int,
    fee_bps: float,
    train_len: int,
    test_len: int,
    n_candidates: int = 12,
    seed: int = 42,
) -> Tuple[np.ndarray, List[dict]]:
    rng = np.random.default_rng(seed)
    n = len(X)
    oos_preds = np.full(n, np.nan, dtype=np.float64)
    fold_logs = []

    start = train_len
    fold_id = 0
    while start < n - 50:
        end_test = min(n, start + test_len)
        tr_start = max(0, start - train_len)
        tr_end = start - horizon

        best_fit = -1e9
        best_p = {"gamma_damp": 0.14, "omega_scale": 0.55, "lr_M": 0.025, "theta_hol": 0.25, "deadzone_bps": 10.0}
        cands = [best_p]
        for _ in range(n_candidates - 1):
            cands.append({
                "gamma_damp": float(rng.uniform(0.05, 0.35)),
                "omega_scale": float(rng.uniform(0.25, 0.90)),
                "lr_M": float(10.0 ** rng.uniform(-2.5, -1.1)),
                "theta_hol": float(rng.uniform(0.05, 0.85)),
                "deadzone_bps": float(rng.uniform(4.0, 22.0)),
            })

        warm = min(300, (tr_end - tr_start) // 4)
        for p in cands:
            pr = run_holonomy_pass(X[tr_start:tr_end], ret_next[tr_start:tr_end], horizon, p)
            ev = eval_net_utility(pr[warm:], ret_next[tr_start + warm : tr_end], horizon, fee_bps, thresh=0.0)
            if ev["fitness"] > best_fit:
                best_fit = ev["fitness"]
                best_p = p

        for _ in range(4):
            cand = {
                "gamma_damp": float(np.clip(best_p["gamma_damp"] * rng.uniform(0.75, 1.25), 0.03, 0.50)),
                "omega_scale": float(np.clip(best_p["omega_scale"] * rng.uniform(0.75, 1.25), 0.15, 1.15)),
                "lr_M": float(np.clip(best_p["lr_M"] * rng.uniform(0.65, 1.45), 0.001, 0.10)),
                "theta_hol": float(np.clip(best_p["theta_hol"] * rng.uniform(0.75, 1.25), 0.0, 1.20)),
                "deadzone_bps": float(np.clip(best_p["deadzone_bps"] * rng.uniform(0.75, 1.25), 2.0, 30.0)),
            }
            pr = run_holonomy_pass(X[tr_start:tr_end], ret_next[tr_start:tr_end], horizon, cand)
            ev = eval_net_utility(pr[warm:], ret_next[tr_start + warm : tr_end], horizon, fee_bps, thresh=0.0)
            if ev["fitness"] > best_fit:
                best_fit = ev["fitness"]
                best_p = cand

        full_seg = run_holonomy_pass(X[tr_start:end_test], ret_next[tr_start:end_test], horizon, best_p)
        oos_preds[start:end_test] = full_seg[start - tr_start :]
        fold_logs.append({"fold": fold_id, "oos_start": start, "oos_end": end_test, "train_fitness": round(best_fit, 4), "params": best_p})
        fold_id += 1
        start = end_test

    return oos_preds, fold_logs


def make_synthetic_holonomy_data(n_bars: int = 4500, seed: int = 211):
    """
    Non-Abelian commutator puzzle:
      Loop (+f0, +f1, -f0, -f1) has ZERO net sum over 4 bars, leaves positive holonomy -> Up!
      Loop (+f1, +f0, -f1, -f0) has ZERO net sum over 4 bars, leaves negative holonomy -> Down!
    """
    rng = np.random.default_rng(seed)
    X = np.clip(rng.normal(0.0, 0.22, size=(n_bars, 8)), -1.0, 1.0)
    r = rng.normal(0.0, 0.0012, size=n_bars)
    t = 10
    while t < n_bars - 6:
        mode = rng.choice([0, 1, 2], p=[0.45, 0.275, 0.275])
        if mode == 1:
            X[t, 0], X[t, 1] = 0.95, 0.0
            X[t + 1, 0], X[t + 1, 1] = 0.0, 0.95
            X[t + 2, 0], X[t + 2, 1] = -0.95, 0.0
            X[t + 3, 0], X[t + 3, 1] = 0.0, -0.95
            r[t + 3] = 0.0085 + rng.normal(0.0, 0.0012)
            t += 6
        elif mode == 2:
            X[t, 0], X[t, 1] = 0.0, 0.95
            X[t + 1, 0], X[t + 1, 1] = 0.95, 0.0
            X[t + 2, 0], X[t + 2, 1] = 0.0, -0.95
            X[t + 3, 0], X[t + 3, 1] = -0.95, 0.0
            r[t + 3] = -0.0085 + rng.normal(0.0, 0.0012)
            t += 6
        else:
            t += 4
    return X, r, np.arange(n_bars)


def main() -> None:
    parser = argparse.ArgumentParser(description="Novel Backbone 2: Non-Abelian SO(6) Holonomy Engine")
    parser.add_argument("--mode", choices=["synthetic", "market"], default="market")
    parser.add_argument("--symbol", type=str, default="BTCUSDT")
    parser.add_argument("--interval", type=str, default="1h")
    parser.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um")
    parser.add_argument("--ext-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_ext")
    parser.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/wave4_backbones")
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--max-bars", type=int, default=26000)
    parser.add_argument("--train-len", type=int, default=6000)
    parser.add_argument("--test-len", type=int, default=3000)
    parser.add_argument("--n-cands", type=int, default=12)
    parser.add_argument("--use-positioning", action="store_true")
    parser.add_argument("--fee-bps", type=float, default=5.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "synthetic":
        X, ret_next, ts = make_synthetic_holonomy_data()
        horizon, train_len, test_len, n_cands = 1, 1400, 1000, 10
        tag = "arch2_holonomy_synthetic"
        pos_cols = []
    else:
        X, ret_next, ts, pos_cols = load_market_features(
            Path(args.data_dir), Path(args.ext_dir), args.symbol, args.interval, args.horizon, args.use_positioning
        )
        if args.max_bars > 0 and len(X) > args.max_bars:
            X, ret_next, ts = X[-args.max_bars:], ret_next[-args.max_bars:], ts[-args.max_bars:]
        horizon, train_len, test_len, n_cands = args.horizon, args.train_len, args.test_len, args.n_cands
        ptag = "pos" if (args.use_positioning and pos_cols) else "px"
        tag = f"arch2_holonomy_{args.symbol}_{ptag}_{args.interval}_h{horizon}"

    preds, folds = walkforward_dual_loop(X, ret_next, horizon, args.fee_bps, train_len, test_len, n_candidates=n_cands)
    valid = np.isfinite(preds)
    print(f"=== {tag} (Non-Abelian SO(6) Holonomy, folds={len(folds)}, dim={X.shape[1]}) ===")
    summary = {"backbone": "NonAbelian_SO6_Holonomy", "tag": tag, "folds": folds, "quantiles": {}}
    fin_abs = np.abs(preds[valid])
    for q in [0.0, 0.70, 0.85, 0.90]:
        th = float(np.quantile(fin_abs, q)) if q > 0 else 0.0
        m = eval_net_utility(preds[valid], ret_next[valid], horizon, args.fee_bps, thresh=th)
        summary["quantiles"][f"q{q:.2f}"] = m
        print(f"  [q={q:.2f} th={th:.4f}] {m}")

    (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_table(pd.DataFrame({"timestamp": ts[valid], "ret_next": ret_next[valid], "pred": preds[valid]}), out_dir / f"{tag}_preds")
    print(f"[DONE] Saved {tag} to {out_dir}")


if __name__ == "__main__":
    main()
