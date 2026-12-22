"""
Novel Backbone 1: Dual Tropical (Max-Plus / Min-Plus) Bottleneck Sequence Automaton
Algebraic Universe:
  Replaces linear algebra (R, +, *) with Tropical Semirings:
    Max-Plus: a (+) b = max(a, b),  a (*) b = a + b   (Upper Breakout / Squeeze Geodesic)
    Min-Plus: a (+') b = min(a, b), a (*') b = a + b  (Lower Breakdown / Liquidation Geodesic)
  Zero multiplications in the core sequence transition; credit assignment traces
  only along the single winning critical path (tropical geodesic) inside a friction
  deadzone, paired with a purged walk-forward evolutionary outer loop.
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



class DualTropicalAutomaton:
    def __init__(
        self,
        n_features: int,
        n_states: int = 10,
        leak: float = 0.22,
        lr_trop: float = 0.015,
        theta_stick: float = 0.12,
        deadzone_bps: float = 10.0,
        reg: float = 0.002,
        seed: int = 42,
    ) -> None:
        self.D = n_features
        self.S = n_states
        self.idx_s = np.arange(n_states)
        self.leak = leak
        self.lr = lr_trop
        self.theta = theta_stick
        self.dz = deadzone_bps * 1e-4
        self.reg = reg

        rng = np.random.default_rng(seed)
        self.A_pos = rng.uniform(-0.8, -0.1, size=(n_states, n_states))
        np.fill_diagonal(self.A_pos, -0.05)
        self.A_neg = rng.uniform(0.1, 0.8, size=(n_states, n_states))
        np.fill_diagonal(self.A_neg, 0.05)

        self.n_in = 2 * n_features
        self.B_pos = rng.uniform(-0.5, 0.0, size=(n_states, self.n_in))
        self.B_neg = rng.uniform(0.0, 0.5, size=(n_states, self.n_in))
        self.c_pos = rng.uniform(-0.15, 0.15, size=n_states)
        self.c_neg = rng.uniform(-0.15, 0.15, size=n_states)

        self.h_max = np.zeros(n_states, dtype=np.float64)
        self.h_min = np.zeros(n_states, dtype=np.float64)

    def step_and_trace(self, u: np.ndarray) -> Tuple[float, tuple]:
        rec_pos = self.A_pos + (self.h_max - self.leak)
        j_pos = np.argmax(rec_pos, axis=1)
        rb_pos = rec_pos[self.idx_s, j_pos]

        in_pos = self.B_pos + u
        k_pos = np.argmax(in_pos, axis=1)
        ib_pos = in_pos[self.idx_s, k_pos]

        use_in_pos = ib_pos >= rb_pos
        self.h_max = np.clip(np.where(use_in_pos, ib_pos, rb_pos), -3.0, 3.0)

        rec_neg = self.A_neg + (self.h_min + self.leak)
        j_neg = np.argmin(rec_neg, axis=1)
        rb_neg = rec_neg[self.idx_s, j_neg]

        in_neg = self.B_neg + u
        k_neg = np.argmin(in_neg, axis=1)
        ib_neg = in_neg[self.idx_s, k_neg]

        use_in_neg = ib_neg <= rb_neg
        self.h_min = np.clip(np.where(use_in_neg, ib_neg, rb_neg), -3.0, 3.0)

        bull_scores = self.h_max + self.c_pos
        bear_scores = self.h_min + self.c_neg
        ib = int(np.argmax(bull_scores))
        ir = int(np.argmin(bear_scores))
        tension = float(bull_scores[ib] + bear_scores[ir])

        if abs(tension) <= self.theta:
            out = 0.0
        else:
            out = float(np.sign(tension) * np.tanh(abs(tension) - self.theta))

        trace = (
            ib, ir,
            bool(use_in_pos[ib]), int(j_pos[ib]), int(k_pos[ib]),
            bool(use_in_neg[ir]), int(j_neg[ir]), int(k_neg[ir]),
            out,
        )
        return out, trace

    def update_critical_path(self, trace: tuple, realized_ret: float) -> None:
        ib, ir, uip, jp, kp, uin, jn, kn, out_p = trace
        if abs(realized_ret) <= self.dz:
            target = 0.0
        else:
            target = float(np.sign(realized_ret) * np.tanh((abs(realized_ret) - self.dz) / (2.5 * self.dz + 1e-6)))

        err = target - out_p
        pain = 2.0 if (out_p * realized_ret < 0.0 and abs(realized_ret) > self.dz) else 1.0
        step = self.lr * pain * np.clip(err, -1.0, 1.0)

        self.c_pos[ib] = float(np.clip(self.c_pos[ib] + 0.5 * step, -1.5, 1.5))
        self.c_neg[ir] = float(np.clip(self.c_neg[ir] + 0.5 * step, -1.5, 1.5))

        if uip:
            self.B_pos[ib, kp] = float(np.clip(self.B_pos[ib, kp] + step, -2.5, 1.5))
        else:
            self.A_pos[ib, jp] = float(np.clip(self.A_pos[ib, jp] + step, -2.5, 0.2))

        if uin:
            self.B_neg[ir, kn] = float(np.clip(self.B_neg[ir, kn] + step, -1.5, 2.5))
        else:
            self.A_neg[ir, jn] = float(np.clip(self.A_neg[ir, jn] + step, -0.2, 2.5))

        self.c_pos *= (1.0 - self.reg)
        self.c_neg *= (1.0 - self.reg)


def run_tropical_pass(X: np.ndarray, ret_next: np.ndarray, horizon: int, params: dict, seed: int = 42) -> np.ndarray:
    model = DualTropicalAutomaton(
        n_features=X.shape[1],
        n_states=int(params["n_states"]),
        leak=float(params["leak"]),
        lr_trop=float(params["lr_trop"]),
        theta_stick=float(params["theta_stick"]),
        deadzone_bps=float(params["deadzone_bps"]),
        seed=seed,
    )
    xc = np.clip(X, -1.0, 1.0)
    U_all = np.hstack([xc, -xc])
    n = len(X)
    preds = np.zeros(n, dtype=np.float64)
    pending = deque()
    for t in range(n):
        if len(pending) >= horizon:
            tr_p, r_p = pending.popleft()
            if t % horizon == 0:
                model.update_critical_path(tr_p, r_p)
        out, tr = model.step_and_trace(U_all[t])
        preds[t] = out
        pending.append((tr, ret_next[t]))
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
        best_p = {"n_states": 10, "leak": 0.22, "lr_trop": 0.015, "theta_stick": 0.12, "deadzone_bps": 10.0}
        cands = [best_p]
        for _ in range(n_candidates - 1):
            cands.append({
                "n_states": int(rng.choice([8, 10, 12])),
                "leak": float(rng.uniform(0.08, 0.45)),
                "lr_trop": float(10.0 ** rng.uniform(-2.6, -1.3)),
                "theta_stick": float(rng.uniform(0.02, 0.40)),
                "deadzone_bps": float(rng.uniform(4.0, 22.0)),
            })

        warm = min(300, (tr_end - tr_start) // 4)
        for p in cands:
            pr = run_tropical_pass(X[tr_start:tr_end], ret_next[tr_start:tr_end], horizon, p, seed=42)
            ev = eval_net_utility(pr[warm:], ret_next[tr_start + warm : tr_end], horizon, fee_bps, thresh=0.0)
            if ev["fitness"] > best_fit:
                best_fit = ev["fitness"]
                best_p = p

        for _ in range(4):
            cand = {
                "n_states": best_p["n_states"],
                "leak": float(np.clip(best_p["leak"] * rng.uniform(0.75, 1.25), 0.05, 0.60)),
                "lr_trop": float(np.clip(best_p["lr_trop"] * rng.uniform(0.65, 1.45), 0.001, 0.08)),
                "theta_stick": float(np.clip(best_p["theta_stick"] * rng.uniform(0.75, 1.25), 0.0, 0.60)),
                "deadzone_bps": float(np.clip(best_p["deadzone_bps"] * rng.uniform(0.75, 1.25), 2.0, 30.0)),
            }
            pr = run_tropical_pass(X[tr_start:tr_end], ret_next[tr_start:tr_end], horizon, cand, seed=42)
            ev = eval_net_utility(pr[warm:], ret_next[tr_start + warm : tr_end], horizon, fee_bps, thresh=0.0)
            if ev["fitness"] > best_fit:
                best_fit = ev["fitness"]
                best_p = cand

        full_seg = run_tropical_pass(X[tr_start:end_test], ret_next[tr_start:end_test], horizon, best_p, seed=42)
        oos_preds[start:end_test] = full_seg[start - tr_start :]
        fold_logs.append({"fold": fold_id, "oos_start": start, "oos_end": end_test, "train_fitness": round(best_fit, 4), "params": best_p})
        fold_id += 1
        start = end_test

    return oos_preds, fold_logs


def make_synthetic_tropical_data(n_bars: int = 4500, seed: int = 201):
    rng = np.random.default_rng(seed)
    X = np.clip(rng.normal(0.0, 0.35, size=(n_bars, 8)), -1.0, 1.0)
    r = rng.normal(0.0, 0.0012, size=n_bars)
    h_up, h_dn = 0.0, 0.0
    for t in range(1, n_bars):
        if rng.random() < 0.08:
            X[t, 0] = rng.uniform(0.78, 0.98)
        if rng.random() < 0.08:
            X[t, 2] = rng.uniform(-0.98, -0.78)
        h_up = max(h_up - 0.18, X[t, 0] - 0.15, X[t, 1] - 0.35)
        h_dn = min(h_dn + 0.18, X[t, 2] + 0.15, X[t, 3] + 0.35)
        if h_up > 0.45 and abs(h_dn) < 0.30:
            r[t] = 0.0065 + rng.normal(0.0, 0.0014)
        elif h_dn < -0.45 and abs(h_up) < 0.30:
            r[t] = -0.0065 + rng.normal(0.0, 0.0014)
    return X, r, np.arange(n_bars)


def main() -> None:
    parser = argparse.ArgumentParser(description="Novel Backbone 1: Dual Tropical Automaton")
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
        X, ret_next, ts = make_synthetic_tropical_data()
        horizon, train_len, test_len, n_cands = 1, 1400, 1000, 10
        tag = "arch1_tropical_synthetic"
        pos_cols = []
    else:
        X, ret_next, ts, pos_cols = load_market_features(
            Path(args.data_dir), Path(args.ext_dir), args.symbol, args.interval, args.horizon, args.use_positioning
        )
        if args.max_bars > 0 and len(X) > args.max_bars:
            X, ret_next, ts = X[-args.max_bars:], ret_next[-args.max_bars:], ts[-args.max_bars:]
        horizon, train_len, test_len, n_cands = args.horizon, args.train_len, args.test_len, args.n_cands
        ptag = "pos" if (args.use_positioning and pos_cols) else "px"
        tag = f"arch1_tropical_{args.symbol}_{ptag}_{args.interval}_h{horizon}"

    preds, folds = walkforward_dual_loop(X, ret_next, horizon, args.fee_bps, train_len, test_len, n_candidates=n_cands)
    valid = np.isfinite(preds)
    print(f"=== {tag} (Dual Tropical Automaton, folds={len(folds)}, dim={X.shape[1]}) ===")
    summary = {"backbone": "Dual_Tropical_Automaton", "tag": tag, "folds": folds, "quantiles": {}}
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
