"""
Novel Backbone 3: Bipolar Self-Organized Criticality (SOC) Sandpile & Virtual-Probe Engine
Dynamical Universe:
  Maintains a 16-cell Bipolar Sandpile Stress Lattice z_i with adaptive critical
  toppling thresholds C_i. At decision bars, virtually pokes a copy of the lattice
  from both sides (+probe vs -probe) and outputs the asymmetric triggered avalanche
  cascade size. Naturally stays flat (0) in sub-critical quiet regimes.
  Trained via local Homeostatic Capacity & Polarity Plasticity (zero backprop)
  nested inside a purged walk-forward evolutionary outer loop.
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



class BipolarSOCSandpileEngine:
    def __init__(
        self,
        n_features: int,
        n_cells: int = 16,
        leak: float = 0.14,
        inj_gain: float = 0.45,
        base_cap: float = 1.0,
        probe_amp: float = 0.38,
        lr_cap: float = 0.015,
        lr_pol: float = 0.015,
        deadzone_bps: float = 10.0,
        min_asym: float = 0.10,
        max_sweeps: int = 4,
        seed: int = 42,
    ) -> None:
        self.D = n_features
        self.M = n_cells
        self.leak = leak
        self.inj_gain = inj_gain
        self.base_cap = base_cap
        self.probe_amp = probe_amp
        self.lr_cap = lr_cap
        self.lr_pol = lr_pol
        self.dz = deadzone_bps * 1e-4
        self.min_asym = min_asym
        self.max_sweeps = max_sweeps

        rng = np.random.default_rng(seed)
        self.W_inj = rng.normal(0.0, 1.0 / np.sqrt(max(1, n_features)), size=(n_cells, n_features))
        self.cap = np.full(n_cells, base_cap, dtype=np.float64)
        self.z = np.zeros(n_cells, dtype=np.float64)

        # Precomputed dissipative ring+chord transfer matrix (column sum = 0.86 < 1)
        T_mat = np.zeros((n_cells, n_cells), dtype=np.float64)
        for i in range(n_cells):
            T_mat[(i + 1) % n_cells, i] = 0.30
            T_mat[(i - 1) % n_cells, i] = 0.30
            T_mat[(i + 2) % n_cells, i] = 0.13
            T_mat[(i - 2) % n_cells, i] = 0.13
        self.T_mat = T_mat

    def _relax(self, z_arr: np.ndarray, cap_arr: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
        z = z_arr.copy()
        total_aval = 0.0
        part = np.zeros(self.M, dtype=np.float64)
        for _ in range(self.max_sweeps):
            ex = np.abs(z) - cap_arr
            if float(np.max(ex)) <= 0.0:
                break
            top = ex > 0.0
            rel = np.where(top, np.sign(z) * (0.65 * cap_arr + ex), 0.0)
            total_aval += float(np.sum(np.abs(rel)))
            part += top
            z = np.where(top, z - rel, z) + self.T_mat @ rel
        return np.clip(z, -4.0, 4.0), total_aval, part

    def step_and_probe(self, x_raw: np.ndarray, do_probe: bool = True) -> Tuple[float, tuple]:
        xc = np.clip(x_raw, -1.0, 1.0)
        self.z = (1.0 - self.leak) * self.z + self.inj_gain * (self.W_inj @ xc)
        self.z, _, _ = self._relax(self.z, self.cap)

        if not do_probe:
            return 0.0, (xc, 0.0, None, None)

        _, aval_pos, part_pos = self._relax(self.z + self.probe_amp, self.cap)
        _, aval_neg, part_neg = self._relax(self.z - self.probe_amp, self.cap)

        asym = float((aval_pos - aval_neg) / (aval_pos + aval_neg + 1.5))
        if abs(asym) <= self.min_asym:
            out = 0.0
        else:
            out = float(np.sign(asym) * np.tanh(2.5 * (abs(asym) - self.min_asym)))
        return out, (xc, out, part_pos, part_neg)

    def update_homeostatic(self, trace: tuple, realized_ret: float) -> None:
        xc, out_p, part_pos, part_neg = trace
        if part_pos is None:
            return
        if abs(realized_ret) <= self.dz:
            target = 0.0
        else:
            target = float(np.sign(realized_ret) * np.tanh((abs(realized_ret) - self.dz) / (2.5 * self.dz + 1e-6)))

        part = part_pos if out_p >= 0.0 else part_neg
        act = part > 0.0
        if out_p != 0.0 and np.any(act):
            if out_p * realized_ret > 0.0 and abs(realized_ret) > self.dz:
                self.cap[act] -= self.lr_cap * 0.5
            else:
                self.cap[act] += self.lr_cap * 1.5

        self.cap = np.clip(self.cap + 0.004 * (self.base_cap - self.cap), 0.45 * self.base_cap, 2.2 * self.base_cap)

        err = target - out_p
        pain = 2.0 if (out_p * realized_ret < 0.0 and abs(realized_ret) > self.dz) else 1.0
        cmask = act.astype(np.float64)
        if float(np.sum(cmask)) < 1.0:
            cmask = np.full(self.M, 0.25)
        self.W_inj += self.lr_pol * pain * err * np.outer(cmask, xc)
        norms = np.linalg.norm(self.W_inj, axis=1, keepdims=True) + 1e-9
        self.W_inj = np.where(norms > 1.8, self.W_inj * (1.8 / norms), self.W_inj)


def run_soc_pass(X: np.ndarray, ret_next: np.ndarray, horizon: int, params: dict, seed: int = 42) -> np.ndarray:
    model = BipolarSOCSandpileEngine(
        n_features=X.shape[1],
        n_cells=16,
        leak=float(params["leak"]),
        inj_gain=float(params["inj_gain"]),
        base_cap=float(params["base_cap"]),
        probe_amp=float(params["probe_amp"]),
        lr_cap=float(params["lr_cap"]),
        lr_pol=float(params["lr_pol"]),
        deadzone_bps=float(params["deadzone_bps"]),
        min_asym=float(params["min_asym"]),
        seed=seed,
    )
    n = len(X)
    preds = np.zeros(n, dtype=np.float64)
    pending = deque()
    for t in range(n):
        if len(pending) >= horizon:
            tr_p, r_p = pending.popleft()
            if t % horizon == 0:
                model.update_homeostatic(tr_p, r_p)
        do_p = (t % horizon == 0)
        out, tr = model.step_and_probe(X[t], do_probe=do_p)
        preds[t] = out if do_p else (preds[t - 1] if t > 0 else 0.0)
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
        best_p = {
            "leak": 0.14, "inj_gain": 0.45, "base_cap": 1.0, "probe_amp": 0.38,
            "lr_cap": 0.015, "lr_pol": 0.015, "deadzone_bps": 10.0, "min_asym": 0.10,
        }
        cands = [best_p]
        for _ in range(n_candidates - 1):
            cands.append({
                "leak": float(rng.uniform(0.05, 0.30)),
                "inj_gain": float(rng.uniform(0.25, 0.75)),
                "base_cap": float(rng.uniform(0.75, 1.45)),
                "probe_amp": float(rng.uniform(0.20, 0.55)),
                "lr_cap": float(10.0 ** rng.uniform(-2.5, -1.4)),
                "lr_pol": float(10.0 ** rng.uniform(-2.5, -1.4)),
                "deadzone_bps": float(rng.uniform(4.0, 22.0)),
                "min_asym": float(rng.uniform(0.03, 0.28)),
            })

        warm = min(300, (tr_end - tr_start) // 4)
        for p in cands:
            pr = run_soc_pass(X[tr_start:tr_end], ret_next[tr_start:tr_end], horizon, p, seed=42)
            ev = eval_net_utility(pr[warm:], ret_next[tr_start + warm : tr_end], horizon, fee_bps, thresh=0.0)
            if ev["fitness"] > best_fit:
                best_fit = ev["fitness"]
                best_p = p

        for _ in range(4):
            cand = {
                "leak": float(np.clip(best_p["leak"] * rng.uniform(0.75, 1.25), 0.03, 0.45)),
                "inj_gain": float(np.clip(best_p["inj_gain"] * rng.uniform(0.75, 1.25), 0.15, 1.0)),
                "base_cap": float(np.clip(best_p["base_cap"] * rng.uniform(0.80, 1.20), 0.5, 2.0)),
                "probe_amp": float(np.clip(best_p["probe_amp"] * rng.uniform(0.80, 1.20), 0.10, 0.80)),
                "lr_cap": float(np.clip(best_p["lr_cap"] * rng.uniform(0.70, 1.40), 0.001, 0.06)),
                "lr_pol": float(np.clip(best_p["lr_pol"] * rng.uniform(0.70, 1.40), 0.001, 0.06)),
                "deadzone_bps": float(np.clip(best_p["deadzone_bps"] * rng.uniform(0.75, 1.25), 2.0, 30.0)),
                "min_asym": float(np.clip(best_p["min_asym"] * rng.uniform(0.75, 1.25), 0.0, 0.45)),
            }
            pr = run_soc_pass(X[tr_start:tr_end], ret_next[tr_start:tr_end], horizon, cand, seed=42)
            ev = eval_net_utility(pr[warm:], ret_next[tr_start + warm : tr_end], horizon, fee_bps, thresh=0.0)
            if ev["fitness"] > best_fit:
                best_fit = ev["fitness"]
                best_p = cand

        full_seg = run_soc_pass(X[tr_start:end_test], ret_next[tr_start:end_test], horizon, best_p, seed=42)
        oos_preds[start:end_test] = full_seg[start - tr_start :]
        fold_logs.append({"fold": fold_id, "oos_start": start, "oos_end": end_test, "train_fitness": round(best_fit, 4), "params": best_p})
        fold_id += 1
        start = end_test

    return oos_preds, fold_logs


def make_synthetic_soc_data(n_bars: int = 4500, seed: int = 221):
    rng = np.random.default_rng(seed)
    X = np.clip(rng.normal(0.0, 0.35, size=(n_bars, 8)), -1.0, 1.0)
    r = rng.normal(0.0, 0.0010, size=n_bars)
    stress = 0.0
    for t in range(1, n_bars):
        if t % 30 < 10:
            drift = 0.50 if ((t // 30) % 2 == 0) else -0.50
            X[t, 0] = np.clip(drift + rng.normal(0.0, 0.16), -1.0, 1.0)
            X[t, 4] = np.clip(drift + rng.normal(0.0, 0.16), -1.0, 1.0)
        stress = 0.88 * stress + 0.38 * X[t, 0] + 0.28 * X[t, 4]
        if abs(stress) > 1.30:
            r[t] = np.sign(stress) * 0.0085 + rng.normal(0.0, 0.0014)
            stress *= 0.20
    return X, r, np.arange(n_bars)


def main() -> None:
    parser = argparse.ArgumentParser(description="Novel Backbone 3: Bipolar SOC Sandpile & Virtual-Probe Engine")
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
        X, ret_next, ts = make_synthetic_soc_data()
        horizon, train_len, test_len, n_cands = 1, 1400, 1000, 10
        tag = "arch3_soc_sandpile_synthetic"
        pos_cols = []
    else:
        X, ret_next, ts, pos_cols = load_market_features(
            Path(args.data_dir), Path(args.ext_dir), args.symbol, args.interval, args.horizon, args.use_positioning
        )
        if args.max_bars > 0 and len(X) > args.max_bars:
            X, ret_next, ts = X[-args.max_bars:], ret_next[-args.max_bars:], ts[-args.max_bars:]
        horizon, train_len, test_len, n_cands = args.horizon, args.train_len, args.test_len, args.n_cands
        ptag = "pos" if (args.use_positioning and pos_cols) else "px"
        tag = f"arch3_soc_sandpile_{args.symbol}_{ptag}_{args.interval}_h{horizon}"

    preds, folds = walkforward_dual_loop(X, ret_next, horizon, args.fee_bps, train_len, test_len, n_candidates=n_cands)
    valid = np.isfinite(preds)
    print(f"=== {tag} (Bipolar SOC Sandpile, folds={len(folds)}, dim={X.shape[1]}) ===")
    summary = {"backbone": "Bipolar_SOC_Sandpile_VirtualProbe", "tag": tag, "folds": folds, "quantiles": {}}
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
