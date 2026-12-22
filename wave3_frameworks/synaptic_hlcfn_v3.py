"""
Wave 3 Engine B: Synaptic Meta-Plasticity HLCFN v3 + Positioning Inventory (ZG)
Upgrades over Wave 1/2 HLCFN v2:
  1) Dual-timescale Benna-Fusi-inspired Metaplastic Conductances: fast labile G_f
     coupled elastically to slow consolidated G_s, preventing transient noise bursts
     from erasing structural market relations
  2) Neuromodulatory surprise-gated local update rate (pure local rule, zero backprop)
  3) Auto-loads extended positioning inventory features (funding, premium basis, OI,
     top-trader / global / taker L/S ratios) for clean A/B ablation vs OHLCV-only
  4) Dual-head evaluation: Preisach-hysteretic volatility head tested explicitly as an
     ablation switch (un-gated vs vol-gated)
"""
import argparse
import json
from collections import deque
from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def save_table(df: pd.DataFrame, path_no_ext: Path) -> None:
    try:
        df.to_parquet(path_no_ext.with_suffix(".parquet"), index=False)
    except ImportError:
        df.to_csv(path_no_ext.with_suffix(".csv"), index=False)


class PreisachLeakyBank:
    def __init__(self, n_features: int, n_thresholds: int = 8, fast_leak: float = 0.25, slow_leak: float = 0.04) -> None:
        alphas = np.linspace(-0.85, 0.35, n_thresholds)
        betas = np.linspace(-0.35, 0.85, n_thresholds)
        pairs = [(a, b) for a in alphas for b in betas if a < b]
        self.alpha = np.array([p[0] for p in pairs], dtype=np.float64)[None, :]
        self.beta = np.array([p[1] for p in pairs], dtype=np.float64)[None, :]
        self.fast_leak = fast_leak
        self.slow_leak = slow_leak
        self.state_fast = np.zeros((n_features, len(pairs)), dtype=np.float64)
        self.state_slow = np.zeros((n_features, len(pairs)), dtype=np.float64)

    def step(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        xv = np.clip(x, -1.0, 1.0)[:, None]
        self.state_fast *= 1.0 - self.fast_leak
        self.state_slow *= 1.0 - self.slow_leak
        up = xv >= self.beta
        dn = xv <= self.alpha
        self.state_fast[up] = 1.0
        self.state_fast[dn] = -1.0
        self.state_slow[up] = 1.0
        self.state_slow[dn] = -1.0
        return np.mean(self.state_fast, axis=1), np.mean(self.state_slow, axis=1)


class MetaPlasticHLCFNv3:
    """Resistor Coupled Learning Network with Fast/Slow Synaptic Consolidation."""

    def __init__(
        self,
        n_raw_features: int,
        n_hidden: int = 16,
        use_hysterons: bool = False,
        eta: float = 0.08,
        lr_fast: float = 0.004,
        k_couple: float = 0.008,
        lr_slow: float = 0.0012,
        ema_beta: float = 0.96,
        hyst_scale: float = 0.35,
        g_init: float = 1.0,
        g_min: float = 0.05,
        g_max: float = 5.0,
        seed: int = 42,
    ) -> None:
        self.n_raw = n_raw_features
        self.use_hysterons = use_hysterons
        self.hyst = PreisachLeakyBank(n_raw_features) if use_hysterons else None
        self.z_dim = n_raw_features * 3 if use_hysterons else n_raw_features
        self.n_diff_in = 2 * self.z_dim
        self.pos_rail, self.neg_rail = 0, 1
        self.in_start, self.in_end = 2, 2 + self.n_diff_in
        self.hid_start, self.hid_end = self.in_end, self.in_end + n_hidden
        self.out_node = self.hid_end
        self.n_nodes = self.out_node + 1

        self.pinned_free = np.arange(0, self.in_end, dtype=np.int64)
        self.free_free = np.arange(self.hid_start, self.n_nodes, dtype=np.int64)
        self.pinned_clamped = np.concatenate([self.pinned_free, np.array([self.out_node], dtype=np.int64)])
        self.free_clamped = np.arange(self.hid_start, self.hid_end, dtype=np.int64)

        self.eta = eta
        self.lr_fast = lr_fast
        self.k_couple = k_couple
        self.lr_slow = lr_slow
        self.ema_beta = ema_beta
        self.g_min, self.g_max = g_min, g_max

        rng = np.random.default_rng(seed)
        edges = []
        for src in range(0, self.in_end):
            for h in range(self.hid_start, self.hid_end):
                edges.append((src, h))
        for i in range(n_hidden):
            u = self.hid_start + i
            for step in (1, 3):
                v = self.hid_start + ((i + step) % n_hidden)
                edges.append((min(u, v), max(u, v)))
        for h in range(self.hid_start, self.hid_end):
            edges.append((h, self.out_node))
        edges = sorted(set((min(u, v), max(u, v)) for u, v in edges if u != v))
        self.edges = np.array(edges, dtype=np.int64)
        self.n_edges = len(edges)

        self.B = np.zeros((self.n_edges, self.n_nodes), dtype=np.float64)
        idx = np.arange(self.n_edges)
        self.B[idx, self.edges[:, 0]] = 1.0
        self.B[idx, self.edges[:, 1]] = -1.0

        self.g_ref = np.full(self.n_edges, g_init, dtype=np.float64)
        if self.use_hysterons:
            hnodes = set()
            for k in range(self.n_raw, self.z_dim):
                hnodes.add(self.in_start + k)
                hnodes.add(self.in_start + self.z_dim + k)
            mask = np.array([e[0] in hnodes for e in self.edges], dtype=bool)
            self.g_ref[mask] = max(g_min, g_init * hyst_scale)

        self.G_fast = np.clip(self.g_ref * (1.0 + rng.uniform(-0.12, 0.12, size=self.n_edges)), g_min, g_max)
        self.G_slow = self.g_ref.copy()
        self.force_ema = np.zeros(self.n_edges, dtype=np.float64)
        self.err_var_ema = 0.25

    def _expand(self, x: np.ndarray) -> np.ndarray:
        xc = np.clip(x, -1.0, 1.0)
        if not self.use_hysterons or self.hyst is None:
            return xc
        ff, fs = self.hyst.step(xc)
        return np.concatenate([xc, ff, fs])

    def _laplacian(self) -> np.ndarray:
        return (self.B.T * self.G_fast[None, :]) @ self.B

    def _solve_free(self, L: np.ndarray, z: np.ndarray) -> np.ndarray:
        v = np.zeros(self.n_nodes, dtype=np.float64)
        v[self.pos_rail], v[self.neg_rail] = 1.0, -1.0
        v[self.in_start : self.in_end] = np.concatenate([z, -z])
        L_uu = L[np.ix_(self.free_free, self.free_free)]
        L_up = L[np.ix_(self.free_free, self.pinned_free)]
        v[self.free_free] = np.linalg.solve(L_uu, -L_up @ v[self.pinned_free])
        return v

    def _solve_clamped(self, L: np.ndarray, vf: np.ndarray, y: float) -> np.ndarray:
        vc = vf.copy()
        yf = vf[self.out_node]
        vc[self.out_node] = yf + self.eta * (np.clip(y, -1.0, 1.0) - yf)
        L_uu = L[np.ix_(self.free_clamped, self.free_clamped)]
        L_up = L[np.ix_(self.free_clamped, self.pinned_clamped)]
        vc[self.free_clamped] = np.linalg.solve(L_uu, -L_up @ vc[self.pinned_clamped])
        return vc

    def predict_and_cache(self, x: np.ndarray) -> Tuple[float, np.ndarray]:
        z = self._expand(x)
        vf = self._solve_free(self._laplacian(), z)
        return float(vf[self.out_node]), z

    def update_metaplastic(self, z_past: np.ndarray, y_true: float) -> None:
        L = self._laplacian()
        vf = self._solve_free(L, z_past)
        vc = self._solve_clamped(L, vf, y_true)
        err = float(y_true - vf[self.out_node])
        self.err_var_ema = 0.98 * self.err_var_ema + 0.02 * (err ** 2)
        # Neuromodulatory surprise gate: clips extreme outlier shock, boosts moderate surprise
        mod = float(np.clip(abs(err) / (np.sqrt(self.err_var_ema) + 1e-4), 0.35, 1.8))

        dvf, dvc = self.B @ vf, self.B @ vc
        raw_force = np.clip((dvf ** 2 - dvc ** 2) / (2.0 * self.eta), -0.5, 0.5)
        self.force_ema = self.ema_beta * self.force_ema + (1.0 - self.ema_beta) * raw_force

        # Fast-slow Benna-Fusi elastic coupling
        d_fast = self.lr_fast * mod * self.force_ema - self.k_couple * (self.G_fast - self.G_slow)
        d_slow = self.lr_slow * (self.G_fast - self.G_slow) - 0.0001 * (self.G_slow - self.g_ref)
        self.G_fast = np.clip(self.G_fast + d_fast, self.g_min, self.g_max)
        self.G_slow = np.clip(self.G_slow + d_slow, self.g_min, self.g_max)


def build_features(
    data_path: Path,
    ext_dir: Optional[Path],
    symbol: str,
    interval: str,
    horizon: int,
    use_positioning: bool,
    vol_win: int = 96,
):
    df = pd.read_parquet(data_path)
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], utc=True) if "close_time" in df.columns else df["open_time"]
    df = df.sort_values("open_time").reset_index(drop=True)

    close = df["close"].astype("float64")
    open_p, high, low, vol = df["open"].astype("float64"), df["high"].astype("float64"), df["low"].astype("float64"), df["volume"].astype("float64")
    lr = np.log(close / close.shift(1))
    rng = (high - low).clip(lower=1e-12)
    imb = (2.0 * df["taker_buy_base"].astype("float64") / (vol + 1e-12)) - 1.0 if "taker_buy_base" in df.columns else (close - open_p) / rng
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

    pos_cols_added = []
    if use_positioning and ext_dir is not None and ext_dir.exists():
        fp = ext_dir / f"{symbol}_funding.parquet"
        if fp.exists():
            ff = pd.read_parquet(fp)
            ff["funding_time"] = pd.to_datetime(ff["funding_time"], utc=True)
            df = pd.merge_asof(df, ff.sort_values("funding_time")[["funding_time", "funding_rate"]], left_on="close_time", right_on="funding_time", direction="backward")
            fs = df["funding_rate"].rolling(vol_win, min_periods=20).std().clip(lower=1e-8)
            feats["fund_z"] = np.tanh((df["funding_rate"] - df["funding_rate"].rolling(vol_win, min_periods=20).mean()) / (2.0 * fs)).fillna(0.0)
            pos_cols_added.append("fund_z")
        pp = ext_dir / f"{symbol}_premium_{interval}.parquet"
        if pp.exists():
            pf = pd.read_parquet(pp)
            pf["close_time"] = pd.to_datetime(pf["close_time"], utc=True)
            df = pd.merge_asof(df, pf.sort_values("close_time")[["close_time", "close"]].rename(columns={"close": "prem"}), on="close_time", direction="backward")
            ps = df["prem"].rolling(vol_win, min_periods=20).std().clip(lower=1e-8)
            feats["prem_z"] = np.tanh((df["prem"] - df["prem"].rolling(vol_win, min_periods=20).mean()) / (2.0 * ps)).fillna(0.0)
            pos_cols_added.append("prem_z")
        mp = ext_dir / f"{symbol}_metrics_1h.parquet"
        if mp.exists():
            mf = pd.read_parquet(mp)
            mf["available_time"] = pd.to_datetime(mf["available_time"], utc=True)
            df = pd.merge_asof(df, mf.sort_values("available_time"), left_on="close_time", right_on="available_time", direction="backward")
            oi_d = np.log((df["sum_open_interest"] + 1e-6) / (df["sum_open_interest"].shift(4) + 1e-6))
            feats["oi_d_z"] = np.tanh(oi_d / (2.0 * oi_d.rolling(vol_win, min_periods=20).std().clip(lower=1e-8))).fillna(0.0)
            for cname, fname in [("sum_toptrader_long_short_ratio", "top_ls_z"), ("count_long_short_ratio", "glob_ls_z"), ("sum_taker_long_short_vol_ratio", "taker_ls_z")]:
                lv = np.log(df[cname].clip(lower=1e-4))
                ls = lv.rolling(vol_win, min_periods=20).std().clip(lower=1e-8)
                feats[fname] = np.tanh((lv - lv.rolling(vol_win, min_periods=20).mean()) / (2.0 * ls)).fillna(0.0)
                pos_cols_added.append(fname)
            pos_cols_added.append("oi_d_z")

    feat_df = pd.DataFrame(feats)
    ret_next = np.log(close.shift(-horizon) / close)
    y_ret = np.tanh(ret_next / (1.5 * rstd * np.sqrt(horizon)))

    fwd_sq = lr.shift(-1) ** 2
    for k in range(2, horizon + 1):
        fwd_sq = fwd_sq + (lr.shift(-k) ** 2)
    vol_ratio = np.log((np.sqrt(fwd_sq / float(horizon)) + 1e-8) / (rstd + 1e-8))
    y_vol = np.tanh(vol_ratio)

    valid = feat_df.notna().all(axis=1) & ret_next.notna() & vol_ratio.notna()
    return (
        feat_df.loc[valid].to_numpy(dtype=np.float64),
        y_ret.loc[valid].to_numpy(dtype=np.float64),
        y_vol.loc[valid].to_numpy(dtype=np.float64),
        ret_next.loc[valid].to_numpy(dtype=np.float64),
        df.loc[valid, "open_time"].to_numpy(),
        pos_cols_added,
    )


def make_synthetic_dual_data(n_bars: int = 6000, seed: int = 131):
    """Regime-switching signal + positioning inventory + heteroskedastic noise."""
    rng = np.random.default_rng(seed)
    X = np.clip(rng.normal(0.0, 0.55, size=(n_bars, 10)), -1.0, 1.0)
    ret = np.zeros(n_bars, dtype=np.float64)
    vol_tgt = np.zeros(n_bars, dtype=np.float64)
    for t in range(1, n_bars):
        # Positioning crowding features 8 & 9 drive reversals + volatility regime
        crisis = 1.0 if abs(X[t, 8]) > 0.75 else 0.0
        vol_tgt[t] = 0.65 * crisis - 0.35 + rng.normal(0.0, 0.25)
        sig = 0.0040 * (0.6 * X[t, 1] - 0.8 * X[t, 8] + 0.5 * X[t, 9])
        noise = 0.0045 if crisis else 0.0014
        ret[t] = sig + rng.normal(0.0, noise)
    return X, np.tanh(ret / 0.003), np.tanh(vol_tgt), ret, np.arange(n_bars)


def eval_variant(p: np.ndarray, r: np.ndarray, horizon: int, fee_bps: float, q: float) -> dict:
    idx = np.arange(0, len(p), horizon)
    ph, rh = p[idx], r[idx]
    th = float(np.quantile(np.abs(ph), q)) if q > 0 else 0.0
    pos = np.where(np.abs(ph) > th, np.sign(ph), 0.0)
    turn = np.abs(np.diff(pos, prepend=0.0))
    gross = pos * rh
    net5 = gross - (fee_bps * 1e-4) * turn
    act = pos != 0.0
    na = int(np.sum(act))
    return {
        "n_active": na,
        "spearman": round(float(spearmanr(p, r).statistic), 5) if np.std(p) > 1e-12 else 0.0,
        "act_dir": round(float(np.mean(pos[act] == np.sign(rh[act]))) if na > 0 else 0.0, 5),
        "gross_bps": round(float(np.mean(gross[act]) * 1e4) if na > 0 else 0.0, 3),
        "net5_bps": round(float(np.sum(net5) / max(na, 1) * 1e4) if na > 0 else 0.0, 3),
        "cum_net5": round(float(np.sum(net5)), 5),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 3 Engine B: Synaptic Meta-Plasticity HLCFN v3")
    parser.add_argument("--mode", choices=["synthetic", "market"], default="market")
    parser.add_argument("--symbol", type=str, default="BTCUSDT")
    parser.add_argument("--interval", type=str, default="1h")
    parser.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um")
    parser.add_argument("--ext-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_ext")
    parser.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/wave3_frameworks")
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1500)
    parser.add_argument("--max-bars", type=int, default=28000)
    parser.add_argument("--use-positioning", action="store_true")
    parser.add_argument("--fee-bps", type=float, default=5.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "synthetic":
        X, y_ret, y_vol, ret_next, ts = make_synthetic_dual_data()
        horizon, warmup, pos_cols = 1, 1000, ["syn_pos0", "syn_pos1"]
        tag = "hlcfn_v3_synthetic"
    else:
        dp = Path(args.data_dir) / f"{args.symbol}_{args.interval}.parquet"
        X, y_ret, y_vol, ret_next, ts, pos_cols = build_features(
            dp, Path(args.ext_dir), args.symbol, args.interval, args.horizon, use_positioning=args.use_positioning
        )
        if args.max_bars > 0 and len(X) > args.max_bars:
            X, y_ret, y_vol, ret_next, ts = X[-args.max_bars:], y_ret[-args.max_bars:], y_vol[-args.max_bars:], ret_next[-args.max_bars:], ts[-args.max_bars:]
        horizon = args.horizon
        warmup = min(args.warmup, len(X) // 3)
        ptag = "pos" if (args.use_positioning and pos_cols) else "px"
        tag = f"hlcfn_v3_{args.symbol}_{ptag}_{args.interval}_h{horizon}"

    ret_head = MetaPlasticHLCFNv3(n_raw_features=X.shape[1], use_hysterons=False, seed=42)
    vol_head = MetaPlasticHLCFNv3(n_raw_features=X.shape[1], use_hysterons=True, lr_fast=0.003, seed=77)
    p_ret = np.full(len(X), np.nan, dtype=np.float64)
    p_vol = np.full(len(X), np.nan, dtype=np.float64)
    pending = deque()

    for t in range(len(X)):
        if len(pending) >= horizon:
            zr_p, zv_p, yr_p, yv_p = pending.popleft()
            if t % horizon == 0:
                ret_head.update_metaplastic(zr_p, yr_p)
                vol_head.update_metaplastic(zv_p, yv_p)
        pr, zr = ret_head.predict_and_cache(X[t])
        pv, zv = vol_head.predict_and_cache(X[t])
        p_ret[t], p_vol[t] = pr, pv
        pending.append((zr, zv, y_ret[t], y_vol[t]))

    oos = slice(warmup, None)
    # Causal volatility-expansion gate: pause return trades during top 25% predicted vol spikes
    vol_cut = pd.Series(p_vol[oos]).expanding(min_periods=100).quantile(0.75).bfill().to_numpy()
    p_ret_gated = np.where(p_vol[oos] <= vol_cut, p_ret[oos], 0.0)

    print(f"=== {tag} (dim={X.shape[1]}, pos_cols={pos_cols}) ===")
    summary = {"framework": "Synaptic_MetaPlastic_HLCFN_V3", "tag": tag, "pos_cols": pos_cols, "ungated": {}, "vol_gated": {}}
    for q in [0.0, 0.70, 0.85, 0.90]:
        mu = eval_variant(p_ret[oos], ret_next[oos], horizon, args.fee_bps, q)
        mg = eval_variant(p_ret_gated, ret_next[oos], horizon, args.fee_bps, q)
        summary["ungated"][f"q{q:.2f}"] = mu
        summary["vol_gated"][f"q{q:.2f}"] = mg
        print(f"  [UNGATED q={q:.2f}] {mu}")
        print(f"  [VGATED  q={q:.2f}] {mg}")

    (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_table(
        pd.DataFrame({
            "timestamp": ts[oos],
            "ret_next": ret_next[oos],
            "pred": p_ret[oos],
            "pred_vol_gate": p_ret_gated,
            "vol_score": p_vol[oos],
        }),
        out_dir / f"{tag}_preds",
    )
    print(f"[DONE] Saved {tag} outputs to {out_dir}")


if __name__ == "__main__":
    main()
