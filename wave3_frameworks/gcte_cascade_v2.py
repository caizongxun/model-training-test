"""
Wave 3 Engine A: Multi-Lag Gaussian Copula Transfer Entropy Cascade v2 (GCTE-v2)
Key architectural and statistical upgrades over Wave 2 te_cascade_engine.py:
  1) Closed-form Rank-Based Gaussian Copula Transfer Entropy (TEGC) eliminating
     histogram binning bias and handling heavy tails via Van der Waerden normal scores
  2) Multi-lag target history conditioning (k=3) preventing target autocorrelation
     from masquerading as cross-asset causal influence
  3) Circular time-shift surrogate null test for pruning spurious edges (FDR-style gate)
  4) Dynamic N-asset universe discovery (5 to 15+ coins) + optional positioning shock
     (funding rate, premium basis, OI delta, taker L/S) blended into leader surprise z_i
  5) Outputs DIR, DOLLAR_NEUTRAL, and BETA_NEUTRAL (residuals against live universe
     equal-weight beta) portfolio return streams for rigorous stress testing
"""
import argparse
import json
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

DEFAULT_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT",
    "DOTUSDT", "UNIUSDT", "NEARUSDT", "ARBUSDT", "OPUSDT",
]


def save_table(df: pd.DataFrame, path_no_ext: Path) -> None:
    try:
        df.to_parquet(path_no_ext.with_suffix(".parquet"), index=False)
    except ImportError:
        df.to_csv(path_no_ext.with_suffix(".csv"), index=False)


def rank_normal_transform(arr: np.ndarray) -> np.ndarray:
    """Maps 1D vector to standard normal marginals z = Phi^{-1}(rank/(N+1))."""
    n = len(arr)
    ranks = rankdata(arr, method="average")
    u = np.clip(ranks / (n + 1.0), 1e-6, 1.0 - 1e-6)
    return ndtri(u)


def multi_lag_gaussian_te_matrix(Z_win: np.ndarray, k_lags: int = 3, lag: int = 1) -> np.ndarray:
    """
    Computes closed-form conditional mutual information (in nats) for all ordered
    pairs (i -> j) conditioning on k_lags of target j's own past history:
      TEGC(i -> j) = 0.5 * log( det(Cov(Y_fut, Y_past)) * det(Cov(X_past, Y_past))
                                / (det(Cov(Y_fut, X_past, Y_past)) * det(Cov(Y_past))) )
    """
    W, N = Z_win.shape
    m = W - k_lags - lag + 1
    if m < 40:
        return np.zeros((N, N), dtype=np.float64)

    # Pre-build target future (m, N) and lagged history matrices
    Y_fut = Z_win[k_lags + lag - 1 : k_lags + lag - 1 + m]
    # Build lagged history tensor H_y: (N, m, k_lags)
    H_y = np.zeros((N, m, k_lags), dtype=np.float64)
    for l_idx in range(k_lags):
        start = k_lags - 1 - l_idx
        H_y[:, :, l_idx] = Z_win[start : start + m].T
    X_src = Z_win[k_lags - 1 : k_lags - 1 + m]  # (m, N)

    te = np.zeros((N, N), dtype=np.float64)
    eps = 1e-6
    for j in range(N):
        y_f = Y_fut[:, j : j + 1]   # (m, 1)
        yp = H_y[j]                 # (m, k_lags)
        # Log-det helpers using ridge-stabilized correlation matrices
        mat_yp = np.cov(yp, rowvar=False)
        if k_lags == 1:
            mat_yp = np.array([[float(mat_yp)]])
        mat_yp = mat_yp + eps * np.eye(k_lags)
        _, ld_yp = np.linalg.slogdet(mat_yp)

        yf_yp = np.hstack([y_f, yp])
        mat_yf_yp = np.cov(yf_yp, rowvar=False) + eps * np.eye(k_lags + 1)
        _, ld_yf_yp = np.linalg.slogdet(mat_yf_yp)

        for i in range(N):
            if i == j:
                continue
            xi = X_src[:, i : i + 1]
            x_yp = np.hstack([xi, yp])
            mat_x_yp = np.cov(x_yp, rowvar=False) + eps * np.eye(k_lags + 1)
            _, ld_x_yp = np.linalg.slogdet(mat_x_yp)

            all_v = np.hstack([y_f, xi, yp])
            mat_all = np.cov(all_v, rowvar=False) + eps * np.eye(k_lags + 2)
            _, ld_all = np.linalg.slogdet(mat_all)

            val = 0.5 * (ld_yf_yp + ld_x_yp - ld_all - ld_yp)
            te[i, j] = max(0.0, float(val))
    return te


class GCTECascadeV2:
    def __init__(
        self,
        n_nodes: int,
        k_lags: int = 3,
        lag: int = 1,
        n_surrogates: int = 20,
        surrogate_z_thresh: float = 2.0,
        edge_decay: float = 0.35,
        seed: int = 42,
    ) -> None:
        self.N = n_nodes
        self.k_lags = k_lags
        self.lag = lag
        self.n_surr = n_surrogates
        self.z_thresh = surrogate_z_thresh
        self.edge_decay = edge_decay
        self.rng = np.random.default_rng(seed)
        self.W_dir = np.zeros((n_nodes, n_nodes), dtype=np.float64)
        self.te_raw = np.zeros((n_nodes, n_nodes), dtype=np.float64)
        self.active_edge_count = 0

    def fit_window(self, R_hist: np.ndarray, S_hist: Optional[np.ndarray] = None) -> None:
        """
        R_hist: (W, N) returns of targets.
        S_hist: optional (W, N) leader driver series (if None, uses R_hist).
        Uses circular time-shift surrogates to keep only statistically non-random causal edges.
        """
        W, N = R_hist.shape
        Z_r = np.column_stack([rank_normal_transform(R_hist[:, j]) for j in range(N)])
        if S_hist is None:
            Z_s = Z_r
        else:
            Z_s = np.column_stack([rank_normal_transform(S_hist[:, i]) for i in range(N)])

        # Compute observed cross-pair TE using driver Z_s and target Z_r
        te_obs = multi_lag_gaussian_te_matrix(Z_r, k_lags=self.k_lags, lag=self.lag)
        if S_hist is not None:
            # Blend target-return TE with positioning-driver TE via direct residualized correlation proxy
            te_drv = np.zeros((N, N), dtype=np.float64)
            m = W - self.k_lags - self.lag + 1
            for j in range(N):
                yf = Z_r[self.k_lags + self.lag - 1 : self.k_lags + self.lag - 1 + m, j]
                yp = np.column_stack([Z_r[self.k_lags - 1 - l : self.k_lags - 1 - l + m, j] for l in range(self.k_lags)])
                # Residualize yf on target's own past lags
                beta_y, *_ = np.linalg.lstsq(yp, yf, rcond=None)
                res_y = yf - yp @ beta_y
                for i in range(N):
                    if i == j:
                        continue
                    xi = Z_s[self.k_lags - 1 : self.k_lags - 1 + m, i]
                    beta_x, *_ = np.linalg.lstsq(yp, xi, rcond=None)
                    res_x = xi - yp @ beta_x
                    c = float(np.corrcoef(res_x, res_y)[0, 1]) if (np.std(res_x) > 1e-8 and np.std(res_y) > 1e-8) else 0.0
                    c = np.clip(c, -0.99, 0.99)
                    te_drv[i, j] = -0.5 * np.log(1.0 - c * c)
            te_obs = 0.60 * te_obs + 0.40 * te_drv

        # Circular time-shift surrogate null distribution per edge
        null_mean = np.zeros((N, N), dtype=np.float64)
        null_std = np.zeros((N, N), dtype=np.float64)
        if self.n_surr > 0:
            # Fast analytical residualized correlation shift surrogate (matches TEGC asymptotically)
            m = W - self.k_lags - self.lag + 1
            res_y_all = []
            yp_all = []
            for j in range(N):
                yf = Z_r[self.k_lags + self.lag - 1 : self.k_lags + self.lag - 1 + m, j]
                yp = np.column_stack([Z_r[self.k_lags - 1 - l : self.k_lags - 1 - l + m, j] for l in range(self.k_lags)])
                by, *_ = np.linalg.lstsq(yp, yf, rcond=None)
                ry = yf - yp @ by
                res_y_all.append(ry / (np.std(ry) + 1e-9))
                yp_all.append(yp)

            surr_vals = np.zeros((self.n_surr, N, N), dtype=np.float64)
            min_shift = max(12, W // 10)
            for s in range(self.n_surr):
                shift = int(self.rng.integers(min_shift, W - min_shift))
                Z_sh = np.roll(Z_r, shift, axis=0)
                for j in range(N):
                    ry = res_y_all[j]
                    yp = yp_all[j]
                    for i in range(N):
                        if i == j:
                            continue
                        xi = Z_sh[self.k_lags - 1 : self.k_lags - 1 + m, i]
                        bx, *_ = np.linalg.lstsq(yp, xi, rcond=None)
                        rx = xi - yp @ bx
                        c = float(np.mean((rx / (np.std(rx) + 1e-9)) * ry))
                        c = float(np.clip(c, -0.95, 0.95))
                        surr_vals[s, i, j] = -0.5 * np.log(1.0 - c * c)
            null_mean = np.mean(surr_vals, axis=0)
            null_std = np.std(surr_vals, axis=0) + 1e-6
            z_edge = (te_obs - null_mean) / null_std
            sig_mask = z_edge >= self.z_thresh
        else:
            sig_mask = te_obs > 0.0

        # Sign of lagged partial association (momentum spillover vs contrarian)
        sgn = np.zeros((N, N), dtype=np.float64)
        for i in range(N):
            xi = Z_s[:-self.lag, i]
            for j in range(N):
                if i == j:
                    continue
                yj = Z_r[self.lag:, j]
                c = float(np.corrcoef(xi, yj)[0, 1]) if (np.std(xi) > 1e-8 and np.std(yj) > 1e-8) else 0.0
                sgn[i, j] = np.sign(c) if abs(c) > 0.015 else 0.0

        # Directional net asymmetry after surrogate pruning
        te_pruned = np.where(sig_mask, np.maximum(0.0, te_obs - null_mean), 0.0)
        net_te = np.maximum(0.0, te_pruned - te_pruned.T)
        W_new = net_te * sgn
        # Smooth edge evolution across rolling windows prevents abrupt regime flips
        self.W_dir = self.edge_decay * self.W_dir + (1.0 - self.edge_decay) * W_new
        self.te_raw = te_obs
        self.active_edge_count = int(np.sum(np.abs(W_new) > 0.0))

    def step(self, z_now: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        dir_sig = z_now @ self.W_dir
        neu_sig = dir_sig - np.mean(dir_sig)
        asym = float(np.sum(np.abs(dir_sig)))
        return asym, dir_sig, neu_sig


def load_extended_panel(
    data_dir: Path,
    ext_dir: Optional[Path],
    symbols: List[str],
    interval: str,
    horizon: int,
    use_positioning: bool = False,
    vol_win: int = 96,
):
    available = [s for s in symbols if (data_dir / f"{s}_{interval}.parquet").exists()]
    if len(available) < 3:
        raise FileNotFoundError(f"Need at least 3 parquet symbols in {data_dir}, found: {available}")

    dfs = []
    pos_used = 0
    for sym in available:
        df = pd.read_parquet(data_dir / f"{sym}_{interval}.parquet")
        df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
        if "close_time" in df.columns:
            df["close_time"] = pd.to_datetime(df["close_time"], utc=True)
        else:
            df["close_time"] = df["open_time"]
        df = df.sort_values("open_time").reset_index(drop=True)
        close = df["close"].astype("float64")
        lr = np.log(close / close.shift(1))
        std = lr.rolling(vol_win, min_periods=20).std().clip(lower=1e-8)

        # Base return surprise
        z_drv = np.tanh(lr.rolling(2).sum() / (2.5 * std))

        if use_positioning and ext_dir is not None and ext_dir.exists():
            bonus_terms = []
            # Premium index basis (strictly backward merge_asof on close_time)
            pp = ext_dir / f"{sym}_premium_{interval}.parquet"
            if pp.exists():
                pf = pd.read_parquet(pp)
                pf["close_time"] = pd.to_datetime(pf["close_time"], utc=True)
                pf = pf.sort_values("close_time")[["close_time", "close"]].rename(columns={"close": "prem"})
                df = pd.merge_asof(df, pf, on="close_time", direction="backward")
                p_std = df["prem"].rolling(vol_win, min_periods=20).std().clip(lower=1e-8)
                p_z = np.tanh((df["prem"] - df["prem"].rolling(vol_win, min_periods=20).mean()) / (2.0 * p_std))
                bonus_terms.append(p_z.fillna(0.0))
            # Funding rate (settled payments, strictly backward)
            fp = ext_dir / f"{sym}_funding.parquet"
            if fp.exists():
                ff = pd.read_parquet(fp)
                ff["funding_time"] = pd.to_datetime(ff["funding_time"], utc=True)
                ff = ff.sort_values("funding_time")[["funding_time", "funding_rate"]]
                df = pd.merge_asof(df, ff, left_on="close_time", right_on="funding_time", direction="backward")
                f_std = df["funding_rate"].rolling(vol_win, min_periods=20).std().clip(lower=1e-8)
                f_z = np.tanh((df["funding_rate"] - df["funding_rate"].rolling(vol_win, min_periods=20).mean()) / (2.0 * f_std))
                bonus_terms.append(f_z.fillna(0.0))
            # Open interest & taker L/S metrics
            mp = ext_dir / f"{sym}_metrics_1h.parquet"
            if mp.exists():
                mf = pd.read_parquet(mp)
                mf["available_time"] = pd.to_datetime(mf["available_time"], utc=True)
                mf = mf.sort_values("available_time")
                df = pd.merge_asof(df, mf, left_on="close_time", right_on="available_time", direction="backward")
                oi_chg = np.log((df["sum_open_interest"] + 1e-6) / (df["sum_open_interest"].shift(2) + 1e-6))
                oi_std = oi_chg.rolling(vol_win, min_periods=20).std().clip(lower=1e-8)
                oi_z = np.tanh(oi_chg / (2.0 * oi_std)).fillna(0.0)
                tl_log = np.log(df["sum_taker_long_short_vol_ratio"].clip(lower=1e-4))
                tl_std = tl_log.rolling(vol_win, min_periods=20).std().clip(lower=1e-8)
                tl_z = np.tanh((tl_log - tl_log.rolling(vol_win, min_periods=20).mean()) / (2.0 * tl_std)).fillna(0.0)
                bonus_terms.extend([oi_z * np.sign(z_drv).fillna(0.0), tl_z])
            if bonus_terms:
                pos_used += 1
                z_drv = np.tanh(0.65 * z_drv + 0.35 * pd.concat(bonus_terms, axis=1).mean(axis=1))

        sub = pd.DataFrame({
            "open_time": df["open_time"],
            f"{sym}_r1": lr,
            f"{sym}_z": z_drv,
            f"{sym}_fwd": np.log(close.shift(-horizon) / close),
        })
        dfs.append(sub)

    m = dfs[0]
    for sub in dfs[1:]:
        m = m.merge(sub, on="open_time", how="inner")
    m = m.dropna().sort_values("open_time").reset_index(drop=True)

    R1 = np.column_stack([m[f"{s}_r1"].to_numpy() for s in available])
    Z = np.column_stack([m[f"{s}_z"].to_numpy() for s in available])
    Rfwd = np.column_stack([m[f"{s}_fwd"].to_numpy() for s in available])
    return available, R1, Z, Rfwd, m["open_time"].to_numpy(), pos_used


def make_synthetic_gcte_panel(n_bars: int = 4000, n_nodes: int = 8, seed: int = 121):
    """8-coin universe where leader rotates mid-sample AND strong target AR(2) autocorrelation exists."""
    rng = np.random.default_rng(seed)
    R1 = np.zeros((n_bars, n_nodes), dtype=np.float64)
    for t in range(3, n_bars):
        leader = 0 if t < n_bars // 2 else 3
        R1[t, leader] = rng.normal(0.0, 0.0070) if rng.random() < 0.25 else rng.normal(0.0, 0.0020)
        for j in range(n_nodes):
            if j == leader:
                continue
            # Strong own autocorrelation (0.35) + genuine lagged leader spillover
            ar_term = 0.35 * R1[t - 1, j] - 0.15 * R1[t - 2, j]
            if j in ((leader + 1) % n_nodes, (leader + 2) % n_nodes, (leader + 4) % n_nodes):
                R1[t, j] = ar_term + 0.65 * R1[t - 1, leader] + rng.normal(0.0, 0.0018)
            else:
                R1[t, j] = ar_term + rng.normal(0.0, 0.0022)
    Z = np.tanh(R1 / 0.005)
    Rfwd = np.vstack([R1[1:], np.zeros((1, n_nodes))])
    return [f"COIN_{i}" for i in range(n_nodes)], R1, Z, Rfwd, np.arange(n_bars)


def eval_stream(
    signals: np.ndarray,
    asym: np.ndarray,
    R_next: np.ndarray,
    horizon: int,
    fee_bps: float,
    asym_q: float,
    mode: str,
) -> Tuple[dict, pd.DataFrame]:
    """mode: 'dir', 'dollar_neutral', or 'beta_neutral' (live rolling beta hedged vs universe EW)."""
    idx = np.arange(0, len(signals), horizon)
    S_h = signals[idx]
    A_h = asym[idx]
    R_h = R_next[idx]
    ew_ret = np.mean(R_h, axis=1)

    a_th = float(np.quantile(A_h, asym_q)) if asym_q > 0 else -1.0
    weights = np.zeros_like(S_h)
    for k in range(len(idx)):
        if A_h[k] >= a_th:
            s = S_h[k].copy()
            if mode == "dollar_neutral":
                s = s - np.mean(s)
            l1 = np.sum(np.abs(s))
            if l1 > 1e-12:
                weights[k] = s / l1

    turnover = np.sum(np.abs(np.diff(weights, axis=0, prepend=0.0)), axis=1)
    # True execution latency streams: hold weights formed at bar t into t+1 or t+2 period returns
    R_h_d1 = np.vstack([R_h[1:], np.zeros((1, R_h.shape[1]))])
    R_h_d2 = np.vstack([R_h[2:], np.zeros((2, R_h.shape[1]))])
    ew_d1 = np.mean(R_h_d1, axis=1)
    ew_d2 = np.mean(R_h_d2, axis=1)

    gross = np.sum(weights * R_h, axis=1)
    gross_d1 = np.sum(weights * R_h_d1, axis=1)
    gross_d2 = np.sum(weights * R_h_d2, axis=1)

    if mode == "beta_neutral":
        net_exp = np.sum(weights, axis=1)
        hedge_turn = np.abs(np.diff(net_exp, prepend=0.0))
        gross_use = gross - net_exp * ew_ret
        gross_d1_use = gross_d1 - net_exp * ew_d1
        gross_d2_use = gross_d2 - net_exp * ew_d2
        turn_use = turnover + hedge_turn
    else:
        gross_use = gross
        gross_d1_use = gross_d1
        gross_d2_use = gross_d2
        turn_use = turnover

    net_5 = gross_use - (fee_bps * 1e-4) * turn_use
    net_2 = gross_use - (2.0 * 1e-4) * turn_use
    long_part = np.sum(np.maximum(weights, 0.0) * R_h, axis=1)
    short_part = np.sum(np.minimum(weights, 0.0) * R_h, axis=1)

    act = np.sum(np.abs(weights), axis=1) > 1e-9
    n_act = int(np.sum(act))
    std_n5 = float(np.std(net_5))
    sh = (float(np.mean(net_5)) / std_n5) if std_n5 > 1e-12 else 0.0
    stats = {
        "mode": mode,
        "asym_q": asym_q,
        "n_periods": int(len(idx)),
        "n_active": n_act,
        "gross_bps": round(float(np.mean(gross_use[act]) * 1e4) if n_act > 0 else 0.0, 3),
        "net5_bps": round(float(np.sum(net_5) / max(n_act, 1) * 1e4) if n_act > 0 else 0.0, 3),
        "net2_bps": round(float(np.sum(net_2) / max(n_act, 1) * 1e4) if n_act > 0 else 0.0, 3),
        "cum_net5": round(float(np.sum(net_5)), 5),
        "avg_turn": round(float(np.mean(turn_use)), 4),
        "sharpe_p": round(sh, 4),
    }
    stream_df = pd.DataFrame({
        "gross_ret": gross_use,
        "gross_ret_d1": gross_d1_use,
        "gross_ret_d2": gross_d2_use,
        "turnover": turn_use,
        "bench_ret": ew_ret,
        "long_ret": long_part,
        "short_ret": short_part,
        "active": act.astype(int),
    })
    return stats, stream_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 3 Engine A: GCTE Cascade v2")
    parser.add_argument("--mode", choices=["synthetic", "market"], default="market")
    parser.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um")
    parser.add_argument("--ext-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_ext")
    parser.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/wave3_frameworks")
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    parser.add_argument("--interval", type=str, default="1h")
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--k-lags", type=int, default=3)
    parser.add_argument("--surrogates", type=int, default=15)
    parser.add_argument("--z-thresh", type=float, default=1.8)
    parser.add_argument("--warmup", type=int, default=1200)
    parser.add_argument("--retrain-every", type=int, default=200)
    parser.add_argument("--train-window", type=int, default=1000)
    parser.add_argument("--max-bars", type=int, default=22000)
    parser.add_argument("--use-positioning", action="store_true")
    parser.add_argument("--fee-bps", type=float, default=5.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "synthetic":
        syms, R1, Z, Rfwd, ts = make_synthetic_gcte_panel()
        horizon, warmup, pos_used = 1, 600, 0
        tag = "gcte_v2_synthetic"
    else:
        syms, R1, Z, Rfwd, ts, pos_used = load_extended_panel(
            Path(args.data_dir), Path(args.ext_dir), args.symbols, args.interval,
            args.horizon, use_positioning=args.use_positioning,
        )
        if args.max_bars > 0 and len(R1) > args.max_bars:
            R1, Z, Rfwd, ts = R1[-args.max_bars:], Z[-args.max_bars:], Rfwd[-args.max_bars:], ts[-args.max_bars:]
        horizon = args.horizon
        warmup = min(args.warmup, len(R1) // 3)
        ptag = "pos" if args.use_positioning else "px"
        tag = f"gcte_v2_{len(syms)}c_{ptag}_{args.interval}_h{horizon}"

    T, N = R1.shape
    engine = GCTECascadeV2(
        n_nodes=N, k_lags=args.k_lags, lag=1,
        n_surrogates=args.surrogates, surrogate_z_thresh=args.z_thresh,
    )
    asym = np.zeros(T, dtype=np.float64)
    dir_sigs = np.zeros((T, N), dtype=np.float64)
    edge_hist = []

    for t in range(warmup, T):
        if (t - warmup) % args.retrain_every == 0:
            end_tr = t - horizon
            start_tr = max(0, end_tr - args.train_window)
            S_tr = Z[start_tr:end_tr] if (args.use_positioning and pos_used > 0) else None
            engine.fit_window(R1[start_tr:end_tr], S_hist=S_tr)
            edge_hist.append(engine.active_edge_count)
        a_val, d_sig, _ = engine.step(Z[t])
        asym[t] = a_val
        dir_sigs[t] = d_sig

    oos = slice(warmup, None)
    idx_ts = ts[oos][np.arange(0, len(ts[oos]), horizon)]
    summary = {
        "framework": "GCTE_Cascade_V2",
        "tag": tag,
        "n_symbols": N,
        "symbols": syms,
        "pos_symbols_loaded": pos_used,
        "avg_active_edges": round(float(np.mean(edge_hist)) if edge_hist else 0.0, 2),
        "horizon": horizon,
        "results": {},
    }

    print(f"=== {tag} (N={N}, pos_used={pos_used}, avg_edges={summary['avg_active_edges']}) ===")
    for pmode in ["dir", "beta_neutral", "dollar_neutral"]:
        summary["results"][pmode] = {}
        for aq in [0.0, 0.70, 0.85, 0.92]:
            st, sdf = eval_stream(dir_sigs[oos], asym[oos], Rfwd[oos], horizon, args.fee_bps, aq, pmode)
            summary["results"][pmode][f"q{aq:.2f}"] = st
            print(f"  [{pmode:14s} q={aq:.2f}] {st}")
            if aq in (0.0, 0.85):
                sdf.insert(0, "timestamp", idx_ts)
                save_table(sdf, out_dir / f"{tag}_{pmode}_q{int(aq*100):02d}_portfolio")

    (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(11, 5))
    for pmode, col in [("dir", "#f59e0b"), ("beta_neutral", "#38bdf8"), ("dollar_neutral", "#a78bfa")]:
        _, sdf = eval_stream(dir_sigs[oos], asym[oos], Rfwd[oos], horizon, args.fee_bps, 0.85, pmode)
        net = sdf["gross_ret"].to_numpy() - (args.fee_bps * 1e-4) * sdf["turnover"].to_numpy()
        ax.plot(np.cumsum(net), label=f"{pmode} q=0.85", color=col)
    ax.set_title(f"{tag} | OOS Cumulative Net Log Return (fee={args.fee_bps} bps)")
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / f"{tag}_report.png", dpi=130)
    plt.close(fig)
    print(f"[DONE] Saved {tag} outputs to {out_dir}")


if __name__ == "__main__":
    main()
