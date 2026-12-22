"""
Wave 3 Engine C (New Paradigm): Rough Path Signature (Levy Area) x Predictive Coding
Combines two mechanisms completely absent from Waves 1 and 2:
  1) Truncated Depth-2 Path Signatures (first-order increments + antisymmetric Levy
     areas A_{ij} = 0.5 * sum(dX_i * X_j - dX_j * X_i)) directly quantifying exact
     intra-window event ordering ("did buying lead price, or did price spike first?")
  2) Zero-backprop Predictive Coding Equilibrium Layer: local precision-weighted
     prediction-error units (epsilon_i = pi_i * (r_i - hat_r_i)) down-weight noisy
     signature channels automatically via inverse-variance precision updates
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


def compute_depth2_signature(window: np.ndarray) -> np.ndarray:
    """
    window: shape (W, d) standardized path coordinates.
    Returns depth-1 total increments (d,) + depth-2 antisymmetric Levy areas (d*(d-1)/2,).
    """
    W, d = window.shape
    path = window - window[0:1, :]
    dX = np.diff(path, axis=0)
    inc1 = path[-1]
    # Exact trapezoidal discrete Ito/Stratonovich area integral
    mid = 0.5 * (path[:-1] + path[1:])
    sig2 = mid.T @ dX  # (d, d)
    areas = []
    for i in range(d):
        for j in range(i + 1, d):
            areas.append(0.5 * (sig2[i, j] - sig2[j, i]))
    feat = np.concatenate([inc1, np.array(areas, dtype=np.float64)])
    return np.tanh(feat / (np.sqrt(float(W)) + 1e-8))


class PredictiveCodingSignatureEngine:
    """
    Single-target precision-weighted Predictive Coding inference & local Hebbian update.
    Zero backpropagation; generative map w tracks E[y -> s] modulated by learned channel
    precision pi_k = 1 / (ema_err_var_k + eps).
    """

    def __init__(self, n_sig: int, lr_w: float = 0.008, reg: float = 0.002, prec_beta: float = 0.985) -> None:
        self.D = n_sig
        self.lr_w = lr_w
        self.reg = reg
        self.prec_beta = prec_beta
        # Generative weights w: predicts signature channel s_k from latent target y
        self.w = np.zeros(n_sig, dtype=np.float64)
        self.err_var = np.ones(n_sig, dtype=np.float64) * 0.25
        self.prior_prec = 0.50

    def predict(self, s: np.ndarray) -> Tuple[float, float]:
        # MAP equilibrium solution of local free energy F = 0.5 * sum_k pi_k (s_k - w_k y)^2 + 0.5 * pi_0 y^2
        pi = 1.0 / (self.err_var + 0.05)
        num = float(np.sum(pi * self.w * s))
        den = float(np.sum(pi * (self.w ** 2)) + self.prior_prec + 1e-9)
        y_hat = num / den
        # Precision of latent estimate acts as native confidence score
        conf = den - self.prior_prec
        return y_hat, conf

    def update_local(self, s_past: np.ndarray, y_true: float) -> None:
        # Local prediction error unit at each signature sensor k
        eps = s_past - self.w * y_true
        self.err_var = self.prec_beta * self.err_var + (1.0 - self.prec_beta) * (eps ** 2)
        pi = 1.0 / (self.err_var + 0.05)
        # Pure local Hebbian precision-weighted update + gentle shrinkage
        self.w = np.clip(self.w + self.lr_w * (pi * eps * y_true) - self.reg * self.w, -3.0, 3.0)


def load_path_matrix(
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
    vol = df["volume"].astype("float64")
    lr = np.log(close / close.shift(1))
    rstd = lr.rolling(vol_win, min_periods=20).std().clip(lower=1e-8)
    imb = (2.0 * df["taker_buy_base"].astype("float64") / (vol + 1e-12)) - 1.0 if "taker_buy_base" in df.columns else (close - df["open"].astype("float64")) / (df["high"] - df["low"]).clip(lower=1e-12)
    qv = np.log1p((df["quote_volume"].astype("float64") if "quote_volume" in df.columns else vol * close).clip(lower=0.0))
    qv_z = (qv - qv.rolling(vol_win, min_periods=20).mean()) / qv.rolling(vol_win, min_periods=20).std().clip(lower=1e-8)

    cols = {
        "p_cum": (lr / rstd).cumsum(),
        "imb_cum": imb.cumsum(),
        "vol_cum": qv_z.cumsum(),
    }
    if use_positioning and ext_dir is not None and ext_dir.exists():
        pp = ext_dir / f"{symbol}_premium_{interval}.parquet"
        if pp.exists():
            pf = pd.read_parquet(pp)
            pf["close_time"] = pd.to_datetime(pf["close_time"], utc=True)
            df = pd.merge_asof(df, pf.sort_values("close_time")[["close_time", "close"]].rename(columns={"close": "prem"}), on="close_time", direction="backward")
            pz = (df["prem"] - df["prem"].rolling(vol_win, min_periods=20).mean()) / df["prem"].rolling(vol_win, min_periods=20).std().clip(lower=1e-8)
            cols["prem_cum"] = pz.fillna(0.0).cumsum()
        mp = ext_dir / f"{symbol}_metrics_1h.parquet"
        if mp.exists():
            mf = pd.read_parquet(mp)
            mf["available_time"] = pd.to_datetime(mf["available_time"], utc=True)
            df = pd.merge_asof(df, mf.sort_values("available_time"), left_on="close_time", right_on="available_time", direction="backward")
            oi_d = np.log((df["sum_open_interest"] + 1e-6) / (df["sum_open_interest"].shift(1) + 1e-6))
            oz = oi_d / oi_d.rolling(vol_win, min_periods=20).std().clip(lower=1e-8)
            cols["oi_cum"] = oz.fillna(0.0).cumsum()

    path_df = pd.DataFrame(cols)
    ret_next = np.log(close.shift(-horizon) / close)
    y_s = np.tanh(ret_next / (1.5 * rstd * np.sqrt(horizon)))
    valid = path_df.notna().all(axis=1) & ret_next.notna() & y_s.notna()
    return (
        path_df.loc[valid].to_numpy(dtype=np.float64),
        y_s.loc[valid].to_numpy(dtype=np.float64),
        ret_next.loc[valid].to_numpy(dtype=np.float64),
        df.loc[valid, "open_time"].to_numpy(),
        list(cols.keys()),
    )


def make_synthetic_levy_data(n_bars: int = 5000, sig_win: int = 10, seed: int = 141):
    """
    Zero net increment lead-lag puzzle: both path A and path B start and end at (0, 0),
    ONLY the Levy area (clockwise vs counter-clockwise order of flow vs price) predicts return!
    """
    rng = np.random.default_rng(seed)
    P = np.zeros((n_bars, 3), dtype=np.float64)
    ret = rng.normal(0.0, 0.0012, size=n_bars)
    t = sig_win
    while t < n_bars - sig_win:
        mode = rng.choice([0, 1, 2], p=[0.4, 0.3, 0.3])
        angles = np.linspace(0.0, 2.0 * np.pi, sig_win)
        if mode == 1:
            # Counter-clockwise loop in (price, flow): zero net increment, pure positive Levy area!
            dp = np.sin(angles) * 2.2
            df_v = (1.0 - np.cos(angles)) * 2.2
            P[t : t + sig_win, 0] = P[t - 1, 0] + dp
            P[t : t + sig_win, 1] = P[t - 1, 1] + df_v
            P[t : t + sig_win, 2] = P[t - 1, 2] + np.cumsum(rng.normal(0.0, 0.25, sig_win))
            ret[t + sig_win - 1] = 0.0085 + rng.normal(0.0, 0.0010)
            ret[t + sig_win - 2] = 0.0055 + rng.normal(0.0, 0.0010)
        elif mode == 2:
            # Clockwise loop: zero net increment, pure negative Levy area!
            dp = -np.sin(angles) * 2.2
            df_v = (1.0 - np.cos(angles)) * 2.2
            P[t : t + sig_win, 0] = P[t - 1, 0] + dp
            P[t : t + sig_win, 1] = P[t - 1, 1] + df_v
            P[t : t + sig_win, 2] = P[t - 1, 2] + np.cumsum(rng.normal(0.0, 0.25, sig_win))
            ret[t + sig_win - 1] = -0.0085 + rng.normal(0.0, 0.0010)
            ret[t + sig_win - 2] = -0.0055 + rng.normal(0.0, 0.0010)
        else:
            P[t : t + sig_win] = P[t - 1] + np.cumsum(rng.normal(0.0, 0.45, (sig_win, 3)), axis=0)
        t += sig_win
    return P, np.tanh(ret / 0.004), ret, np.arange(n_bars)


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 3 Engine C: Path Signature x Predictive Coding")
    parser.add_argument("--mode", choices=["synthetic", "market"], default="market")
    parser.add_argument("--symbol", type=str, default="BTCUSDT")
    parser.add_argument("--interval", type=str, default="1h")
    parser.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um")
    parser.add_argument("--ext-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_ext")
    parser.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/wave3_frameworks")
    parser.add_argument("--sig-win", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1500)
    parser.add_argument("--max-bars", type=int, default=28000)
    parser.add_argument("--use-positioning", action="store_true")
    parser.add_argument("--fee-bps", type=float, default=5.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "synthetic":
        P, y_s, ret_next, ts = make_synthetic_levy_data(sig_win=args.sig_win)
        horizon, warmup, ch_names = 1, 800, ["p", "flow", "vol"]
        tag = "sig_pc_synthetic"
    else:
        dp = Path(args.data_dir) / f"{args.symbol}_{args.interval}.parquet"
        P, y_s, ret_next, ts, ch_names = load_path_matrix(
            dp, Path(args.ext_dir), args.symbol, args.interval, args.horizon, use_positioning=args.use_positioning
        )
        if args.max_bars > 0 and len(P) > args.max_bars:
            P, y_s, ret_next, ts = P[-args.max_bars:], y_s[-args.max_bars:], ret_next[-args.max_bars:], ts[-args.max_bars:]
        horizon = args.horizon
        warmup = min(args.warmup, len(P) // 3)
        ptag = "pos" if len(ch_names) > 3 else "px"
        tag = f"sig_pc_{args.symbol}_{ptag}_{args.interval}_h{horizon}"

    d = P.shape[1]
    n_sig = d + d * (d - 1) // 2
    engine = PredictiveCodingSignatureEngine(n_sig=n_sig)
    preds = np.full(len(P), np.nan, dtype=np.float64)
    confs = np.full(len(P), np.nan, dtype=np.float64)
    pending = deque()

    for t in range(args.sig_win, len(P)):
        sig_vec = compute_depth2_signature(P[t - args.sig_win : t + 1])
        if len(pending) >= horizon:
            sp, yp = pending.popleft()
            if t % horizon == 0:
                engine.update_local(sp, yp)
        pr, cf = engine.predict(sig_vec)
        preds[t], confs[t] = pr, cf
        pending.append((sig_vec, y_s[t]))

    oos = slice(warmup, None)
    p_oos, r_oos = preds[oos], ret_next[oos]
    print(f"=== {tag} (channels={ch_names}, sig_dim={n_sig}) ===")
    summary = {"framework": "Path_Signature_Predictive_Coding", "tag": tag, "channels": ch_names, "quantiles": {}}
    finite_abs = np.abs(p_oos[np.isfinite(p_oos)])
    for q in [0.0, 0.70, 0.85, 0.92]:
        th = float(np.quantile(finite_abs, q)) if q > 0 else 0.0
        idx = np.arange(0, len(p_oos), horizon)
        ph, rh = p_oos[idx], r_oos[idx]
        pos = np.where(np.abs(ph) > th, np.sign(ph), 0.0)
        turn = np.abs(np.diff(pos, prepend=0.0))
        gross = pos * rh
        net5 = gross - (args.fee_bps * 1e-4) * turn
        act = pos != 0.0
        na = int(np.sum(act))
        m = {
            "n_active": na,
            "pearson_ic": round(float(np.corrcoef(p_oos, r_oos)[0, 1]), 5) if np.std(p_oos) > 1e-12 else 0.0,
            "spearman_ic": round(float(spearmanr(p_oos, r_oos).statistic), 5) if np.std(p_oos) > 1e-12 else 0.0,
            "act_dir": round(float(np.mean(pos[act] == np.sign(rh[act]))) if na > 0 else 0.0, 5),
            "gross_bps": round(float(np.mean(gross[act]) * 1e4) if na > 0 else 0.0, 3),
            "net5_bps": round(float(np.sum(net5) / max(na, 1) * 1e4) if na > 0 else 0.0, 3),
            "cum_net5": round(float(np.sum(net5)), 5),
            "avg_turn": round(float(np.mean(turn)), 4),
        }
        summary["quantiles"][f"q{q:.2f}"] = m
        print(f"  [q={q:.2f}] {m}")

    (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_table(
        pd.DataFrame({"timestamp": ts[oos], "ret_next": r_oos, "pred": p_oos, "conf": confs[oos]}),
        out_dir / f"{tag}_preds",
    )
    print(f"[DONE] Saved {tag} outputs to {out_dir}")


if __name__ == "__main__":
    main()
