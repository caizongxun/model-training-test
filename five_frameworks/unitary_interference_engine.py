"""
Framework 5: Quantum-Inspired Complex Amplitude Interference Network (Multi-Timeframe)
Aligns 5m, 15m, and 1h completed bars causally (strictly backward-only on close_time),
encodes each scale into complex wave amplitudes psi = r * exp(i * theta), evolves via
an exact Unitary operator U = (I - iH)(I + iH)^(-1) updated by derivative-free SPSA
without backpropagation, and exploits destructive interference to stay flat when
timeframes conflict.
"""
import argparse
import json
from collections import deque
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def save_table(df: pd.DataFrame, path_no_ext: Path) -> None:
    try:
        df.to_parquet(path_no_ext.with_suffix(".parquet"), index=False)
    except ImportError:
        df.to_csv(path_no_ext.with_suffix(".csv"), index=False)


def eval_active_metrics(
    preds: np.ndarray,
    ret_next: np.ndarray,
    fee_bps_one_way: float = 5.0,
    horizon: int = 1,
    thresh: float = 0.0,
) -> dict:
    mask = np.isfinite(preds) & np.isfinite(ret_next)
    p = preds[mask]
    r = ret_next[mask]
    if len(p) < 30:
        return {"n_bars": int(len(p))}

    pearson = float(np.corrcoef(p, r)[0, 1]) if np.std(p) > 1e-12 else 0.0
    spearman = float(spearmanr(p, r).statistic) if np.std(p) > 1e-12 else 0.0

    idx = np.arange(0, len(p), horizon)
    p_h = p[idx]
    r_h = r[idx]
    pos = np.where(np.abs(p_h) > thresh, np.sign(p_h), 0.0)
    turnover = np.abs(np.diff(pos, prepend=0.0))
    gross = pos * r_h
    net = gross - (fee_bps_one_way * 1e-4) * turnover

    active_mask = pos != 0.0
    n_active = int(np.sum(active_mask))
    active_ratio = float(n_active / len(idx)) if len(idx) > 0 else 0.0
    active_dir_acc = (
        float(np.mean(pos[active_mask] == np.sign(r_h[active_mask])))
        if n_active > 0
        else 0.0
    )
    avg_gross_bps = float(np.mean(gross[active_mask]) * 1e4) if n_active > 0 else 0.0
    avg_net_bps = float(np.sum(net) / max(n_active, 1) * 1e4) if n_active > 0 else 0.0

    std_net = float(np.std(net))
    sharpe_bar = (float(np.mean(net)) / std_net) if std_net > 1e-12 else 0.0
    return {
        "n_bars": int(len(p)),
        "n_periods": int(len(idx)),
        "n_active": n_active,
        "active_ratio": round(active_ratio, 4),
        "pearson_ic": round(pearson, 5),
        "spearman_ic": round(spearman, 5),
        "active_dir_acc": round(active_dir_acc, 5),
        "avg_gross_bps_per_active": round(avg_gross_bps, 3),
        "avg_net_bps_per_active": round(avg_net_bps, 3),
        "gross_cum_log_ret": round(float(np.sum(gross)), 5),
        "net_cum_log_ret": round(float(np.sum(net)), 5),
        "avg_turnover": round(float(np.mean(turnover)), 4),
        "per_period_sharpe": round(sharpe_bar, 4),
    }


def build_causal_features(df: pd.DataFrame, horizon: int = 4, vol_win: int = 96):
    close = df["close"].astype("float64")
    open_p = df["open"].astype("float64")
    high = df["high"].astype("float64")
    low = df["low"].astype("float64")
    vol = df["volume"].astype("float64")

    log_ret = np.log(close / close.shift(1))
    bar_range = (high - low).clip(lower=1e-12)
    body_ratio = (close - open_p) / bar_range

    if "taker_buy_base" in df.columns:
        taker_imb = (2.0 * df["taker_buy_base"].astype("float64") / (vol + 1e-12)) - 1.0
    else:
        taker_imb = body_ratio

    q_vol = df["quote_volume"].astype("float64") if "quote_volume" in df.columns else (vol * close)
    log_qv = np.log1p(q_vol.clip(lower=0.0))

    ret_std = log_ret.rolling(vol_win, min_periods=20).std().clip(lower=1e-8)
    qv_mean = log_qv.rolling(vol_win, min_periods=20).mean()
    qv_std = log_qv.rolling(vol_win, min_periods=20).std().clip(lower=1e-8)

    rng_rel = bar_range / close
    rng_mean = rng_rel.rolling(vol_win, min_periods=20).mean()
    rng_std = rng_rel.rolling(vol_win, min_periods=20).std().clip(lower=1e-8)

    feat_df = pd.DataFrame(
        {
            "ret1": np.tanh(log_ret / (2.0 * ret_std)),
            "ret4": np.tanh(log_ret.rolling(4).sum() / (4.0 * ret_std)),
            "ret16": np.tanh(log_ret.rolling(16).sum() / (8.0 * ret_std)),
            "body": body_ratio.clip(-1.0, 1.0),
            "imb": taker_imb.clip(-1.0, 1.0),
            "imb_ma": taker_imb.rolling(8).mean().clip(-1.0, 1.0),
            "vol_z": np.tanh((log_qv - qv_mean) / (2.0 * qv_std)),
            "rng_z": np.tanh((rng_rel - rng_mean) / (2.0 * rng_std)),
        }
    )

    ret_next = np.log(close.shift(-horizon) / close)
    valid = feat_df.notna().all(axis=1) & ret_next.notna()
    X = feat_df.loc[valid].to_numpy(dtype=np.float64)
    r_n = ret_next.loc[valid].to_numpy(dtype=np.float64)
    ts = df.loc[valid, "open_time"].to_numpy()
    return X, r_n, ts


def cayley_unitary(H: np.ndarray) -> np.ndarray:
    k = H.shape[0]
    I = np.eye(k, dtype=np.complex128)
    return (I - 1j * H) @ np.linalg.inv(I + 1j * H)


class UnitaryInterferenceEngine:
    def __init__(self, n_channels: int = 6, lr: float = 0.02, eps: float = 0.05, seed: int = 42) -> None:
        self.K = n_channels
        self.lr = lr
        self.eps = eps
        self.rng = np.random.default_rng(seed)
        self.A = self.rng.normal(0.0, 0.15, size=(n_channels, n_channels))
        self.B = self.rng.normal(0.0, 0.15, size=(n_channels, n_channels))
        self.U = self._build_U(self.A, self.B)
        self.half = n_channels // 2

    def _build_U(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        H = 0.5 * (A + A.T) + 0.5j * (B - B.T)
        return cayley_unitary(H)

    def _forward_with_U(self, U: np.ndarray, psi: np.ndarray) -> tuple:
        out = U @ psi
        amp_long = np.sum(out[: self.half])
        amp_short = np.sum(out[self.half :])
        p_long = float(np.abs(amp_long) ** 2)
        p_short = float(np.abs(amp_short) ** 2)
        total = p_long + p_short + 1e-12
        signal = (p_long - p_short) / (total + 0.5)
        coherence = float((p_long + p_short) / (np.sum(np.abs(psi) ** 2) * self.half + 1e-12))
        return signal, coherence

    def predict(self, psi: np.ndarray) -> tuple:
        return self._forward_with_U(self.U, psi)

    def update_spsa(self, psi_past: np.ndarray, target_scaled: float) -> None:
        dA = self.rng.choice([-1.0, 1.0], size=self.A.shape)
        dB = self.rng.choice([-1.0, 1.0], size=self.B.shape)

        U_plus = self._build_U(self.A + self.eps * dA, self.B + self.eps * dB)
        U_minus = self._build_U(self.A - self.eps * dA, self.B - self.eps * dB)

        s_plus, _ = self._forward_with_U(U_plus, psi_past)
        s_minus, _ = self._forward_with_U(U_minus, psi_past)

        loss_plus = (s_plus - target_scaled) ** 2
        loss_minus = (s_minus - target_scaled) ** 2
        g_scale = np.clip((loss_plus - loss_minus) / (2.0 * self.eps), -2.0, 2.0)

        self.A = np.clip(self.A - self.lr * g_scale * dA, -2.5, 2.5)
        self.B = np.clip(self.B - self.lr * g_scale * dB, -2.5, 2.5)
        self.U = self._build_U(self.A, self.B)


def build_wave_channels(df: pd.DataFrame, prefix: str, vol_win: int = 96) -> pd.DataFrame:
    close = df["close"].astype("float64")
    vol = df["volume"].astype("float64")
    open_p = df["open"].astype("float64")
    high = df["high"].astype("float64")
    low = df["low"].astype("float64")

    log_ret = np.log(close / close.shift(1))
    std = log_ret.rolling(vol_win, min_periods=20).std().clip(lower=1e-8)

    m_now = np.tanh(log_ret.rolling(3).sum() / (3.0 * std))
    m_lag = m_now.shift(2)
    r_p = np.sqrt(m_now ** 2 + m_lag ** 2)
    theta_p = np.arctan2(m_lag, m_now)

    bar_rng = (high - low).clip(lower=1e-12)
    imb = (
        (2.0 * df["taker_buy_base"].astype("float64") / (vol + 1e-12)) - 1.0
        if "taker_buy_base" in df.columns
        else (close - open_p) / bar_rng
    )
    i_now = imb.rolling(4).mean().clip(-1.0, 1.0)
    i_lag = i_now.shift(2)
    r_i = np.sqrt(i_now ** 2 + i_lag ** 2)
    theta_i = np.arctan2(i_lag, i_now)

    ts_col = "close_time" if "close_time" in df.columns else "open_time"
    out = pd.DataFrame(
        {
            "align_time": pd.to_datetime(df[ts_col], utc=True),
            f"{prefix}_p_re": r_p * np.cos(theta_p),
            f"{prefix}_p_im": r_p * np.sin(theta_p),
            f"{prefix}_i_re": r_i * np.cos(theta_i),
            f"{prefix}_i_im": r_i * np.sin(theta_i),
        }
    )
    if prefix == "m15":
        out["open_time"] = df["open_time"]
        out["close"] = close
        out["ret_std"] = std
    return out.dropna().sort_values("align_time").reset_index(drop=True)


def load_multitf_waves(data_dir: Path, symbol: str, horizon: int):
    w5 = build_wave_channels(pd.read_parquet(data_dir / f"{symbol}_5m.parquet"), "m5")
    w15 = build_wave_channels(pd.read_parquet(data_dir / f"{symbol}_15m.parquet"), "m15")
    w60 = build_wave_channels(pd.read_parquet(data_dir / f"{symbol}_1h.parquet"), "h1")

    m = pd.merge_asof(w15, w5, on="align_time", direction="backward")
    m = pd.merge_asof(m, w60, on="align_time", direction="backward")
    m["ret_next"] = np.log(m["close"].shift(-horizon) / m["close"])
    m["y_scaled"] = np.tanh(m["ret_next"] / (1.5 * m["ret_std"] * np.sqrt(horizon)))
    m = m.dropna().reset_index(drop=True)

    channels = []
    for pfx in ["m5", "m15", "h1"]:
        channels.append(m[f"{pfx}_p_re"].to_numpy() + 1j * m[f"{pfx}_p_im"].to_numpy())
        channels.append(m[f"{pfx}_i_re"].to_numpy() + 1j * m[f"{pfx}_i_im"].to_numpy())
    psi = np.column_stack(channels).astype(np.complex128)
    return psi, m["y_scaled"].to_numpy(dtype=np.float64), m["ret_next"].to_numpy(dtype=np.float64), m["open_time"].to_numpy()


def make_synthetic_interference_data(n_bars: int = 5000, seed: int = 51):
    rng = np.random.default_rng(seed)
    K = 6
    psi = np.zeros((n_bars, K), dtype=np.complex128)
    ret = rng.normal(0.0, 0.0012, size=n_bars)
    for t in range(n_bars):
        mode = rng.choice([0, 1, 2], p=[0.70, 0.15, 0.15])
        if mode == 0:
            th = rng.uniform(-np.pi, np.pi, size=K)
            amp = rng.uniform(0.3, 0.9, size=K)
            psi[t] = amp * np.exp(1j * th)
        elif mode == 1:
            th = np.array([0.0, 0.0, 0.0, np.pi, np.pi, np.pi]) + rng.normal(0.0, 0.18, size=K)
            amp = rng.uniform(0.7, 1.0, size=K)
            psi[t] = amp * np.exp(1j * th)
            ret[t] = 0.0065 + rng.normal(0.0, 0.0012)
        else:
            th = np.array([0.0, 2 * np.pi / 3, 4 * np.pi / 3, 0.0, 0.0, 0.0]) + rng.normal(0.0, 0.18, size=K)
            amp = rng.uniform(0.7, 1.0, size=K)
            psi[t] = amp * np.exp(1j * th)
            ret[t] = -0.0065 + rng.normal(0.0, 0.0012)
    y_scaled = np.tanh(ret / 0.004)
    return psi, y_scaled, ret, np.arange(n_bars)


def main() -> None:
    parser = argparse.ArgumentParser(description="Framework 5: Unitary Complex Interference Network")
    parser.add_argument("--mode", choices=["synthetic", "market"], default="market")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um",
    )
    parser.add_argument("--symbol", type=str, default="BTCUSDT")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/five_frameworks",
    )
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1500)
    parser.add_argument("--max-bars", type=int, default=25000)
    parser.add_argument("--fee-bps", type=float, default=5.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "synthetic":
        psi, y_scaled, ret_next, ts = make_synthetic_interference_data()
        horizon = 1
        fee_bps = 5.0
        warmup = 1000
        tag = "unitary_synthetic"
    else:
        psi, y_scaled, ret_next, ts = load_multitf_waves(Path(args.data_dir), args.symbol, args.horizon)
        if args.max_bars > 0 and len(psi) > args.max_bars:
            psi = psi[-args.max_bars :]
            y_scaled = y_scaled[-args.max_bars :]
            ret_next = ret_next[-args.max_bars :]
            ts = ts[-args.max_bars :]
        horizon = args.horizon
        fee_bps = args.fee_bps
        warmup = min(args.warmup, len(psi) // 3)
        tag = f"unitary_{args.symbol}_mtf_h{horizon}"

    engine = UnitaryInterferenceEngine(n_channels=psi.shape[1])
    preds = np.full(len(psi), np.nan, dtype=np.float64)
    cohs = np.full(len(psi), np.nan, dtype=np.float64)
    pending = deque()

    for t in range(len(psi)):
        if len(pending) >= horizon:
            p_past, y_past = pending.popleft()
            if t % horizon == 0:
                engine.update_spsa(p_past, y_past)
        sig, coh = engine.predict(psi[t])
        preds[t] = sig
        cohs[t] = coh
        pending.append((psi[t], y_scaled[t]))

    oos = slice(warmup, None)
    summary = {
        "framework": "Unitary_Complex_Interference",
        "mode": args.mode,
        "tag": tag,
        "horizon": horizon,
        "fee_bps_one_way": fee_bps,
        "quantiles": {},
    }

    print(f"=== {tag} (Unitary Multi-TF Complex Interference) ===")
    finite_abs = np.abs(preds[oos][np.isfinite(preds[oos])])
    for q in [0.0, 0.70, 0.85, 0.92]:
        th = float(np.quantile(finite_abs, q)) if q > 0 else 0.0
        m = eval_active_metrics(preds[oos], ret_next[oos], fee_bps_one_way=fee_bps, horizon=horizon, thresh=th)
        summary["quantiles"][f"q{q:.2f}"] = {"thresh": round(th, 6), **m}
        print(f"  [q={q:.2f} th={th:.5f}] {m}")

    (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_table(
        pd.DataFrame({"timestamp": ts[oos], "ret_next": ret_next[oos], "pred": preds[oos], "coherence": cohs[oos]}),
        out_dir / f"{tag}_preds",
    )

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    idx = np.arange(0, len(ret_next[oos]), horizon)
    p_h = np.nan_to_num(preds[oos][idx])
    r_h = ret_next[oos][idx]
    for q, col in [(0.0, "#94a3b8"), (0.85, "#f59e0b"), (0.92, "#38bdf8")]:
        th = float(np.quantile(finite_abs, q)) if q > 0 else 0.0
        pos = np.where(np.abs(p_h) > th, np.sign(p_h), 0.0)
        turn = np.abs(np.diff(pos, prepend=0.0))
        net = pos * r_h - (fee_bps * 1e-4) * turn
        ax.plot(np.cumsum(net), label=f"Unitary q={q:.2f}", color=col)
    ax.set_title(f"{tag} | OOS Cumulative Net Log Return (fee={fee_bps} bps)")
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / f"{tag}_report.png", dpi=130)
    plt.close(fig)
    print(f"[DONE] Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()

