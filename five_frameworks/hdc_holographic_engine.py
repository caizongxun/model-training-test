"""
Framework 4: Hyperdimensional Computing (VSA / 10,000-dim Holographic Sequence Memory)
Encodes multi-bar trajectories into 10,000-dimensional bipolar hypervectors using
correlated level vectors, feature-key binding, and cyclic temporal permutation.
Trains in a single pass without backpropagation by variance-weighted bundling of
extreme-move prototypes only.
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


class HyperdimensionalTrajectoryEngine:
    def __init__(
        self,
        n_features: int,
        dim: int = 10000,
        n_levels: int = 21,
        seq_len: int = 6,
        forget: float = 0.9985,
        deadzone_bps: float = 12.0,
        seed: int = 42,
    ) -> None:
        self.D = dim
        self.F = n_features
        self.L = n_levels
        self.W = seq_len
        self.forget = forget
        self.deadzone = deadzone_bps * 1e-4

        rng = np.random.default_rng(seed)
        self.key_hvs = rng.choice([-1.0, 1.0], size=(n_features, dim)).astype(np.float32)

        levels = np.empty((n_levels, dim), dtype=np.float32)
        base = rng.choice([-1.0, 1.0], size=dim).astype(np.float32)
        levels[0] = base
        perm = rng.permutation(dim)
        chunk = dim // (n_levels - 1)
        cur = base.copy()
        for lv in range(1, n_levels):
            s = (lv - 1) * chunk
            e = dim if lv == n_levels - 1 else lv * chunk
            cur[perm[s:e]] *= -1.0
            levels[lv] = cur
        self.level_hvs = levels

        self.proto_up = np.zeros(dim, dtype=np.float32)
        self.proto_dn = np.zeros(dim, dtype=np.float32)
        self.bar_buf = deque(maxlen=seq_len)

    def _encode_bar(self, x: np.ndarray) -> np.ndarray:
        bins = np.floor((np.clip(x, -0.9999, 0.9999) + 1.0) * 0.5 * self.L).astype(np.int64)
        bins = np.clip(bins, 0, self.L - 1)
        bound = self.key_hvs * self.level_hvs[bins]
        hv = np.sum(bound, axis=0)
        return np.where(hv >= 0.0, 1.0, -1.0).astype(np.float32)

    def encode_sequence(self, x: np.ndarray) -> np.ndarray:
        bar_hv = self._encode_bar(x)
        self.bar_buf.append(bar_hv)
        acc = np.zeros(self.D, dtype=np.float32)
        for lag, hv in enumerate(reversed(self.bar_buf)):
            acc += np.roll(hv, lag * 13)
        norm = float(np.linalg.norm(acc)) + 1e-8
        return acc / norm

    def predict(self, seq_hv: np.ndarray) -> float:
        nu = float(np.linalg.norm(self.proto_up))
        nd = float(np.linalg.norm(self.proto_dn))
        if nu < 1e-6 or nd < 1e-6:
            return 0.0
        sim_up = float(np.dot(seq_hv, self.proto_up) / nu)
        sim_dn = float(np.dot(seq_hv, self.proto_dn) / nd)
        return sim_up - sim_dn

    def update(self, seq_hv_past: np.ndarray, realized_ret: float) -> None:
        self.proto_up *= self.forget
        self.proto_dn *= self.forget
        if abs(realized_ret) < self.deadzone:
            return
        pred_now = self.predict(seq_hv_past)
        target_sign = 1.0 if realized_ret > 0.0 else -1.0
        err_weight = float(np.clip(1.0 - target_sign * pred_now * 2.5, 0.15, 2.0))
        mag_weight = float(np.clip(abs(realized_ret) / self.deadzone, 1.0, 3.0))
        w = np.float32(err_weight * mag_weight)
        if realized_ret > 0.0:
            self.proto_up += w * seq_hv_past
        else:
            self.proto_dn += w * seq_hv_past


def make_synthetic_sequence_data(n_bars: int = 5000, seed: int = 41):
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 0.35, size=(n_bars, 6))
    r = rng.normal(0.0, 0.0012, size=n_bars)
    for t in range(10, n_bars - 2, 10):
        mode = rng.choice([0, 1, 2])
        if mode == 1:
            X[t - 2, 0], X[t - 1, 1], X[t, 2] = 0.85, -0.80, 0.75
            r[t] = 0.0075 + rng.normal(0.0, 0.0012)
        elif mode == 2:
            X[t - 2, 2], X[t - 1, 1], X[t, 0] = 0.75, -0.80, 0.85
            r[t] = -0.0075 + rng.normal(0.0, 0.0012)
    return np.clip(X, -1.0, 1.0), r, np.arange(n_bars)


def main() -> None:
    parser = argparse.ArgumentParser(description="Framework 4: Hyperdimensional Computing VSA")
    parser.add_argument("--mode", choices=["synthetic", "market"], default="market")
    parser.add_argument(
        "--data-path",
        type=str,
        default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um/BTCUSDT_1h.parquet",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/five_frameworks",
    )
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1500)
    parser.add_argument("--dim", type=int, default=10000)
    parser.add_argument("--seq-len", type=int, default=6)
    parser.add_argument("--deadzone-bps", type=float, default=20.0)
    parser.add_argument("--max-bars", type=int, default=20000)
    parser.add_argument("--fee-bps", type=float, default=5.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "synthetic":
        X, ret_next, ts = make_synthetic_sequence_data()
        horizon = 1
        fee_bps = 5.0
        warmup = 1000
        deadzone = 25.0
        tag = "hdc_synthetic"
    else:
        df = pd.read_parquet(args.data_path)
        X, ret_next, ts = build_causal_features(df, horizon=args.horizon)
        if args.max_bars > 0 and len(X) > args.max_bars:
            X, ret_next, ts = X[-args.max_bars :], ret_next[-args.max_bars :], ts[-args.max_bars :]
        horizon = args.horizon
        fee_bps = args.fee_bps
        warmup = min(args.warmup, len(X) // 3)
        deadzone = args.deadzone_bps
        tag = f"hdc_{Path(args.data_path).stem}_h{horizon}"

    engine = HyperdimensionalTrajectoryEngine(
        n_features=X.shape[1],
        dim=args.dim,
        seq_len=args.seq_len,
        deadzone_bps=deadzone,
    )
    preds = np.full(len(X), np.nan, dtype=np.float64)
    pending = deque()

    for t in range(len(X)):
        if len(pending) >= horizon:
            hv_past, r_past = pending.popleft()
            if t % horizon == 0:
                engine.update(hv_past, r_past)
        seq_hv = engine.encode_sequence(X[t])
        preds[t] = engine.predict(seq_hv)
        pending.append((seq_hv, ret_next[t]))

    oos = slice(warmup, None)
    summary = {
        "framework": "Hyperdimensional_Computing_VSA",
        "mode": args.mode,
        "tag": tag,
        "dim": args.dim,
        "seq_len": args.seq_len,
        "horizon": horizon,
        "fee_bps_one_way": fee_bps,
        "quantiles": {},
    }

    print(f"=== {tag} (HDC 10,000-dim Holographic Sequence) ===")
    finite_abs = np.abs(preds[oos][np.isfinite(preds[oos])])
    for q in [0.0, 0.70, 0.85, 0.92]:
        th = float(np.quantile(finite_abs, q)) if q > 0 else 0.0
        m = eval_active_metrics(preds[oos], ret_next[oos], fee_bps_one_way=fee_bps, horizon=horizon, thresh=th)
        summary["quantiles"][f"q{q:.2f}"] = {"thresh": round(th, 6), **m}
        print(f"  [q={q:.2f} th={th:.5f}] {m}")

    (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_table(pd.DataFrame({"timestamp": ts[oos], "ret_next": ret_next[oos], "pred": preds[oos]}), out_dir / f"{tag}_preds")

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
        ax.plot(np.cumsum(net), label=f"HDC q={q:.2f}", color=col)
    ax.set_title(f"{tag} | OOS Cumulative Net Log Return (fee={fee_bps} bps)")
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / f"{tag}_report.png", dpi=130)
    plt.close(fig)
    print(f"[DONE] Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()

