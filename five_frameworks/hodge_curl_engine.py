"""
Framework 2: Helmholtz-Hodge Solenoidal Dynamics Engine
Decomposes empirical 3D market state-space velocity into dissipative gradient flow
(mean reversion) and solenoidal curl flow (rotational capital cycling), without
neural weights or backpropagation.
"""
import argparse
import json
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


class HelmholtzHodgeField:
    """Discrete 3D grid Helmholtz-Hodge decomposition on [-1, 1]^3."""

    def __init__(self, grid_n: int = 7, min_count: float = 6.0) -> None:
        self.G = grid_n
        self.min_count = min_count
        self.dx = 2.0 / grid_n
        self.vel_field = np.zeros((grid_n, grid_n, grid_n, 3), dtype=np.float64)
        self.grad_field = np.zeros((grid_n, grid_n, grid_n, 3), dtype=np.float64)
        self.curl_field = np.zeros((grid_n, grid_n, grid_n, 3), dtype=np.float64)
        self.curl_mag = np.zeros((grid_n, grid_n, grid_n), dtype=np.float64)
        self.ret_field = np.zeros((grid_n, grid_n, grid_n), dtype=np.float64)
        self.counts = np.zeros((grid_n, grid_n, grid_n), dtype=np.float64)

        n_cells = grid_n ** 3
        L = np.zeros((n_cells, n_cells), dtype=np.float64)

        def flat(i, j, k):
            return (i * grid_n + j) * grid_n + k

        for i in range(grid_n):
            for j in range(grid_n):
                for k in range(grid_n):
                    u = flat(i, j, k)
                    deg = 0.0
                    for di, dj, dk in [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)]:
                        ni, nj, nk = i + di, j + dj, k + dk
                        if 0 <= ni < grid_n and 0 <= nj < grid_n and 0 <= nk < grid_n:
                            L[u, flat(ni, nj, nk)] = -1.0
                            deg += 1.0
                    L[u, u] = deg
        self.L_reg = L / (self.dx ** 2) + 1e-4 * np.eye(n_cells)

    def _bin_index(self, s3: np.ndarray) -> np.ndarray:
        idx = np.floor((np.clip(s3, -0.9999, 0.9999) + 1.0) / self.dx).astype(np.int64)
        return np.clip(idx, 0, self.G - 1)

    def fit_window(self, S_hist: np.ndarray, dS_hist: np.ndarray, r_hist: np.ndarray) -> None:
        G = self.G
        self.vel_field.fill(0.0)
        self.ret_field.fill(0.0)
        self.counts.fill(0.0)

        idx = self._bin_index(S_hist)
        w_time = np.exp(np.linspace(-1.5, 0.0, len(S_hist)))
        for t in range(len(S_hist)):
            i, j, k = idx[t, 0], idx[t, 1], idx[t, 2]
            w = w_time[t]
            self.counts[i, j, k] += w
            self.vel_field[i, j, k] += w * dS_hist[t]
            self.ret_field[i, j, k] += w * r_hist[t]

        valid = self.counts >= self.min_count
        denom = np.where(valid, self.counts, 1.0)
        self.vel_field = np.where(valid[..., None], self.vel_field / denom[..., None], 0.0)
        self.ret_field = np.where(valid, self.ret_field / denom, 0.0)

        vx, vy, vz = self.vel_field[..., 0], self.vel_field[..., 1], self.vel_field[..., 2]
        div_v = (
            np.gradient(vx, self.dx, axis=0)
            + np.gradient(vy, self.dx, axis=1)
            + np.gradient(vz, self.dx, axis=2)
        )

        phi = np.linalg.solve(self.L_reg, div_v.ravel()).reshape((G, G, G))
        gx, gy, gz = np.gradient(phi, self.dx)
        self.grad_field = np.stack([-gx, -gy, -gz], axis=-1)
        self.curl_field = self.vel_field - self.grad_field

        cx = np.gradient(vz, self.dx, axis=1) - np.gradient(vy, self.dx, axis=2)
        cy = np.gradient(vx, self.dx, axis=2) - np.gradient(vz, self.dx, axis=0)
        cz = np.gradient(vy, self.dx, axis=0) - np.gradient(vx, self.dx, axis=1)
        self.curl_mag = np.sqrt(cx ** 2 + cy ** 2 + cz ** 2)

    def predict_one(self, s3: np.ndarray) -> tuple:
        i, j, k = self._bin_index(s3[None, :])[0]
        if self.counts[i, j, k] < self.min_count:
            return 0.0, 0.0, 0.0
        r_hat = float(self.ret_field[i, j, k])
        grad_x = float(self.grad_field[i, j, k, 0])
        curl_x = float(self.curl_field[i, j, k, 0])
        c_mag = float(self.curl_mag[i, j, k])
        full_sig = r_hat + 0.002 * curl_x
        return full_sig, grad_x, c_mag


def make_synthetic_solenoidal_data(n_bars: int = 6000, seed: int = 21):
    rng = np.random.default_rng(seed)
    S = np.zeros((n_bars, 3), dtype=np.float64)
    S[0] = [0.6, 0.0, 0.0]
    dt = 0.25
    for t in range(1, n_bars):
        x, y, z = S[t - 1]
        r2 = x * x + y * y
        dx = -0.85 * y + 0.35 * x * (0.45 - r2) + rng.normal(0.0, 0.08)
        dy = 0.85 * x + 0.35 * y * (0.45 - r2) + rng.normal(0.0, 0.08)
        dz = -0.40 * z + 0.50 * x * y + rng.normal(0.0, 0.08)
        S[t] = np.clip(S[t - 1] + dt * np.array([dx, dy, dz]), -0.99, 0.99)
    dS = np.vstack([np.diff(S, axis=0), np.zeros((1, 3))])
    ret_next = 0.012 * dS[:, 0] + rng.normal(0.0, 0.0012, size=n_bars)
    return S, dS, ret_next, np.arange(n_bars)


def main() -> None:
    parser = argparse.ArgumentParser(description="Framework 2: Helmholtz-Hodge Solenoidal Dynamics")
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
    parser.add_argument("--warmup", type=int, default=2000)
    parser.add_argument("--retrain-every", type=int, default=400)
    parser.add_argument("--train-window", type=int, default=5000)
    parser.add_argument("--grid-n", type=int, default=7)
    parser.add_argument("--max-bars", type=int, default=20000)
    parser.add_argument("--fee-bps", type=float, default=5.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "synthetic":
        S, dS, ret_next, ts = make_synthetic_solenoidal_data()
        horizon = 1
        fee_bps = 5.0
        warmup = 1200
        tag = "hodge_synthetic"
    else:
        df = pd.read_parquet(args.data_path)
        X, ret_next, ts = build_causal_features(df, horizon=args.horizon)
        if args.max_bars > 0 and len(X) > args.max_bars:
            X, ret_next, ts = X[-args.max_bars :], ret_next[-args.max_bars :], ts[-args.max_bars :]
        S = np.column_stack([X[:, 1], X[:, 5], X[:, 7]])
        dS = np.zeros_like(S)
        dS[:-args.horizon] = S[args.horizon :] - S[:-args.horizon]
        horizon = args.horizon
        fee_bps = args.fee_bps
        warmup = min(args.warmup, len(S) // 3)
        tag = f"hodge_{Path(args.data_path).stem}_h{horizon}"

    field = HelmholtzHodgeField(grid_n=args.grid_n)
    pred_full = np.full(len(S), np.nan, dtype=np.float64)
    pred_grad = np.full(len(S), np.nan, dtype=np.float64)
    curl_vals = np.full(len(S), np.nan, dtype=np.float64)

    for t in range(warmup, len(S)):
        if (t - warmup) % args.retrain_every == 0:
            end_tr = t - horizon
            start_tr = max(0, end_tr - args.train_window)
            field.fit_window(S[start_tr:end_tr], dS[start_tr:end_tr], ret_next[start_tr:end_tr])
        f_sig, g_sig, c_mag = field.predict_one(S[t])
        pred_full[t] = f_sig
        pred_grad[t] = g_sig
        curl_vals[t] = c_mag

    oos = slice(warmup, None)
    curl_q75 = float(np.nanquantile(curl_vals[oos], 0.75))
    pred_curl_gated = np.where(curl_vals >= curl_q75, pred_full, 0.0)

    summary = {
        "framework": "Helmholtz_Hodge_Solenoidal",
        "mode": args.mode,
        "tag": tag,
        "horizon": horizon,
        "fee_bps_one_way": fee_bps,
        "models": {},
    }

    print(f"=== {tag} (Helmholtz-Hodge Solenoidal Field) ===")
    for name, arr in [
        ("hodge_full", pred_full),
        ("hodge_grad_only", pred_grad),
        ("hodge_top25_curl_gated", pred_curl_gated),
    ]:
        m = eval_active_metrics(arr[oos], ret_next[oos], fee_bps_one_way=fee_bps, horizon=horizon, thresh=0.0)
        summary["models"][name] = m
        print(f"  {name:24s} | {m}")

    (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_table(
        pd.DataFrame(
            {
                "timestamp": ts[oos],
                "ret_next": ret_next[oos],
                "pred_full": pred_full[oos],
                "pred_grad": pred_grad[oos],
                "curl_mag": curl_vals[oos],
            }
        ),
        out_dir / f"{tag}_preds",
    )

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    idx = np.arange(0, len(ret_next[oos]), horizon)
    r_h = ret_next[oos][idx]
    for name, arr, col in [
        ("hodge_full", pred_full[oos], "#f59e0b"),
        ("hodge_grad_only", pred_grad[oos], "#94a3b8"),
        ("hodge_top25_curl", pred_curl_gated[oos], "#38bdf8"),
    ]:
        p_h = np.nan_to_num(arr[idx])
        pos = np.sign(p_h)
        turn = np.abs(np.diff(pos, prepend=0.0))
        net = pos * r_h - (fee_bps * 1e-4) * turn
        axes[0].plot(np.cumsum(net), label=name, color=col)
    axes[0].set_title(f"{tag} | OOS Cumulative Net Log Return")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    mid_z = args.grid_n // 2
    u_curl = field.curl_field[:, :, mid_z, 0]
    v_curl = field.curl_field[:, :, mid_z, 1]
    im = axes[1].imshow(field.curl_mag[:, :, mid_z].T, origin="lower", cmap="inferno", extent=[-1, 1, -1, 1])
    grid_c = np.linspace(-1 + field.dx / 2, 1 - field.dx / 2, args.grid_n)
    GX, GY = np.meshgrid(grid_c, grid_c)
    axes[1].quiver(GX, GY, u_curl.T, v_curl.T, color="white")
    axes[1].set_title("Learned Solenoidal Curl Field (Mid Vol Slice)")
    axes[1].set_xlabel("Momentum")
    axes[1].set_ylabel("Imbalance")
    plt.colorbar(im, ax=axes[1], fraction=0.046)
    plt.tight_layout()
    plt.savefig(out_dir / f"{tag}_report.png", dpi=130)
    plt.close(fig)
    print(f"[DONE] Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()

