"""
Framework 3: Cellular Sheaf Frustration Engine (Multi-Asset Market-Neutral)
Aligns multiple assets (BTC, ETH, SOL, BNB, XRP) on timestamps, learns rolling
orthogonal restriction maps between coin state spaces via Procrustes SVD, measures
global Sheaf Dirichlet Energy (topological contradiction), and trades a zero-net-beta
diffusion restoration portfolio strictly when frustration spikes.
"""
import argparse
import json
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def orthogonal_procrustes_map(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Finds orthogonal matrix O minimizing ||A @ O - B||_F."""
    M = A.T @ B
    U, _, Vt = np.linalg.svd(M)
    return U @ Vt


class CellularSheafEngine:
    def __init__(self, n_nodes: int, stalk_dim: int = 4) -> None:
        self.N = n_nodes
        self.d = stalk_dim
        self.L_sheaf = np.eye(n_nodes * stalk_dim, dtype=np.float64)

    def fit_restriction_maps(self, X_win: np.ndarray) -> None:
        N, d = self.N, self.d
        L = np.zeros((N * d, N * d), dtype=np.float64)
        Id = np.eye(d, dtype=np.float64)

        for u in range(N):
            Au = X_win[:, u, :]
            for v in range(u + 1, N):
                Bv = X_win[:, v, :]
                O_uv = orthogonal_procrustes_map(Au, Bv)
                Fu = O_uv.T
                Fv = Id
                resid = float(np.mean(np.sum((Au @ O_uv - Bv) ** 2, axis=1)))
                w_e = 1.0 / (0.25 + resid)

                su = slice(u * d, (u + 1) * d)
                sv = slice(v * d, (v + 1) * d)
                L[su, su] += w_e * (Fu.T @ Fu)
                L[sv, sv] += w_e * (Fv.T @ Fv)
                L[su, sv] -= w_e * (Fu.T @ Fv)
                L[sv, su] -= w_e * (Fv.T @ Fu)

        n_edges = max(1, N * (N - 1) // 2)
        self.L_sheaf = L / n_edges

    def step_frustration(self, x_nodes: np.ndarray) -> tuple:
        x_flat = x_nodes.reshape(-1)
        Lx = self.L_sheaf @ x_flat
        energy = float(x_flat @ Lx)
        diff_nodes = (-Lx).reshape(self.N, self.d)
        sig = diff_nodes[:, 0]
        sig = sig - np.mean(sig)
        return energy, sig


def load_multi_asset_panel(data_dir: Path, symbols: List[str], interval: str, horizon: int, vol_win: int = 96):
    dfs = []
    for sym in symbols:
        p = data_dir / f"{sym}_{interval}.parquet"
        if not p.exists():
            raise FileNotFoundError(f"Missing parquet file: {p}")
        df = pd.read_parquet(p)
        close = df["close"].astype("float64")
        high = df["high"].astype("float64")
        low = df["low"].astype("float64")
        vol = df["volume"].astype("float64")
        open_p = df["open"].astype("float64")

        log_ret = np.log(close / close.shift(1))
        ret_std = log_ret.rolling(vol_win, min_periods=20).std().clip(lower=1e-8)
        bar_rng = (high - low).clip(lower=1e-12)
        if "taker_buy_base" in df.columns:
            imb = (2.0 * df["taker_buy_base"].astype("float64") / (vol + 1e-12)) - 1.0
        else:
            imb = (close - open_p) / bar_rng

        q_vol = df["quote_volume"].astype("float64") if "quote_volume" in df.columns else (vol * close)
        log_qv = np.log1p(q_vol.clip(lower=0.0))
        qv_mean = log_qv.rolling(vol_win, min_periods=20).mean()
        qv_std = log_qv.rolling(vol_win, min_periods=20).std().clip(lower=1e-8)
        qv_z = np.tanh((log_qv - qv_mean) / (2.0 * qv_std))

        sub = pd.DataFrame(
            {
                "open_time": df["open_time"],
                f"{sym}_f0": np.tanh(log_ret / (2.0 * ret_std)),
                f"{sym}_f1": np.tanh(log_ret.rolling(4).sum() / (4.0 * ret_std)),
                f"{sym}_f2": imb.clip(-1.0, 1.0),
                f"{sym}_f3": qv_z,
                f"{sym}_ret": np.log(close.shift(-horizon) / close),
            }
        )
        dfs.append(sub)

    merged = dfs[0]
    for sub in dfs[1:]:
        merged = merged.merge(sub, on="open_time", how="inner")
    merged = merged.dropna().sort_values("open_time").reset_index(drop=True)

    N = len(symbols)
    T = len(merged)
    X_panel = np.zeros((T, N, 4), dtype=np.float64)
    R_panel = np.zeros((T, N), dtype=np.float64)
    for i, sym in enumerate(symbols):
        X_panel[:, i, 0] = merged[f"{sym}_f0"].to_numpy()
        X_panel[:, i, 1] = merged[f"{sym}_f1"].to_numpy()
        X_panel[:, i, 2] = merged[f"{sym}_f2"].to_numpy()
        X_panel[:, i, 3] = merged[f"{sym}_f3"].to_numpy()
        R_panel[:, i] = merged[f"{sym}_ret"].to_numpy()
    return X_panel, R_panel, merged["open_time"].to_numpy()


def make_synthetic_sheaf_panel(n_bars: int = 4000, n_nodes: int = 5, seed: int = 31):
    rng = np.random.default_rng(seed)
    d = 4
    base = rng.normal(0.0, 0.45, size=(n_bars, d))
    rots = []
    for _ in range(n_nodes):
        Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        rots.append(Q)

    X = np.zeros((n_bars, n_nodes, d), dtype=np.float64)
    R = np.zeros((n_bars, n_nodes), dtype=np.float64)
    common_r = rng.normal(0.0, 0.004, size=n_bars)

    for t in range(n_bars):
        for i in range(n_nodes):
            X[t, i] = base[t] @ rots[i] + rng.normal(0.0, 0.06, size=d)
        shock = np.zeros(n_nodes)
        if rng.random() < 0.15:
            shock = rng.normal(0.0, 0.75, size=n_nodes)
            shock -= np.mean(shock)
            X[t, :, 0] += shock
        R[t] = common_r[t] - 0.009 * shock + rng.normal(0.0, 0.001, size=n_nodes)
    return X, R, np.arange(n_bars)


def eval_portfolio(
    signals: np.ndarray,
    energies: np.ndarray,
    R_next: np.ndarray,
    horizon: int,
    fee_bps_one_way: float,
    energy_q: float,
) -> dict:
    idx = np.arange(0, len(signals), horizon)
    S_h = signals[idx]
    E_h = energies[idx]
    R_h = R_next[idx]

    e_thresh = float(np.quantile(E_h, energy_q)) if energy_q > 0 else -1.0
    weights = np.zeros_like(S_h)
    for k in range(len(idx)):
        if E_h[k] >= e_thresh:
            s = S_h[k] - np.mean(S_h[k])
            l1 = np.sum(np.abs(s))
            if l1 > 1e-12:
                weights[k] = s / l1

    turnover = np.sum(np.abs(np.diff(weights, axis=0, prepend=0.0)), axis=1)
    gross = np.sum(weights * R_h, axis=1)
    net = gross - (fee_bps_one_way * 1e-4) * turnover

    active = np.sum(np.abs(weights), axis=1) > 1e-9
    n_active = int(np.sum(active))
    cs_ic = []
    for k in range(len(idx)):
        if active[k] and np.std(S_h[k]) > 1e-12 and np.std(R_h[k]) > 1e-12:
            cs_ic.append(float(spearmanr(S_h[k], R_h[k]).statistic))

    std_net = float(np.std(net))
    sharpe = (float(np.mean(net)) / std_net) if std_net > 1e-12 else 0.0
    return {
        "energy_q": energy_q,
        "n_periods": int(len(idx)),
        "n_active": n_active,
        "mean_cs_spearman": round(float(np.mean(cs_ic)) if cs_ic else 0.0, 5),
        "avg_gross_bps_per_active": round(float(np.mean(gross[active]) * 1e4) if n_active > 0 else 0.0, 3),
        "avg_net_bps_per_active": round(float(np.sum(net) / max(n_active, 1) * 1e4) if n_active > 0 else 0.0, 3),
        "gross_cum_log_ret": round(float(np.sum(gross)), 5),
        "net_cum_log_ret": round(float(np.sum(net)), 5),
        "avg_turnover": round(float(np.mean(turnover)), 4),
        "per_period_sharpe": round(sharpe, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Framework 3: Cellular Sheaf Frustration Engine")
    parser.add_argument("--mode", choices=["synthetic", "market"], default="market")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um",
    )
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"])
    parser.add_argument("--interval", type=str, default="1h")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/five_frameworks",
    )
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1500)
    parser.add_argument("--retrain-every", type=int, default=200)
    parser.add_argument("--train-window", type=int, default=1500)
    parser.add_argument("--max-bars", type=int, default=20000)
    parser.add_argument("--fee-bps", type=float, default=5.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "synthetic":
        X_panel, R_panel, ts = make_synthetic_sheaf_panel()
        horizon = 1
        fee_bps = 5.0
        warmup = 800
        tag = "sheaf_synthetic"
    else:
        X_panel, R_panel, ts = load_multi_asset_panel(Path(args.data_dir), args.symbols, args.interval, args.horizon)
        if args.max_bars > 0 and len(X_panel) > args.max_bars:
            X_panel, R_panel, ts = X_panel[-args.max_bars :], R_panel[-args.max_bars :], ts[-args.max_bars :]
        horizon = args.horizon
        fee_bps = args.fee_bps
        warmup = min(args.warmup, len(X_panel) // 3)
        tag = f"sheaf_{args.interval}_h{horizon}"

    T, N, d = X_panel.shape
    engine = CellularSheafEngine(n_nodes=N, stalk_dim=d)
    energies = np.zeros(T, dtype=np.float64)
    signals = np.zeros((T, N), dtype=np.float64)

    for t in range(warmup, T):
        if (t - warmup) % args.retrain_every == 0:
            end_tr = t - horizon
            start_tr = max(0, end_tr - args.train_window)
            engine.fit_restriction_maps(X_panel[start_tr:end_tr])
        e_val, sig = engine.step_frustration(X_panel[t])
        energies[t] = e_val
        signals[t] = sig

    oos = slice(warmup, None)
    summary = {
        "framework": "Cellular_Sheaf_Frustration",
        "mode": args.mode,
        "tag": tag,
        "symbols": args.symbols if args.mode == "market" else [f"NODE_{i}" for i in range(N)],
        "horizon": horizon,
        "fee_bps_one_way": fee_bps,
        "energy_quantiles": {},
    }

    print(f"=== {tag} (Cellular Sheaf Frustration Market-Neutral) ===")
    for eq in [0.0, 0.70, 0.85, 0.92]:
        m = eval_portfolio(signals[oos], energies[oos], R_panel[oos], horizon=horizon, fee_bps_one_way=fee_bps, energy_q=eq)
        summary["energy_quantiles"][f"q{eq:.2f}"] = m
        print(f"  [energy_q={eq:.2f}] {m}")

    (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 1, figsize=(11, 7))
    idx = np.arange(0, len(signals[oos]), horizon)
    S_h, E_h, R_h = signals[oos][idx], energies[oos][idx], R_panel[oos][idx]
    for eq, col in [(0.0, "#94a3b8"), (0.85, "#f59e0b"), (0.92, "#38bdf8")]:
        eth = float(np.quantile(E_h, eq)) if eq > 0 else -1.0
        w = np.zeros_like(S_h)
        for k in range(len(idx)):
            if E_h[k] >= eth:
                s = S_h[k] - np.mean(S_h[k])
                l1 = np.sum(np.abs(s))
                if l1 > 1e-12:
                    w[k] = s / l1
        turn = np.sum(np.abs(np.diff(w, axis=0, prepend=0.0)), axis=1)
        net = np.sum(w * R_h, axis=1) - (fee_bps * 1e-4) * turn
        axes[0].plot(np.cumsum(net), label=f"Sheaf energy_q={eq:.2f}", color=col)
    axes[0].set_title(f"{tag} | OOS Market-Neutral Net Log Return (fee={fee_bps} bps)")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(E_h, color="#f59e0b", linewidth=0.9)
    axes[1].set_title("Global Sheaf Dirichlet Frustration Energy E_F(t)")
    axes[1].grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / f"{tag}_report.png", dpi=130)
    plt.close(fig)
    print(f"[DONE] Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()

