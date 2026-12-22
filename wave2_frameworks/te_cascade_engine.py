"""
Framework 10: Directed Transfer Entropy & Multi-Asset Information Cascade Engine
Inspired by the empirical discovery that cross-asset topological shocks in crypto
often propagate as leader-follower cascades rather than reverting. Computes rolling
pairwise Schreiber Transfer Entropy T(i -> j) across BTC/ETH/SOL/BNB/XRP without
neural weights, identifies the live causal leader, and propagates signed surprise
along high-asymmetry directed edges.
"""
import argparse
import json
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def discrete_transfer_entropy(x_src: np.ndarray, y_dst: np.ndarray, lag: int = 1, n_bins: int = 3) -> float:
    """
    Fast quantile-binned Schreiber Transfer Entropy T(X -> Y) in nats:
    T = H(Y_{t+lag} | Y_t) - H(Y_{t+lag} | Y_t, X_t)
    """
    n = len(x_src) - lag
    if n < 80:
        return 0.0
    # Quantile discretization strictly inside the historical window
    qx = np.quantile(x_src[:n], np.linspace(0, 1, n_bins + 1)[1:-1])
    qy = np.quantile(y_dst[:n], np.linspace(0, 1, n_bins + 1)[1:-1])
    bx = np.digitize(x_src[:n], qx)
    by = np.digitize(y_dst[:n], qy)
    by_next = np.digitize(y_dst[lag:], qy)

    # Joint counts with tiny Laplace smoothing
    c_y_yn = np.full((n_bins, n_bins), 1e-6, dtype=np.float64)
    c_x_y_yn = np.full((n_bins, n_bins, n_bins), 1e-6, dtype=np.float64)
    for k in range(n):
        c_y_yn[by[k], by_next[k]] += 1.0
        c_x_y_yn[bx[k], by[k], by_next[k]] += 1.0

    p_y_yn = c_y_yn / np.sum(c_y_yn)
    p_y = np.sum(p_y_yn, axis=1, keepdims=True)
    h_yn_given_y = -float(np.sum(p_y_yn * np.log(p_y_yn / p_y)))

    p_xy_yn = c_x_y_yn / np.sum(c_x_y_yn)
    p_xy = np.sum(p_xy_yn, axis=2, keepdims=True)
    h_yn_given_xy = -float(np.sum(p_xy_yn * np.log(p_xy_yn / p_xy)))
    return max(0.0, h_yn_given_y - h_yn_given_xy)


class TransferEntropyCascadeEngine:
    def __init__(self, n_nodes: int, lag: int = 1) -> None:
        self.N = n_nodes
        self.lag = lag
        self.te_mat = np.zeros((n_nodes, n_nodes), dtype=np.float64)
        self.sign_mat = np.zeros((n_nodes, n_nodes), dtype=np.float64)

    def fit_window(self, R_hist: np.ndarray) -> None:
        """R_hist: shape (W, N) strictly past bar returns."""
        N = self.N
        te = np.zeros((N, N), dtype=np.float64)
        sgn = np.zeros((N, N), dtype=np.float64)
        lag = self.lag
        for i in range(N):
            xi = R_hist[:-lag, i]
            for j in range(N):
                if i == j:
                    continue
                te[i, j] = discrete_transfer_entropy(R_hist[:, i], R_hist[:, j], lag=lag, n_bins=3)
                # Empirical lag-correlation sign determines positive spillover vs negative substitution
                yj = R_hist[lag:, j]
                c = float(np.corrcoef(xi, yj)[0, 1]) if (np.std(xi) > 1e-12 and np.std(yj) > 1e-12) else 0.0
                sgn[i, j] = np.sign(c) if abs(c) > 0.02 else 0.0
        self.te_mat = te
        self.sign_mat = sgn

    def step_cascade(self, z_now: np.ndarray) -> tuple:
        """
        z_now: shape (N,) current standardized surprise of each coin.
        Propagates net directed TE asymmetry max(0, TE[i->j] - TE[j->i]) * sign[i->j] * z_i.
        Returns (global_causal_asymmetry, per_node_directional_forecast, per_node_neutral_forecast).
        """
        net_te = np.maximum(0.0, self.te_mat - self.te_mat.T)
        W_dir = net_te * self.sign_mat
        # Incoming causal pressure on each target coin j from its leaders i
        dir_sig = z_now @ W_dir
        neutral_sig = dir_sig - np.mean(dir_sig)
        asym_score = float(np.sum(np.abs(dir_sig)))
        return asym_score, dir_sig, neutral_sig


def load_multi_asset_returns(data_dir: Path, symbols: List[str], interval: str, horizon: int, vol_win: int = 96):
    dfs = []
    for sym in symbols:
        p = data_dir / f"{sym}_{interval}.parquet"
        if not p.exists():
            raise FileNotFoundError(f"Missing parquet file: {p}")
        df = pd.read_parquet(p)
        close = df["close"].astype("float64")
        lr = np.log(close / close.shift(1))
        std = lr.rolling(vol_win, min_periods=20).std().clip(lower=1e-8)
        sub = pd.DataFrame(
            {
                "open_time": df["open_time"],
                f"{sym}_r1": lr,
                f"{sym}_z": np.tanh(lr.rolling(2).sum() / (2.5 * std)),
                f"{sym}_fwd": np.log(close.shift(-horizon) / close),
            }
        )
        dfs.append(sub)

    m = dfs[0]
    for sub in dfs[1:]:
        m = m.merge(sub, on="open_time", how="inner")
    m = m.dropna().sort_values("open_time").reset_index(drop=True)

    N = len(symbols)
    T = len(m)
    R1 = np.column_stack([m[f"{s}_r1"].to_numpy() for s in symbols])
    Z = np.column_stack([m[f"{s}_z"].to_numpy() for s in symbols])
    Rfwd = np.column_stack([m[f"{s}_fwd"].to_numpy() for s in symbols])
    return R1, Z, Rfwd, m["open_time"].to_numpy()


def make_synthetic_cascade_data(n_bars: int = 4000, n_nodes: int = 5, seed: int = 101):
    """Coin 0 leads Coins 1..4 with 1-bar causal delay; leadership switches mid-sample to Coin 2."""
    rng = np.random.default_rng(seed)
    R1 = rng.normal(0.0, 0.0025, size=(n_bars, n_nodes))
    for t in range(1, n_bars):
        leader = 0 if t < n_bars // 2 else 2
        shock = rng.normal(0.0, 0.0065) if rng.random() < 0.25 else rng.normal(0.0, 0.0020)
        R1[t, leader] = shock
        for j in range(n_nodes):
            if j != leader:
                # Laggards absorb leader's previous bar shock with heterogeneous beta
                beta = 0.75 if (j % 2 == 0) else 0.45
                R1[t, j] = beta * R1[t - 1, leader] + rng.normal(0.0, 0.0018)
    Z = np.tanh(R1 / 0.005)
    Rfwd = np.vstack([R1[1:], np.zeros((1, n_nodes))])
    return R1, Z, Rfwd, np.arange(n_bars)


def eval_cascade_portfolio(
    signals: np.ndarray,
    asym: np.ndarray,
    R_next: np.ndarray,
    horizon: int,
    fee_bps_one_way: float,
    asym_q: float,
    market_neutral: bool = False,
) -> dict:
    idx = np.arange(0, len(signals), horizon)
    S_h = signals[idx]
    A_h = asym[idx]
    R_h = R_next[idx]

    a_th = float(np.quantile(A_h, asym_q)) if asym_q > 0 else -1.0
    weights = np.zeros_like(S_h)
    for k in range(len(idx)):
        if A_h[k] >= a_th:
            s = S_h[k] - np.mean(S_h[k]) if market_neutral else S_h[k]
            l1 = np.sum(np.abs(s))
            if l1 > 1e-12:
                weights[k] = s / l1

    turnover = np.sum(np.abs(np.diff(weights, axis=0, prepend=0.0)), axis=1)
    gross = np.sum(weights * R_h, axis=1)
    net_5 = gross - (fee_bps_one_way * 1e-4) * turnover
    net_2 = gross - (2.0 * 1e-4) * turnover

    active = np.sum(np.abs(weights), axis=1) > 1e-9
    n_active = int(np.sum(active))
    std_net = float(np.std(net_5))
    sharpe = (float(np.mean(net_5)) / std_net) if std_net > 1e-12 else 0.0
    return {
        "asym_q": asym_q,
        "neutral": market_neutral,
        "n_periods": int(len(idx)),
        "n_active": n_active,
        "avg_gross_bps_per_active": round(float(np.mean(gross[active]) * 1e4) if n_active > 0 else 0.0, 3),
        "avg_net_bps_5": round(float(np.sum(net_5) / max(n_active, 1) * 1e4) if n_active > 0 else 0.0, 3),
        "avg_net_bps_2": round(float(np.sum(net_2) / max(n_active, 1) * 1e4) if n_active > 0 else 0.0, 3),
        "gross_cum_log_ret": round(float(np.sum(gross)), 5),
        "net_cum_log_ret": round(float(np.sum(net_5)), 5),
        "avg_turnover": round(float(np.mean(turnover)), 4),
        "per_period_sharpe": round(sharpe, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Framework 10: Transfer Entropy Cascade Engine")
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
        default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/wave2_frameworks",
    )
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1200)
    parser.add_argument("--retrain-every", type=int, default=200)
    parser.add_argument("--train-window", type=int, default=1000)
    parser.add_argument("--max-bars", type=int, default=20000)
    parser.add_argument("--fee-bps", type=float, default=5.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "synthetic":
        R1, Z, Rfwd, ts = make_synthetic_cascade_data()
        horizon = 1
        fee_bps = 5.0
        warmup = 600
        tag = "te_cascade_synthetic"
    else:
        R1, Z, Rfwd, ts = load_multi_asset_returns(Path(args.data_dir), args.symbols, args.interval, args.horizon)
        if args.max_bars > 0 and len(R1) > args.max_bars:
            R1, Z, Rfwd, ts = R1[-args.max_bars :], Z[-args.max_bars :], Rfwd[-args.max_bars :], ts[-args.max_bars :]
        horizon = args.horizon
        fee_bps = args.fee_bps
        warmup = min(args.warmup, len(R1) // 3)
        tag = f"te_cascade_{args.interval}_h{horizon}"

    T, N = R1.shape
    engine = TransferEntropyCascadeEngine(n_nodes=N, lag=1)
    asym = np.zeros(T, dtype=np.float64)
    dir_sigs = np.zeros((T, N), dtype=np.float64)
    neu_sigs = np.zeros((T, N), dtype=np.float64)

    for t in range(warmup, T):
        if (t - warmup) % args.retrain_every == 0:
            end_tr = t - horizon
            start_tr = max(0, end_tr - args.train_window)
            engine.fit_window(R1[start_tr:end_tr])
        a_val, d_sig, n_sig = engine.step_cascade(Z[t])
        asym[t] = a_val
        dir_sigs[t] = d_sig
        neu_sigs[t] = n_sig

    oos = slice(warmup, None)
    summary = {
        "framework": "Directed_Transfer_Entropy_Cascade",
        "mode": args.mode,
        "tag": tag,
        "horizon": horizon,
        "fee_bps_one_way": fee_bps,
        "directional": {},
        "market_neutral": {},
    }

    print(f"=== {tag} (Directed Transfer Entropy Cascade) ===")
    for aq in [0.0, 0.70, 0.85, 0.92]:
        m_dir = eval_cascade_portfolio(dir_sigs[oos], asym[oos], Rfwd[oos], horizon, fee_bps, aq, market_neutral=False)
        m_neu = eval_cascade_portfolio(neu_sigs[oos], asym[oos], Rfwd[oos], horizon, fee_bps, aq, market_neutral=True)
        summary["directional"][f"q{aq:.2f}"] = m_dir
        summary["market_neutral"][f"q{aq:.2f}"] = m_neu
        print(f"  [DIR q={aq:.2f}] {m_dir}")
        print(f"  [NEU q={aq:.2f}] {m_neu}")

    (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    idx = np.arange(0, len(dir_sigs[oos]), horizon)
    S_h, A_h, R_h = dir_sigs[oos][idx], asym[oos][idx], Rfwd[oos][idx]
    for aq, col in [(0.0, "#94a3b8"), (0.85, "#f59e0b"), (0.92, "#38bdf8")]:
        ath = float(np.quantile(A_h, aq)) if aq > 0 else -1.0
        w = np.zeros_like(S_h)
        for k in range(len(idx)):
            if A_h[k] >= ath:
                l1 = np.sum(np.abs(S_h[k]))
                if l1 > 1e-12:
                    w[k] = S_h[k] / l1
        turn = np.sum(np.abs(np.diff(w, axis=0, prepend=0.0)), axis=1)
        net = np.sum(w * R_h, axis=1) - (fee_bps * 1e-4) * turn
        axes[0].plot(np.cumsum(net), label=f"TE-Dir q={aq:.2f}", color=col)
    axes[0].set_title(f"{tag} | OOS Directional Cascade Net Return")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    net_te = engine.te_mat - engine.te_mat.T
    im = axes[1].imshow(net_te, cmap="coolwarm", vmin=-np.max(np.abs(net_te) + 1e-6), vmax=np.max(np.abs(net_te) + 1e-6))
    labels = args.symbols if args.mode == "market" else [f"N{i}" for i in range(N)]
    axes[1].set_xticks(range(N))
    axes[1].set_yticks(range(N))
    axes[1].set_xticklabels(labels, rotation=35)
    axes[1].set_yticklabels(labels)
    axes[1].set_title("Final Net Directed Transfer Entropy (Row -> Col)")
    plt.colorbar(im, ax=axes[1], fraction=0.046)
    plt.tight_layout()
    plt.savefig(out_dir / f"{tag}_report.png", dpi=130)
    plt.close(fig)
    print(f"[DONE] Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()
