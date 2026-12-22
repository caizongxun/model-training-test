"""
Framework 8: Ordinal Partition Transition Network (OPTN) & Out-Entropy Gating
Maps price & order-flow segments into scale-invariant Bandt-Pompe permutation motifs,
builds an exponentially weighted directed transition graph, and fires strictly when
the current motif vertex sits on a low-out-entropy deterministic transition highway.
"""
import argparse
import itertools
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
    net_5 = gross - (fee_bps_one_way * 1e-4) * turnover
    net_2 = gross - (2.0 * 1e-4) * turnover

    active_mask = pos != 0.0
    n_active = int(np.sum(active_mask))
    active_ratio = float(n_active / len(idx)) if len(idx) > 0 else 0.0
    active_dir_acc = (
        float(np.mean(pos[active_mask] == np.sign(r_h[active_mask])))
        if n_active > 0
        else 0.0
    )
    avg_gross_bps = float(np.mean(gross[active_mask]) * 1e4) if n_active > 0 else 0.0
    avg_net_bps = float(np.sum(net_5) / max(n_active, 1) * 1e4) if n_active > 0 else 0.0
    avg_net2_bps = float(np.sum(net_2) / max(n_active, 1) * 1e4) if n_active > 0 else 0.0

    std_net = float(np.std(net_5))
    sharpe_bar = (float(np.mean(net_5)) / std_net) if std_net > 1e-12 else 0.0
    return {
        "n_bars": int(len(p)),
        "n_periods": int(len(idx)),
        "n_active": n_active,
        "active_ratio": round(active_ratio, 4),
        "pearson_ic": round(pearson, 5),
        "spearman_ic": round(spearman, 5),
        "active_dir_acc": round(active_dir_acc, 5),
        "avg_gross_bps_per_active": round(avg_gross_bps, 3),
        "avg_net_bps_5": round(avg_net_bps, 3),
        "avg_net_bps_2": round(avg_net2_bps, 3),
        "gross_cum_log_ret": round(float(np.sum(gross)), 5),
        "net_cum_log_ret": round(float(np.sum(net_5)), 5),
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



class OrdinalTransitionGraphEngine:
    """
    Joint ordinal state = (price_perm_m4 in 0..23) x (flow_sign_bin in 0..2) => 72 vertices.
    Maintains exponentially decayed transition matrix T[u, v] and expected return R[u].
    Predicts using local vertex out-entropy gating: only trusts vertices with low
    transition uncertainty (deterministic graph highways).
    """

    def __init__(self, order: int = 4, decay: float = 0.9992, min_visits: float = 12.0) -> None:
        self.m = order
        self.decay = decay
        self.min_visits = min_visits
        perms = list(itertools.permutations(range(order)))
        self.perm_to_id = {p: i for i, p in enumerate(perms)}
        self.n_perm = len(perms)
        self.n_flow_bins = 3
        self.n_states = self.n_perm * self.n_flow_bins

        self.T = np.zeros((self.n_states, self.n_states), dtype=np.float64)
        self.visits = np.zeros(self.n_states, dtype=np.float64)
        self.ret_sum = np.zeros(self.n_states, dtype=np.float64)
        self.ret_sq_sum = np.zeros(self.n_states, dtype=np.float64)

        self.price_buf = deque(maxlen=order)
        self.prev_state = None

    def encode_state(self, price_val: float, flow_val: float) -> int:
        self.price_buf.append(price_val)
        if len(self.price_buf) < self.m:
            return -1
        arr = np.array(self.price_buf, dtype=np.float64)
        # Tie-breaking tiny deterministic epsilon preserves strict permutation uniqueness
        perm = tuple(np.argsort(arr + np.arange(self.m) * 1e-12))
        pid = self.perm_to_id[perm]
        if flow_val < -0.25:
            fbin = 0
        elif flow_val > 0.25:
            fbin = 2
        else:
            fbin = 1
        return pid * self.n_flow_bins + fbin

    def vertex_out_entropy(self, u: int) -> float:
        row = self.T[u]
        s = float(np.sum(row))
        if s < self.min_visits:
            return 1.0
        p = row[row > 1e-12] / s
        h = float(-np.sum(p * np.log(p)))
        return h / float(np.log(self.n_states))

    def predict(self, state_u: int) -> tuple:
        if state_u < 0 or self.visits[state_u] < self.min_visits:
            return 0.0, 1.0
        mean_r = float(self.ret_sum[state_u] / self.visits[state_u])
        var_r = max(1e-10, float(self.ret_sq_sum[state_u] / self.visits[state_u]) - mean_r ** 2)
        t_stat = mean_r / (np.sqrt(var_r) / np.sqrt(self.visits[state_u]) + 1e-9)
        h_out = self.vertex_out_entropy(state_u)
        # Certainty weight: higher when vertex transition entropy is lower
        certainty = max(0.0, 1.0 - h_out)
        # Output signal combines empirical t-stat and graph transition certainty
        sig = float(np.tanh(t_stat / 3.0) * (certainty ** 2))
        return sig, h_out

    def update(self, state_prev: int, state_cur: int, realized_ret: float) -> None:
        self.T *= self.decay
        self.visits *= self.decay
        self.ret_sum *= self.decay
        self.ret_sq_sum *= self.decay

        if state_prev >= 0 and state_cur >= 0:
            self.T[state_prev, state_cur] += 1.0
        if state_prev >= 0:
            self.visits[state_prev] += 1.0
            self.ret_sum[state_prev] += realized_ret
            self.ret_sq_sum[state_prev] += realized_ret ** 2


def make_synthetic_ordinal_data(n_bars: int = 8000, seed: int = 81):
    """Scale-drifting price with deterministic ordinal motif transitions (invariant to 10x price drift)."""
    rng = np.random.default_rng(seed)
    # Price drifts exponentially from 100 to 1000+ to prove scale invariance
    log_p = np.zeros(n_bars, dtype=np.float64)
    flow = rng.normal(0.0, 0.5, size=n_bars)
    for t in range(1, n_bars):
        # Deterministic ordinal rule: if last 4 bars strictly rising & flow > 0.3 -> sharp pullback;
        # if strictly falling & flow < -0.3 -> sharp bounce
        step = rng.normal(0.0003, 0.0025)
        if t >= 4:
            seg = log_p[t - 4 : t]
            if seg[0] < seg[1] < seg[2] < seg[3] and flow[t - 1] > 0.25:
                step = -0.0075 + rng.normal(0.0, 0.0015)
            elif seg[0] > seg[1] > seg[2] > seg[3] and flow[t - 1] < -0.25:
                step = 0.0075 + rng.normal(0.0, 0.0015)
        log_p[t] = log_p[t - 1] + step
    price = 100.0 * np.exp(log_p)
    ret_next = np.zeros(n_bars, dtype=np.float64)
    ret_next[:-1] = np.diff(log_p)
    return price, np.clip(flow, -1.0, 1.0), ret_next, np.arange(n_bars)


def main() -> None:
    parser = argparse.ArgumentParser(description="Framework 8: Ordinal Partition Transition Network")
    parser.add_argument("--mode", choices=["synthetic", "market"], default="market")
    parser.add_argument(
        "--data-path",
        type=str,
        default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um/BTCUSDT_1h.parquet",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/wave2_frameworks",
    )
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=2000)
    parser.add_argument("--max-bars", type=int, default=30000)
    parser.add_argument("--fee-bps", type=float, default=5.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "synthetic":
        price, flow, ret_next, ts = make_synthetic_ordinal_data()
        horizon = 1
        fee_bps = 5.0
        warmup = 1500
        tag = "optn_synthetic"
    else:
        df = pd.read_parquet(args.data_path)
        close = df["close"].astype("float64")
        vol = df["volume"].astype("float64")
        if "taker_buy_base" in df.columns:
            imb = ((2.0 * df["taker_buy_base"].astype("float64") / (vol + 1e-12)) - 1.0).rolling(4).mean()
        else:
            imb = ((close - df["open"].astype("float64")) / (df["high"] - df["low"]).clip(lower=1e-12)).rolling(4).mean()
        ret_n = np.log(close.shift(-args.horizon) / close)
        valid = close.notna() & imb.notna() & ret_n.notna()
        price = close.loc[valid].to_numpy(dtype=np.float64)
        flow = imb.loc[valid].clip(-1.0, 1.0).to_numpy(dtype=np.float64)
        ret_next = ret_n.loc[valid].to_numpy(dtype=np.float64)
        ts = df.loc[valid, "open_time"].to_numpy()
        if args.max_bars > 0 and len(price) > args.max_bars:
            price, flow, ret_next, ts = price[-args.max_bars :], flow[-args.max_bars :], ret_next[-args.max_bars :], ts[-args.max_bars :]
        horizon = args.horizon
        fee_bps = args.fee_bps
        warmup = min(args.warmup, len(price) // 3)
        tag = f"optn_{Path(args.data_path).stem}_h{horizon}"

    engine = OrdinalTransitionGraphEngine(order=4)
    preds = np.full(len(price), np.nan, dtype=np.float64)
    entropies = np.full(len(price), np.nan, dtype=np.float64)
    pending = deque()

    for t in range(len(price)):
        s_cur = engine.encode_state(price[t], flow[t])
        if len(pending) >= horizon:
            s_past, r_past = pending.popleft()
            if t % horizon == 0:
                engine.update(s_past, s_cur, r_past)
        sig, h_out = engine.predict(s_cur)
        preds[t] = sig
        entropies[t] = h_out
        pending.append((s_cur, ret_next[t]))

    oos = slice(warmup, None)
    summary = {
        "framework": "Ordinal_Partition_Transition_Network",
        "mode": args.mode,
        "tag": tag,
        "horizon": horizon,
        "fee_bps_one_way": fee_bps,
        "quantiles": {},
    }

    print(f"=== {tag} (Ordinal Partition Transition Network) ===")
    finite_abs = np.abs(preds[oos][np.isfinite(preds[oos])])
    for q in [0.0, 0.70, 0.85, 0.92]:
        th = float(np.quantile(finite_abs, q)) if q > 0 else 0.0
        m = eval_active_metrics(preds[oos], ret_next[oos], fee_bps_one_way=fee_bps, horizon=horizon, thresh=th)
        summary["quantiles"][f"q{q:.2f}"] = {"thresh": round(th, 6), **m}
        print(f"  [q={q:.2f} th={th:.5f}] {m}")

    (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_table(
        pd.DataFrame({"timestamp": ts[oos], "ret_next": ret_next[oos], "pred": preds[oos], "out_entropy": entropies[oos]}),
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
        ax.plot(np.cumsum(net), label=f"OPTN q={q:.2f}", color=col)
    ax.set_title(f"{tag} | OOS Cumulative Net Log Return (fee={fee_bps} bps)")
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / f"{tag}_report.png", dpi=130)
    plt.close(fig)
    print(f"[DONE] Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()
