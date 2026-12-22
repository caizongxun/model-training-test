"""
Framework 9: Optimal Transport / 1D Wasserstein Quantile Deformation Engine
Treats disjoint sliding windows of returns and order-flow as empirical probability
measures, computes exact Monge quantile-to-quantile transport displacement fields
between past and current distributions, and matches them against Wasserstein
Barycenters of historical pre-surge vs pre-crash distributional deformations.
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


class WassersteinTransportEngine:
    """
    Computes exact 1D Monge optimal transport velocity field v_q = Q_cur(q) - Q_prev(q)
    across K=11 quantiles on return distribution and order-flow distribution.
    Also encodes the current centered quantile shape (pure skewness/tail geometry)
    and matches against Up / Down Wasserstein Barycenters via L2 quantile metric.
    """

    def __init__(
        self,
        win_len: int = 24,
        shift_len: int = 24,
        n_quantiles: int = 11,
        forget: float = 0.992,
        deadzone_bps: float = 20.0,
    ) -> None:
        self.W = win_len
        self.S = shift_len
        self.q_grid = np.linspace(0.05, 0.95, n_quantiles)
        self.K = n_quantiles
        self.forget = forget
        self.deadzone = deadzone_bps * 1e-4

        # Vector: current normalized quantile shape (r, f) + Monge transport velocity (r, f) + tail invariants
        self.dim = 4 * self.K + 4
        self.bary_up = np.zeros(self.dim, dtype=np.float64)
        self.bary_dn = np.zeros(self.dim, dtype=np.float64)
        self.w_up = 0.0
        self.w_dn = 0.0

    def compute_transport_vector(self, r_cur: np.ndarray, r_prev: np.ndarray, f_cur: np.ndarray, f_prev: np.ndarray) -> tuple:
        qr_c = np.quantile(r_cur, self.q_grid)
        qr_p = np.quantile(r_prev, self.q_grid)
        qf_c = np.quantile(f_cur, self.q_grid)
        qf_p = np.quantile(f_prev, self.q_grid)

        scale_r = max(1e-6, float(np.std(np.concatenate([r_cur, r_prev]))))
        # Pure distributional shape (mean-centered) + exact Monge transport map
        shape_r = (qr_c - np.mean(r_cur)) / scale_r
        shape_f = qf_c - np.mean(f_cur)
        vr = (qr_c - qr_p) / scale_r
        vf = qf_c - qf_p

        w2_r = float(np.sqrt(np.mean(vr ** 2)))
        w2_f = float(np.sqrt(np.mean(vf ** 2)))
        tail_asym_r = float(np.mean(shape_r[-3:]) + np.mean(shape_r[:3]))
        tail_asym_f = float(np.mean(shape_f[-3:]) + np.mean(shape_f[:3]))

        vec = np.concatenate([shape_r, shape_f, vr, vf, [w2_r, w2_f, tail_asym_r, tail_asym_f]])
        return vec, w2_r + w2_f

    def predict(self, vec: np.ndarray) -> float:
        if self.w_up < 5.0 or self.w_dn < 5.0:
            return 0.0
        bu = self.bary_up / self.w_up
        bd = self.bary_dn / self.w_dn
        d_up = float(np.sqrt(np.mean((vec - bu) ** 2)))
        d_dn = float(np.sqrt(np.mean((vec - bd) ** 2)))
        return (d_dn - d_up) / (d_dn + d_up + 1e-8)

    def update(self, vec_past: np.ndarray, realized_ret: float) -> None:
        if abs(realized_ret) < self.deadzone:
            return
        w = float(np.clip(abs(realized_ret) / self.deadzone, 1.0, 3.0))
        if realized_ret > 0.0:
            self.bary_up = self.forget * self.bary_up + w * vec_past
            self.w_up = self.forget * self.w_up + w
        else:
            self.bary_dn = self.forget * self.bary_dn + w * vec_past
            self.w_dn = self.forget * self.w_dn + w


def make_synthetic_transport_data(n_bars: int = 5000, seed: int = 91):
    """
    Zero-mean distributional skew/tail-stretch regimes:
    Mean of r1 and flow stays ~0, so linear momentum fails, while right-tail vs
    left-tail Wasserstein deformation predicts the subsequent breakout direction.
    """
    rng = np.random.default_rng(seed)
    r1 = np.zeros(n_bars, dtype=np.float64)
    flow = np.zeros(n_bars, dtype=np.float64)
    ret_next = np.zeros(n_bars, dtype=np.float64)

    reg_len = 40
    for s in range(0, n_bars, reg_len):
        e = min(n_bars, s + reg_len)
        m = e - s
        mode = rng.choice([0, 1, 2], p=[0.40, 0.30, 0.30])
        if mode == 0:
            r1[s:e] = rng.normal(0.0, 0.0020, size=m)
            flow[s:e] = np.clip(rng.normal(0.0, 0.35, size=m), -1.0, 1.0)
            ret_next[s:e] = rng.normal(0.0, 0.0015, size=m)
        elif mode == 1:
            # Right-skewed zero-mean exponential (stealth accumulation)
            r1[s:e] = rng.exponential(0.0022, size=m) - 0.0022
            flow[s:e] = np.clip(rng.exponential(0.40, size=m) - 0.40, -1.0, 1.0)
            ret_next[s:e] = 0.0045 + rng.normal(0.0, 0.0018, size=m)
        else:
            # Left-skewed zero-mean exponential (stealth distribution)
            r1[s:e] = -(rng.exponential(0.0022, size=m) - 0.0022)
            flow[s:e] = np.clip(-(rng.exponential(0.40, size=m) - 0.40), -1.0, 1.0)
            ret_next[s:e] = -0.0045 + rng.normal(0.0, 0.0018, size=m)
    return r1, flow, ret_next, np.arange(n_bars)


def main() -> None:
    parser = argparse.ArgumentParser(description="Framework 9: Wasserstein Optimal Transport Engine")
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
    parser.add_argument("--win-len", type=int, default=24)
    parser.add_argument("--shift-len", type=int, default=24)
    parser.add_argument("--warmup", type=int, default=1500)
    parser.add_argument("--deadzone-bps", type=float, default=25.0)
    parser.add_argument("--max-bars", type=int, default=20000)
    parser.add_argument("--fee-bps", type=float, default=5.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "synthetic":
        r1, flow, ret_next, ts = make_synthetic_transport_data()
        horizon = 1
        fee_bps = 5.0
        warmup = 1000
        deadzone = 30.0
        tag = "wasserstein_synthetic"
    else:
        df = pd.read_parquet(args.data_path)
        close = df["close"].astype("float64")
        vol = df["volume"].astype("float64")
        lr = np.log(close / close.shift(1))
        if "taker_buy_base" in df.columns:
            imb = (2.0 * df["taker_buy_base"].astype("float64") / (vol + 1e-12)) - 1.0
        else:
            imb = (close - df["open"].astype("float64")) / (df["high"] - df["low"]).clip(lower=1e-12)
        rn = np.log(close.shift(-args.horizon) / close)
        valid = lr.notna() & imb.notna() & rn.notna()
        r1 = lr.loc[valid].to_numpy(dtype=np.float64)
        flow = imb.loc[valid].clip(-1.0, 1.0).to_numpy(dtype=np.float64)
        ret_next = rn.loc[valid].to_numpy(dtype=np.float64)
        ts = df.loc[valid, "open_time"].to_numpy()
        if args.max_bars > 0 and len(r1) > args.max_bars:
            r1, flow, ret_next, ts = r1[-args.max_bars :], flow[-args.max_bars :], ret_next[-args.max_bars :], ts[-args.max_bars :]
        horizon = args.horizon
        fee_bps = args.fee_bps
        warmup = min(args.warmup, len(r1) // 3)
        deadzone = args.deadzone_bps
        tag = f"wasserstein_{Path(args.data_path).stem}_h{horizon}"

    engine = WassersteinTransportEngine(
        win_len=args.win_len,
        shift_len=args.shift_len,
        deadzone_bps=deadzone,
    )
    preds = np.full(len(r1), np.nan, dtype=np.float64)
    w2_energy = np.full(len(r1), np.nan, dtype=np.float64)
    pending = deque()
    min_t = args.win_len + args.shift_len

    for t in range(min_t, len(r1)):
        if len(pending) >= horizon:
            v_past, r_past = pending.popleft()
            if t % horizon == 0:
                engine.update(v_past, r_past)

        if t % horizon == 0:
            rc = r1[t - args.win_len : t]
            rp = r1[t - args.win_len - args.shift_len : t - args.shift_len]
            fc = flow[t - args.win_len : t]
            fp = flow[t - args.win_len - args.shift_len : t - args.shift_len]
            vec, en = engine.compute_transport_vector(rc, rp, fc, fp)
            preds[t] = engine.predict(vec)
            w2_energy[t] = en
        else:
            vec = pending[-1][0] if pending else np.zeros(engine.dim)
            preds[t] = preds[t - 1] if t > min_t else 0.0
            w2_energy[t] = w2_energy[t - 1] if t > min_t else 0.0
        pending.append((vec, ret_next[t]))

    oos = slice(warmup, None)
    summary = {
        "framework": "Wasserstein_Optimal_Transport_Flow",
        "mode": args.mode,
        "tag": tag,
        "win_len": args.win_len,
        "shift_len": args.shift_len,
        "horizon": horizon,
        "fee_bps_one_way": fee_bps,
        "quantiles": {},
    }

    print(f"=== {tag} (Wasserstein Optimal Transport Flow) ===")
    finite_abs = np.abs(preds[oos][np.isfinite(preds[oos])])
    for q in [0.0, 0.70, 0.85, 0.92]:
        th = float(np.quantile(finite_abs, q)) if q > 0 else 0.0
        m = eval_active_metrics(preds[oos], ret_next[oos], fee_bps_one_way=fee_bps, horizon=horizon, thresh=th)
        summary["quantiles"][f"q{q:.2f}"] = {"thresh": round(th, 6), **m}
        print(f"  [q={q:.2f} th={th:.5f}] {m}")

    (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_table(
        pd.DataFrame({"timestamp": ts[oos], "ret_next": ret_next[oos], "pred": preds[oos], "w2_energy": w2_energy[oos]}),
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
        ax.plot(np.cumsum(net), label=f"OT q={q:.2f}", color=col)
    ax.set_title(f"{tag} | OOS Cumulative Net Log Return (fee={fee_bps} bps)")
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / f"{tag}_report.png", dpi=130)
    plt.close(fig)
    print(f"[DONE] Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()
