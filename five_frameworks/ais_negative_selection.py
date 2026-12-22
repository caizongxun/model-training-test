"""
Framework 1: Artificial Immune System (Negative Selection + Clonal Selection)
Standalone non-backpropagation anomaly sniper for financial time series.
Learns what constitutes pure noise ("Self") and eliminates detectors matching it;
surviving detectors ("Non-Self") remain silent during noise regimes and fire only
on structured deviations exceeding transaction friction.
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


class NegativeSelectionImmuneEngine:
    def __init__(
        self,
        n_candidates: int = 2500,
        max_antibodies: int = 250,
        self_radius_q: float = 0.22,
        self_ret_quantile: float = 0.70,
        min_support: int = 8,
        min_purity: float = 0.56,
        seed: int = 42,
    ) -> None:
        self.n_candidates = n_candidates
        self.max_antibodies = max_antibodies
        self.self_radius_q = self_radius_q
        self.self_ret_quantile = self_ret_quantile
        self.min_support = min_support
        self.min_purity = min_purity
        self.rng = np.random.default_rng(seed)
        self.centers = np.empty((0, 1))
        self.radii = np.empty((0,))
        self.polarity = np.empty((0,))
        self.strength = np.empty((0,))

    def fit_window(self, X_hist: np.ndarray, r_hist: np.ndarray) -> None:
        n, d = X_hist.shape
        if n < 300:
            self.centers = np.empty((0, d))
            return

        abs_r = np.abs(r_hist)
        noise_cut = float(np.quantile(abs_r, self.self_ret_quantile))
        self_mask = abs_r <= noise_cut
        non_self_mask = ~self_mask

        X_self = X_hist[self_mask]
        X_ns = X_hist[non_self_mask]
        r_ns = r_hist[non_self_mask]
        if len(X_self) < 100 or len(X_ns) < 50:
            self.centers = np.empty((0, d))
            return

        max_self = min(len(X_self), 1200)
        s_idx = self.rng.choice(len(X_self), size=max_self, replace=False)
        X_self_sub = X_self[s_idx]

        p1 = self.rng.integers(0, max_self, size=1000)
        p2 = self.rng.integers(0, max_self, size=1000)
        pair_dists = np.linalg.norm(X_self_sub[p1] - X_self_sub[p2], axis=1)
        pos_dists = pair_dists[pair_dists > 1e-9]
        r_self = float(np.quantile(pos_dists, self.self_radius_q)) if len(pos_dists) > 0 else 0.25

        n_mut = self.n_candidates // 2
        n_rand = self.n_candidates - n_mut
        seed_idx = self.rng.integers(0, len(X_ns), size=n_mut)
        cand_mut = np.clip(X_ns[seed_idx] + self.rng.normal(0.0, 0.12, size=(n_mut, d)), -1.0, 1.0)
        cand_rand = self.rng.uniform(-1.0, 1.0, size=(n_rand, d))
        cands = np.vstack([cand_mut, cand_rand])

        min_self_d = np.empty(len(cands), dtype=np.float64)
        bs = 256
        for i in range(0, len(cands), bs):
            block = cands[i : i + bs]
            dists = np.linalg.norm(block[:, None, :] - X_self_sub[None, :, :], axis=2)
            min_self_d[i : i + bs] = np.min(dists, axis=1)

        surv_mask = min_self_d > r_self
        survivors = cands[surv_mask]
        surv_radii = min_self_d[surv_mask] * 0.92
        if len(survivors) == 0:
            self.centers = np.empty((0, d))
            return

        kept_c, kept_r, kept_pol, kept_str = [], [], [], []
        for i in range(0, len(survivors), bs):
            block = survivors[i : i + bs]
            rad_b = surv_radii[i : i + bs]
            dists_ns = np.linalg.norm(block[:, None, :] - X_ns[None, :, :], axis=2)
            for j in range(len(block)):
                hit = dists_ns[j] <= rad_b[j]
                cnt = int(np.sum(hit))
                if cnt < self.min_support:
                    continue
                hit_r = r_ns[hit]
                pos_frac = float(np.mean(hit_r > 0.0))
                purity = max(pos_frac, 1.0 - pos_frac)
                if purity >= self.min_purity:
                    pol = 1.0 if pos_frac >= 0.5 else -1.0
                    mean_edge = abs(float(np.mean(hit_r))) * 1e4
                    score = (purity - 0.5) * np.sqrt(cnt) * (1.0 + 0.05 * mean_edge)
                    kept_c.append(block[j])
                    kept_r.append(rad_b[j])
                    kept_pol.append(pol)
                    kept_str.append(score)

        if not kept_c:
            self.centers = np.empty((0, d))
            return

        order = np.argsort(kept_str)[::-1][: self.max_antibodies]
        self.centers = np.array(kept_c, dtype=np.float64)[order]
        self.radii = np.array(kept_r, dtype=np.float64)[order]
        self.polarity = np.array(kept_pol, dtype=np.float64)[order]
        self.strength = np.array(kept_str, dtype=np.float64)[order]

    def predict_one(self, x: np.ndarray) -> float:
        if len(self.centers) == 0:
            return 0.0
        dists = np.linalg.norm(self.centers - x[None, :], axis=1)
        hit = dists <= self.radii
        if not np.any(hit):
            return 0.0
        aff = (self.radii[hit] - dists[hit]) / (self.radii[hit] + 1e-8)
        w = aff * self.strength[hit]
        return float(np.sum(w * self.polarity[hit]) / (np.sum(w) + 1e-12))


def make_synthetic_anomaly_data(n_bars: int = 5000, seed: int = 11):
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 0.30, size=(n_bars, 6))
    r = rng.normal(0.0, 0.0012, size=n_bars)

    n_anom = int(n_bars * 0.12)
    idx = rng.choice(np.arange(100, n_bars), size=n_anom, replace=False)
    half = n_anom // 2
    X[idx[:half]] = np.clip(
        np.array([0.78, 0.72, -0.65, 0.60, 0.55, 0.45]) + rng.normal(0.0, 0.10, size=(half, 6)),
        -1.0,
        1.0,
    )
    r[idx[:half]] = 0.0065 + rng.normal(0.0, 0.0015, size=half)

    X[idx[half:]] = np.clip(
        np.array([-0.75, -0.70, 0.68, -0.62, -0.50, 0.55]) + rng.normal(0.0, 0.10, size=(n_anom - half, 6)),
        -1.0,
        1.0,
    )
    r[idx[half:]] = -0.0065 + rng.normal(0.0, 0.0015, size=n_anom - half)
    X = np.clip(X, -1.0, 1.0)
    return X, r, np.arange(n_bars)


def main() -> None:
    parser = argparse.ArgumentParser(description="Framework 1: AIS Negative Selection Sniper")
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
    parser.add_argument("--retrain-every", type=int, default=500)
    parser.add_argument("--train-window", type=int, default=4000)
    parser.add_argument("--max-bars", type=int, default=20000)
    parser.add_argument("--fee-bps", type=float, default=5.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "synthetic":
        X, ret_next, ts = make_synthetic_anomaly_data()
        horizon = 1
        fee_bps = 5.0
        warmup = 1200
        tag = "ais_synthetic"
    else:
        df = pd.read_parquet(args.data_path)
        X, ret_next, ts = build_causal_features(df, horizon=args.horizon)
        if args.max_bars > 0 and len(X) > args.max_bars:
            X, ret_next, ts = X[-args.max_bars :], ret_next[-args.max_bars :], ts[-args.max_bars :]
        horizon = args.horizon
        fee_bps = args.fee_bps
        warmup = min(args.warmup, len(X) // 3)
        tag = f"ais_{Path(args.data_path).stem}_h{horizon}"

    engine = NegativeSelectionImmuneEngine()
    preds = np.full(len(X), np.nan, dtype=np.float64)
    ab_counts = []

    for t in range(warmup, len(X)):
        if (t - warmup) % args.retrain_every == 0:
            end_tr = t - horizon
            start_tr = max(0, end_tr - args.train_window)
            engine.fit_window(X[start_tr:end_tr], ret_next[start_tr:end_tr])
            ab_counts.append(len(engine.centers))
        preds[t] = engine.predict_one(X[t])

    oos = slice(warmup, None)
    summary = {
        "framework": "AIS_Negative_Selection",
        "mode": args.mode,
        "tag": tag,
        "horizon": horizon,
        "fee_bps_one_way": fee_bps,
        "avg_surviving_antibodies": round(float(np.mean(ab_counts)) if ab_counts else 0.0, 2),
        "thresholds": {},
    }

    print(f"=== {tag} (AIS Negative Selection) ===")
    for th in [0.0, 0.25, 0.50, 0.75]:
        m = eval_active_metrics(preds[oos], ret_next[oos], fee_bps_one_way=fee_bps, horizon=horizon, thresh=th)
        summary["thresholds"][f"th_{th:.2f}"] = m
        print(f"  [th={th:.2f}] {m}")

    (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_table(pd.DataFrame({"timestamp": ts[oos], "ret_next": ret_next[oos], "pred": preds[oos]}), out_dir / f"{tag}_preds")

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    idx = np.arange(0, len(ret_next[oos]), horizon)
    p_h = np.nan_to_num(preds[oos][idx])
    r_h = ret_next[oos][idx]
    for th, col in [(0.0, "#f59e0b"), (0.50, "#38bdf8")]:
        pos = np.where(np.abs(p_h) > th, np.sign(p_h), 0.0)
        turn = np.abs(np.diff(pos, prepend=0.0))
        net = pos * r_h - (fee_bps * 1e-4) * turn
        ax.plot(np.cumsum(net), label=f"AIS th={th:.2f} (active={int(np.sum(pos != 0))})", color=col)
    ax.set_title(f"{tag} | OOS Cumulative Net Log Return (fee={fee_bps} bps)")
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / f"{tag}_report.png", dpi=130)
    plt.close(fig)
    print(f"[DONE] Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()

