"""
Framework 6: Competitive Lotka-Volterra Predator-Prey Strategy Ecology
Maintains a living ecosystem of micro-behavioral species (Prey) plus contrarian
Apex Predators that feed on crowded Prey mistakes. Populations evolve strictly
via ecological replicator-competition ODEs (dN_i/dt = N_i * (fitness_i - sum_j alpha_ij N_j))
without neural weights or gradient descent.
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



class LotkaVolterraEcologyEngine:
    """
    20 Prey species (simple behavioral primitives on features) + 4 Apex Predators
    (which feed on the crowding/errors of Prey clusters).
    Competition matrix alpha_ij is updated online from empirical species signal correlation
    so crowded correlated primitives naturally suppress each other.
    """

    def __init__(
        self,
        n_features: int,
        dt: float = 0.08,
        crowd_strength: float = 0.65,
        metabolic_cost_bps: float = 1.5,
        mut_floor: float = 0.015,
        corr_ema: float = 0.97,
        seed: int = 42,
    ) -> None:
        self.d = n_features
        self.dt = dt
        self.crowd_strength = crowd_strength
        self.metabolic_cost = metabolic_cost_bps * 1e-4
        self.mut_floor = mut_floor
        self.corr_ema = corr_ema
        rng = np.random.default_rng(seed)

        # Build 20 diverse Prey primitives:
        # 1) Direct & contrarian single-feature threshold hunters
        # 2) Pairwise interaction hunters (e.g., momentum x volume, imbalance x range)
        self.prey_specs = []
        for f in range(min(n_features, 8)):
            self.prey_specs.append(("lin", f, 1.0, 0.25))
            self.prey_specs.append(("lin", f, -1.0, 0.25))
        # Interaction primitives
        pairs = [(0, 6), (1, 6), (4, 7), (5, 7), (1, 4), (2, 5)]
        for a, b in pairs:
            if a < n_features and b < n_features:
                self.prey_specs.append(("prod", a, b, 1.0))
                self.prey_specs.append(("prod", a, b, -1.0))

        self.n_prey = len(self.prey_specs)
        # 4 Apex Predators targeting:
        # 0: Fade consensus of fast-momentum prey
        # 1: Fade consensus of high-biomass dominant prey
        # 2: Ride consensus only when ecological diversity (Shannon entropy of N) is high
        # 3: Fade extreme net biomass imbalance
        self.n_pred = 4
        self.n_species = self.n_prey + self.n_pred

        # Biomass populations N_i > 0
        self.N = np.full(self.n_species, 1.0 / self.n_species, dtype=np.float64)
        self.fit_ema = np.zeros(self.n_species, dtype=np.float64)
        self.sig_cov = np.eye(self.n_species, dtype=np.float64) * 0.25
        self.prev_sigs = np.zeros(self.n_species, dtype=np.float64)

    def _prey_signals(self, x: np.ndarray) -> np.ndarray:
        out = np.zeros(self.n_prey, dtype=np.float64)
        for i, spec in enumerate(self.prey_specs):
            kind = spec[0]
            if kind == "lin":
                _, f, sgn, thr = spec
                val = x[f]
                out[i] = sgn * np.tanh((abs(val) - thr) * 2.5) * np.sign(val) if abs(val) > thr else 0.0
            else:
                _, a, b, sgn = spec
                out[i] = sgn * np.tanh(x[a] * (1.0 + x[b]))
        return out

    def compute_species_signals(self, x: np.ndarray) -> np.ndarray:
        prey_s = self._prey_signals(x)
        prey_N = self.N[: self.n_prey]
        prey_w = prey_N / (np.sum(prey_N) + 1e-12)

        # Prey ecological consensus & concentration
        consensus = float(np.dot(prey_w, prey_s))
        top_k = np.argsort(prey_N)[-4:]
        dominant_sig = float(np.mean(prey_s[top_k]))
        shannon = float(-np.sum(prey_w * np.log(prey_w + 1e-12)) / np.log(self.n_prey))

        pred_s = np.zeros(self.n_pred, dtype=np.float64)
        pred_s[0] = -np.tanh(2.5 * consensus)
        pred_s[1] = -np.tanh(2.5 * dominant_sig) if abs(dominant_sig) > 0.35 else 0.0
        pred_s[2] = consensus if shannon > 0.80 else 0.0
        pred_s[3] = -np.sign(consensus) * (consensus ** 2) * 2.0
        return np.concatenate([prey_s, pred_s])

    def predict(self, x: np.ndarray) -> tuple:
        sigs = self.compute_species_signals(x)
        total_N = float(np.sum(self.N))
        # Ecosystem output weighted by thriving biomass; shrinks when ecosystem is starved
        w = self.N / (total_N + 1e-12)
        net_sig = float(np.dot(w, sigs))
        # Modulate by total biomass health (carrying capacity = 1.0)
        health = float(np.clip(total_N, 0.0, 1.5))
        return net_sig * health, sigs, total_N

    def update_ecology(self, sigs_past: np.ndarray, realized_ret: float) -> None:
        # 1) Update species correlation matrix (crowding competition alpha_ij)
        self.sig_cov = self.corr_ema * self.sig_cov + (1.0 - self.corr_ema) * np.outer(sigs_past, sigs_past)
        diag = np.sqrt(np.clip(np.diag(self.sig_cov), 1e-6, None))
        corr = self.sig_cov / np.outer(diag, diag)
        # Positive correlation creates resource competition; self-limitation on diagonal = 1.0
        alpha = np.clip(corr, 0.0, 1.0)
        np.fill_diagonal(alpha, 1.0)

        # 2) Ecological fitness r_i = realized net PnL per unit signal (scaled)
        raw_pnl = sigs_past * realized_ret - self.metabolic_cost * np.abs(sigs_past)
        # Scale fitness into O(1) growth rate
        inst_fitness = np.clip(raw_pnl * 180.0, -2.5, 2.5)
        self.fit_ema = 0.90 * self.fit_ema + 0.10 * inst_fitness

        # 3) Competitive Lotka-Volterra step + Predator bonus when Prey suffers
        prey_pain = max(0.0, -float(np.mean(inst_fitness[: self.n_prey])))
        growth = self.fit_ema.copy()
        growth[self.n_prey :] += 0.35 * prey_pain

        competition = self.crowd_strength * (alpha @ self.N)
        dN = self.N * (growth - competition) * self.dt
        # Mutation floor prevents permanent extinction when regimes rotate back
        self.N = np.clip(self.N + dN, self.mut_floor / self.n_species, 1.0)
        # Soft carrying capacity cap
        tot = float(np.sum(self.N))
        if tot > 1.5:
            self.N *= 1.5 / tot


def make_synthetic_regime_switching_data(n_bars: int = 6000, seed: int = 61):
    """Alternates between momentum regime (Prey 0 wins) and crowded mean-reversion regime (Predators win)."""
    rng = np.random.default_rng(seed)
    X = np.clip(rng.normal(0.0, 0.55, size=(n_bars, 8)), -1.0, 1.0)
    r = np.zeros(n_bars, dtype=np.float64)
    block = 750
    for t in range(n_bars):
        reg = (t // block) % 3
        if reg == 0:
            # Momentum on feature 1 amplified by volume feature 6
            r[t] = 0.0055 * X[t, 1] * (1.0 + 0.6 * X[t, 6]) + rng.normal(0.0, 0.0018)
        elif reg == 1:
            # Contrarian reversion on feature 4 (imbalance exhaustion)
            r[t] = -0.0060 * X[t, 4] + rng.normal(0.0, 0.0018)
        else:
            # Pure noise starvation regime (ecosystem should shrink biomass)
            r[t] = rng.normal(0.0, 0.0015)
    return X, r, np.arange(n_bars)


def main() -> None:
    parser = argparse.ArgumentParser(description="Framework 6: Lotka-Volterra Predator-Prey Ecology")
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
    parser.add_argument("--warmup", type=int, default=1500)
    parser.add_argument("--max-bars", type=int, default=25000)
    parser.add_argument("--fee-bps", type=float, default=5.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "synthetic":
        X, ret_next, ts = make_synthetic_regime_switching_data()
        horizon = 1
        fee_bps = 5.0
        warmup = 800
        tag = "lv_ecology_synthetic"
    else:
        df = pd.read_parquet(args.data_path)
        X, ret_next, ts = build_causal_features(df, horizon=args.horizon)
        if args.max_bars > 0 and len(X) > args.max_bars:
            X, ret_next, ts = X[-args.max_bars :], ret_next[-args.max_bars :], ts[-args.max_bars :]
        horizon = args.horizon
        fee_bps = args.fee_bps
        warmup = min(args.warmup, len(X) // 3)
        tag = f"lv_ecology_{Path(args.data_path).stem}_h{horizon}"

    engine = LotkaVolterraEcologyEngine(n_features=X.shape[1])
    preds = np.full(len(X), np.nan, dtype=np.float64)
    biomass = np.full(len(X), np.nan, dtype=np.float64)
    pending = deque()

    for t in range(len(X)):
        if len(pending) >= horizon:
            s_past, r_past = pending.popleft()
            if t % horizon == 0:
                engine.update_ecology(s_past, r_past)
        p_val, s_cur, b_tot = engine.predict(X[t])
        preds[t] = p_val
        biomass[t] = b_tot
        pending.append((s_cur, ret_next[t]))

    oos = slice(warmup, None)
    summary = {
        "framework": "Lotka_Volterra_Predator_Prey_Ecology",
        "mode": args.mode,
        "tag": tag,
        "n_species": engine.n_species,
        "horizon": horizon,
        "fee_bps_one_way": fee_bps,
        "quantiles": {},
    }

    print(f"=== {tag} (Lotka-Volterra Strategy Ecology) ===")
    finite_abs = np.abs(preds[oos][np.isfinite(preds[oos])])
    for q in [0.0, 0.70, 0.85, 0.92]:
        th = float(np.quantile(finite_abs, q)) if q > 0 else 0.0
        m = eval_active_metrics(preds[oos], ret_next[oos], fee_bps_one_way=fee_bps, horizon=horizon, thresh=th)
        summary["quantiles"][f"q{q:.2f}"] = {"thresh": round(th, 6), **m}
        print(f"  [q={q:.2f} th={th:.5f}] {m}")

    (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_table(
        pd.DataFrame({"timestamp": ts[oos], "ret_next": ret_next[oos], "pred": preds[oos], "biomass": biomass[oos]}),
        out_dir / f"{tag}_preds",
    )

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 1, figsize=(11, 7))
    idx = np.arange(0, len(ret_next[oos]), horizon)
    p_h = np.nan_to_num(preds[oos][idx])
    r_h = ret_next[oos][idx]
    for q, col in [(0.0, "#94a3b8"), (0.85, "#f59e0b"), (0.92, "#38bdf8")]:
        th = float(np.quantile(finite_abs, q)) if q > 0 else 0.0
        pos = np.where(np.abs(p_h) > th, np.sign(p_h), 0.0)
        turn = np.abs(np.diff(pos, prepend=0.0))
        net = pos * r_h - (fee_bps * 1e-4) * turn
        axes[0].plot(np.cumsum(net), label=f"LV q={q:.2f}", color=col)
    axes[0].set_title(f"{tag} | OOS Cumulative Net Log Return (fee={fee_bps} bps)")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(biomass[oos][idx], color="#f59e0b", linewidth=1.0)
    axes[1].set_title("Total Ecosystem Biomass (Auto-Starves in Noise Regimes)")
    axes[1].grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / f"{tag}_report.png", dpi=130)
    plt.close(fig)
    print(f"[DONE] Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()
