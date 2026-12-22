import argparse
import json
from collections import deque
from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from hlcfn_engine import (
    HystereticCoupledFlowNetwork,
    HystereticCoupledFlowNetworkV2,
    build_causal_features,
    make_synthetic_hysteretic_data,
)


def save_table(df: pd.DataFrame, path_no_ext: Path) -> None:
    try:
        df.to_parquet(path_no_ext.with_suffix(".parquet"), index=False)
    except ImportError:
        df.to_csv(path_no_ext.with_suffix(".csv"), index=False)


def eval_metrics(
    preds: np.ndarray,
    ret_next: np.ndarray,
    fee_bps_one_way: float = 5.0,
    horizon: int = 1,
    thresh: float = 0.0,
) -> Dict[str, float]:
    mask = np.isfinite(preds) & np.isfinite(ret_next)
    p = preds[mask]
    r = ret_next[mask]
    if len(p) < 50:
        return {"n": int(len(p))}

    pearson = float(np.corrcoef(p, r)[0, 1]) if np.std(p) > 1e-12 else 0.0
    spearman = float(spearmanr(p, r).statistic) if np.std(p) > 1e-12 else 0.0
    dir_acc = float(np.mean(np.sign(p) == np.sign(r)))

    # Non-overlapping step evaluation matches holding period = horizon bars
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
        "n_trades_periods": int(len(idx)),
        "n_active": n_active,
        "active_ratio": round(active_ratio, 4),
        "pearson_ic": round(pearson, 5),
        "spearman_ic": round(spearman, 5),
        "dir_acc": round(dir_acc, 5),
        "active_dir_acc": round(active_dir_acc, 5),
        "avg_gross_bps_per_active": round(avg_gross_bps, 3),
        "avg_net_bps_per_active": round(avg_net_bps, 3),
        "pred_mean": round(float(np.mean(p)), 6),
        "pred_std": round(float(np.std(p)), 6),
        "pred_abs_q80": round(float(np.quantile(np.abs(p), 0.8)), 6),
        "pred_abs_q90": round(float(np.quantile(np.abs(p), 0.9)), 6),
        "gross_cum_log_ret": round(float(np.sum(gross)), 5),
        "net_cum_log_ret": round(float(np.sum(net)), 5),
        "avg_turnover_per_period": round(float(np.mean(turnover)), 4),
        "per_period_sharpe": round(sharpe_bar, 4),
    }


def threshold_sweep(
    name: str,
    preds_oos: np.ndarray,
    ret_oos: np.ndarray,
    fee_bps: float,
    horizon: int,
) -> Dict[str, Dict[str, float]]:
    finite_abs = np.abs(preds_oos[np.isfinite(preds_oos)])
    sweep: Dict[str, Dict[str, float]] = {}
    if len(finite_abs) < 50:
        return sweep
    for q in [0.0, 0.6, 0.8, 0.9]:
        th = float(np.quantile(finite_abs, q)) if q > 0 else 0.0
        mq = eval_metrics(
            preds_oos, ret_oos, fee_bps_one_way=fee_bps, horizon=horizon, thresh=th
        )
        sweep[f"q{q:.1f}"] = {"thresh": round(th, 6), **mq}
        if "active_dir_acc" in mq:
            print(
                f"  [{name} q={q:.1f} thresh={th:.5f}] act={mq['n_active']}({mq['active_ratio']:.2f}) "
                f"act_dir={mq['active_dir_acc']} gross_bps={mq['avg_gross_bps_per_active']} "
                f"net_bps={mq['avg_net_bps_per_active']} gross={mq['gross_cum_log_ret']} "
                f"net={mq['net_cum_log_ret']} turn={mq['avg_turnover_per_period']} sh={mq['per_period_sharpe']}"
            )
    return sweep


def run_online_ridge(X: np.ndarray, y_scaled: np.ndarray, horizon: int, lam: float = 20.0) -> np.ndarray:
    n, d = X.shape
    preds = np.full(n, np.nan, dtype=np.float64)
    Xb = np.hstack([np.ones((n, 1)), X])
    db = d + 1
    A = lam * np.eye(db)
    b = np.zeros(db)

    pending = deque()
    for t in range(n):
        if len(pending) >= horizon:
            pt, px, py = pending.popleft()
            if t % horizon == 0:
                A += np.outer(px, px)
                b += px * py
        w = np.linalg.solve(A, b)
        preds[t] = float(w @ Xb[t])
        pending.append((t, Xb[t], y_scaled[t]))
    return preds


def run_walkforward_xgb(
    X: np.ndarray,
    y_scaled: np.ndarray,
    horizon: int,
    warmup: int,
    retrain_every: int = 500,
) -> Optional[np.ndarray]:
    try:
        import xgboost as xgb
    except ImportError:
        print("[SKIP] xgboost not installed; skipping XGBoost control baseline.")
        return None

    n = len(X)
    preds = np.full(n, np.nan, dtype=np.float64)
    model = None
    for t in range(warmup, n):
        if model is None or ((t - warmup) % retrain_every == 0):
            end_train = t - horizon
            if end_train < 200:
                continue
            model = xgb.XGBRegressor(
                n_estimators=120,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                tree_method="hist",
                random_state=42,
                n_jobs=4,
            )
            model.fit(X[:end_train], y_scaled[:end_train])
        preds[t] = float(model.predict(X[t : t + 1])[0])
    return preds


def run_hlcfn(
    X: np.ndarray,
    y_scaled: np.ndarray,
    horizon: int,
    use_hysterons: bool,
    n_hidden: int,
    lr: float,
    decay: float,
    eta: float,
    engine: str = "v2",
    ema_beta: float = 0.96,
    hyst_edge_scale: float = 0.35,
) -> tuple:
    n, d = X.shape
    if engine == "v2":
        model = HystereticCoupledFlowNetworkV2(
            n_raw_features=d,
            n_hidden=n_hidden,
            use_hysterons=use_hysterons,
            eta=eta,
            lr=lr,
            decay=decay,
            ema_beta=ema_beta,
            hyst_edge_scale=hyst_edge_scale,
            seed=42,
        )
    else:
        model = HystereticCoupledFlowNetwork(
            n_raw_features=d,
            n_hidden=n_hidden,
            use_hysterons=use_hysterons,
            eta=eta,
            lr=lr,
            decay=decay,
            seed=42,
        )
    preds = np.full(n, np.nan, dtype=np.float64)
    pending = deque()

    for t in range(n):
        if len(pending) >= horizon:
            z_past, y_past = pending.popleft()
            if t % horizon == 0:
                model.update_local(z_past, y_past)
        y_hat, z_cur = model.predict_and_cache(X[t])
        preds[t] = y_hat
        pending.append((z_cur, y_scaled[t]))

    return preds, model.G.copy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-forward benchmark for HLCFN vs baselines.")
    parser.add_argument("--mode", choices=["synthetic", "market"], default="synthetic")
    parser.add_argument("--target", choices=["ret", "vol"], default="ret")
    parser.add_argument("--data-path", type=str, default="", help="Parquet path for market mode.")
    parser.add_argument("--out-dir", type=str, required=True, help="Output folder (e.g. Drive path).")
    parser.add_argument("--horizon", type=int, default=4, help="Prediction horizon in bars.")
    parser.add_argument("--warmup", type=int, default=1000, help="Initial bars excluded from scoring.")
    parser.add_argument("--max-bars", type=int, default=30000, help="Use most recent N bars for speed.")
    parser.add_argument("--fee-bps", type=float, default=5.0, help="One-way fee + slippage in bps.")
    parser.add_argument("--n-hidden", type=int, default=16)
    parser.add_argument("--engine", choices=["v1", "v2"], default="v2")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--decay", type=float, default=None)
    parser.add_argument("--eta", type=float, default=0.08)
    parser.add_argument("--ema-beta", type=float, default=0.96)
    parser.add_argument("--hyst-edge-scale", type=float, default=0.35)
    parser.add_argument("--with-xgb", action="store_true")
    args = parser.parse_args()

    if args.lr is None:
        args.lr = 0.004 if args.engine == "v2" else 0.06
    if args.decay is None:
        args.decay = 0.0005 if args.engine == "v2" else 0.002

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "synthetic":
        X, y_scaled, ret_next = make_synthetic_hysteretic_data(n_bars=8000, noise_std=0.18, seed=7)
        ts = np.arange(len(X))
        horizon = 1
        fee_bps = 0.0
        tag = "synthetic_hysteretic"
    else:
        if not args.data_path:
            raise ValueError("--data-path is required when --mode market")
        df = pd.read_parquet(args.data_path)
        X, y_scaled, ret_next, ts = build_causal_features(df, horizon=args.horizon, target_mode=args.target)
        if args.max_bars > 0 and len(X) > args.max_bars:
            X = X[-args.max_bars :]
            y_scaled = y_scaled[-args.max_bars :]
            ret_next = ret_next[-args.max_bars :]
            ts = ts[-args.max_bars :]
        horizon = args.horizon
        fee_bps = 0.0 if args.target == "vol" else args.fee_bps
        tag = f"{Path(args.data_path).stem}_{args.target}_h{horizon}"

    print(
        f"[INFO] Running mode={args.mode} target={args.target} tag={tag} rows={len(X)} dim={X.shape[1]} "
        f"horizon={horizon} engine={args.engine} lr={args.lr} decay={args.decay} "
        f"eta={args.eta} ema_beta={args.ema_beta} hyst_scale={args.hyst_edge_scale}"
    )

    p_ridge = run_online_ridge(X, y_scaled, horizon=horizon)
    p_hlcfn_raw, g_raw = run_hlcfn(
        X, y_scaled, horizon=horizon, use_hysterons=False,
        n_hidden=args.n_hidden, lr=args.lr, decay=args.decay, eta=args.eta,
        engine=args.engine, ema_beta=args.ema_beta, hyst_edge_scale=args.hyst_edge_scale,
    )
    p_hlcfn, g_hyst = run_hlcfn(
        X, y_scaled, horizon=horizon, use_hysterons=True,
        n_hidden=args.n_hidden, lr=args.lr, decay=args.decay, eta=args.eta,
        engine=args.engine, ema_beta=args.ema_beta, hyst_edge_scale=args.hyst_edge_scale,
    )

    pred_dict = {
        "ridge_online": p_ridge,
        "hlcfn_raw": p_hlcfn_raw,
        "hlcfn_hysteretic": p_hlcfn,
    }

    if args.with_xgb:
        p_xgb = run_walkforward_xgb(X, y_scaled, horizon=horizon, warmup=args.warmup)
        if p_xgb is not None:
            pred_dict["xgb_control"] = p_xgb

    summary = {
        "mode": args.mode,
        "target": args.target,
        "tag": tag,
        "horizon": horizon,
        "fee_bps_one_way": fee_bps,
        "engine": args.engine,
        "lr": args.lr,
        "decay": args.decay,
        "eta": args.eta,
        "ema_beta": args.ema_beta,
        "hyst_edge_scale": args.hyst_edge_scale,
        "models": {},
        "threshold_sweep": {},
    }
    oos = slice(args.warmup, None)

    print("\n=== Out-of-Sample Results ===")
    for name, preds in pred_dict.items():
        m = eval_metrics(preds[oos], ret_next[oos], fee_bps_one_way=fee_bps, horizon=horizon)
        summary["models"][name] = m
        print(f"{name:18s} | {m}")
        summary["threshold_sweep"][name] = threshold_sweep(
            name, preds[oos], ret_next[oos], fee_bps=fee_bps, horizon=horizon
        )

    (out_dir / f"{tag}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.save(out_dir / f"{tag}_conductances_hyst.npy", g_hyst)
    np.save(out_dir / f"{tag}_conductances_raw.npy", g_raw)

    save_df = pd.DataFrame({"timestamp": ts[oos], "ret_next": ret_next[oos], "y_scaled": y_scaled[oos]})
    for name, preds in pred_dict.items():
        save_df[f"pred_{name}"] = preds[oos]
    save_table(save_df, out_dir / f"{tag}_predictions")

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    step_idx = np.arange(0, len(ret_next[oos]), horizon)
    r_h = ret_next[oos][step_idx]

    for name, preds in pred_dict.items():
        p_h = preds[oos][step_idx]
        pos = np.sign(np.nan_to_num(p_h))
        turn = np.abs(np.diff(pos, prepend=0.0))
        net = pos * r_h - (fee_bps * 1e-4) * turn
        axes[0].plot(np.cumsum(net), label=name, linewidth=1.3)

    axes[0].set_title(f"{tag} | OOS Cumulative Net Log Return (fee={fee_bps} bps one-way, h={horizon})")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].hist(g_hyst, bins=30, alpha=0.85, color="#f59e0b", label="HLCFN Conductances G")
    axes[1].set_title("Final Learned Edge Conductance Distribution (Hysteretic Coupled Flow)")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plot_path = out_dir / f"{tag}_report.png"
    plt.savefig(plot_path, dpi=140)
    plt.close(fig)
    print(f"[DONE] Saved summary, predictions, conductances, and plot to {out_dir}")


if __name__ == "__main__":
    main()

