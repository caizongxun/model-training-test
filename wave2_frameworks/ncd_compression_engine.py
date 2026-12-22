"""
Framework 7: Algorithmic Information Theory / Universal Compression Engine (NCD)
ZERO weights, ZERO matrices, ZERO gradients. Uses lossless zlib compression
(empirical Kolmogorov complexity approximation) to score whether the current
symbolic market motif compresses better when appended to historical Strong-Up
or Strong-Down corpora, gated by conditional compressibility.
"""
import argparse
import json
import zlib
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



class UniversalCompressionEngine:
    """
    Encodes sliding W-bar market trajectories into canonical ASCII token strings.
    Maintains bounded rolling corpora C_up and C_dn of past high-magnitude motifs
    and scores new trajectories via conditional zlib bit-length difference.
    """

    def __init__(
        self,
        seq_len: int = 8,
        corpus_max_motifs: int = 240,
        deadzone_bps: float = 20.0,
        level: int = 6,
    ) -> None:
        self.W = seq_len
        self.corpus_max = corpus_max_motifs
        self.deadzone = deadzone_bps * 1e-4
        self.level = level

        self.up_motifs = deque(maxlen=corpus_max_motifs)
        self.dn_motifs = deque(maxlen=corpus_max_motifs)
        self.token_buf = deque(maxlen=seq_len)

        self._up_bytes = b""
        self._dn_bytes = b""
        self._up_csize = 0
        self._dn_csize = 0
        self._dirty = True

    def _quantize_bar(self, x: np.ndarray) -> bytes:
        # Map 4 key features (ret1, ret4, imb, vol_z) to compact 5-symbol alphabet A..E
        # Plus separator '|' so LZ77 matches align cleanly across motifs
        cols = [0, 1, 4, 6] if len(x) >= 7 else list(range(min(4, len(x))))
        chars = []
        for c in cols:
            v = float(np.clip(x[c], -1.0, 1.0))
            b = int(np.clip(np.floor((v + 1.0) * 2.5), 0, 4))
            chars.append(chr(65 + b))
        return ("".join(chars) + ".").encode("ascii")

    def _refresh_cache(self) -> None:
        if not self._dirty:
            return
        self._up_bytes = b"|".join(self.up_motifs)
        self._dn_bytes = b"|".join(self.dn_motifs)
        self._up_csize = len(zlib.compress(self._up_bytes, self.level)) if self._up_bytes else 0
        self._dn_csize = len(zlib.compress(self._dn_bytes, self.level)) if self._dn_bytes else 0
        self._dirty = False

    def encode_and_predict(self, x: np.ndarray) -> tuple:
        tok = self._quantize_bar(x)
        self.token_buf.append(tok)
        if len(self.token_buf) < self.W:
            return 0.0, b"", 0.0
        motif = b"".join(self.token_buf)
        if len(self.up_motifs) < 25 or len(self.dn_motifs) < 25:
            return 0.0, motif, 0.0

        self._refresh_cache()
        c_x = max(1, len(zlib.compress(motif, self.level)))
        # Extra bits required to encode motif given Up vs Down dictionary
        bits_up = len(zlib.compress(self._up_bytes + b"|" + motif, self.level)) - self._up_csize
        bits_dn = len(zlib.compress(self._dn_bytes + b"|" + motif, self.level)) - self._dn_csize

        # Positive score => motif compresses into FEWER bits under C_up than C_dn
        score = float((bits_dn - bits_up) / c_x)
        # Compressibility ratio: lower min(bits)/c_x means stronger structural match
        compressibility = float(1.0 - min(bits_up, bits_dn) / c_x)
        return score, motif, compressibility

    def update(self, motif_past: bytes, realized_ret: float) -> None:
        if not motif_past or abs(realized_ret) < self.deadzone:
            return
        if realized_ret > 0.0:
            self.up_motifs.append(motif_past)
        else:
            self.dn_motifs.append(motif_past)
        self._dirty = True


def make_synthetic_grammar_data(n_bars: int = 3500, seed: int = 71):
    """Injects two distinct symbolic grammar patterns hidden inside uniform noise."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-0.95, 0.95, size=(n_bars, 8))
    r = rng.normal(0.0, 0.0012, size=n_bars)
    for t in range(12, n_bars - 2, 11):
        mode = rng.choice([0, 1, 2], p=[0.60, 0.20, 0.20])
        if mode == 1:
            # Up grammar motif: dip -> compression -> volume-backed reversal
            X[t - 3, [0, 1, 4, 6]] = [-0.8, -0.7, -0.7, 0.7]
            X[t - 2, [0, 1, 4, 6]] = [-0.1, -0.5, 0.1, -0.6]
            X[t - 1, [0, 1, 4, 6]] = [0.2, 0.0, 0.6, 0.2]
            X[t, [0, 1, 4, 6]] = [0.7, 0.6, 0.8, 0.8]
            r[t] = 0.0070 + rng.normal(0.0, 0.0012)
        elif mode == 2:
            # Down grammar motif: climax -> stall -> sell-flow break
            X[t - 3, [0, 1, 4, 6]] = [0.8, 0.8, 0.8, 0.8]
            X[t - 2, [0, 1, 4, 6]] = [0.1, 0.6, -0.2, -0.5]
            X[t - 1, [0, 1, 4, 6]] = [-0.3, 0.1, -0.7, 0.3]
            X[t, [0, 1, 4, 6]] = [-0.8, -0.7, -0.8, 0.8]
            r[t] = -0.0070 + rng.normal(0.0, 0.0012)
    return X, r, np.arange(n_bars)


def main() -> None:
    parser = argparse.ArgumentParser(description="Framework 7: Universal Compression (NCD) Engine")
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
    parser.add_argument("--warmup", type=int, default=1200)
    parser.add_argument("--seq-len", type=int, default=6)
    parser.add_argument("--corpus-max", type=int, default=220)
    parser.add_argument("--deadzone-bps", type=float, default=25.0)
    parser.add_argument("--max-bars", type=int, default=12000)
    parser.add_argument("--fee-bps", type=float, default=5.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "synthetic":
        X, ret_next, ts = make_synthetic_grammar_data()
        horizon = 1
        fee_bps = 5.0
        warmup = 800
        deadzone = 30.0
        tag = "ncd_synthetic"
    else:
        df = pd.read_parquet(args.data_path)
        X, ret_next, ts = build_causal_features(df, horizon=args.horizon)
        if args.max_bars > 0 and len(X) > args.max_bars:
            X, ret_next, ts = X[-args.max_bars :], ret_next[-args.max_bars :], ts[-args.max_bars :]
        horizon = args.horizon
        fee_bps = args.fee_bps
        warmup = min(args.warmup, len(X) // 3)
        deadzone = args.deadzone_bps
        tag = f"ncd_{Path(args.data_path).stem}_h{horizon}"

    engine = UniversalCompressionEngine(
        seq_len=args.seq_len,
        corpus_max_motifs=args.corpus_max,
        deadzone_bps=deadzone,
    )
    preds = np.full(len(X), np.nan, dtype=np.float64)
    comps = np.full(len(X), np.nan, dtype=np.float64)
    pending = deque()

    # For speed in market mode, only evaluate prediction on non-overlapping decision steps
    # while still keeping causal token buffer updated every bar
    for t in range(len(X)):
        if len(pending) >= horizon:
            m_past, r_past = pending.popleft()
            if t % horizon == 0:
                engine.update(m_past, r_past)

        if t % horizon == 0:
            sc, motif, comp = engine.encode_and_predict(X[t])
            preds[t] = sc
            comps[t] = comp
        else:
            tok = engine._quantize_bar(X[t])
            engine.token_buf.append(tok)
            motif = b"".join(engine.token_buf) if len(engine.token_buf) == engine.W else b""
            preds[t] = preds[t - 1] if t > 0 else 0.0
            comps[t] = comps[t - 1] if t > 0 else 0.0
        pending.append((motif, ret_next[t]))

    oos = slice(warmup, None)
    summary = {
        "framework": "Universal_Compression_NCD",
        "mode": args.mode,
        "tag": tag,
        "seq_len": args.seq_len,
        "corpus_max": args.corpus_max,
        "horizon": horizon,
        "fee_bps_one_way": fee_bps,
        "quantiles": {},
    }

    print(f"=== {tag} (Universal Lossless Compression NCD) ===")
    finite_abs = np.abs(preds[oos][np.isfinite(preds[oos])])
    for q in [0.0, 0.70, 0.85, 0.92]:
        th = float(np.quantile(finite_abs, q)) if q > 0 else 0.0
        m = eval_active_metrics(preds[oos], ret_next[oos], fee_bps_one_way=fee_bps, horizon=horizon, thresh=th)
        summary["quantiles"][f"q{q:.2f}"] = {"thresh": round(th, 6), **m}
        print(f"  [q={q:.2f} th={th:.5f}] {m}")

    (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_table(
        pd.DataFrame({"timestamp": ts[oos], "ret_next": ret_next[oos], "pred": preds[oos], "compressibility": comps[oos]}),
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
        ax.plot(np.cumsum(net), label=f"NCD q={q:.2f}", color=col)
    ax.set_title(f"{tag} | OOS Cumulative Net Log Return (fee={fee_bps} bps)")
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / f"{tag}_report.png", dpi=130)
    plt.close(fig)
    print(f"[DONE] Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()
