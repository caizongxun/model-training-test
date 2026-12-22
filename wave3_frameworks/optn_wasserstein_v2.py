"""
Wave 3 Engine D: Upgraded Wave 2 Survivors (Skew-Safe Vol-Gated OPTN + Dual Wasserstein)
Fixes the two exact failure modes identified in Wave 2 diagnostics:
  1) OPTN v2: Wave 2 achieved 56.28% win rate (z=+2.94) but negative skew ("win small,
     lose big"). Replaces raw t-stat with downside semi-deviation adjusted payoff ratio
     AND adds a causal high-volatility circuit breaker (reads vol_score from HLCFN v3
     if available, otherwise past-only realized vol z-score).
  2) Wasserstein v2: Wave 2 had near-zero correlation (~0.00) and lowest turnover (0.40)
     but unstable extreme quantiles. Separates pure centered quantile skew from Monge
     shift velocity and ranks similarity by robust median/MAD cosine score.
"""
import argparse
import itertools
import json
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def save_table(df: pd.DataFrame, path_no_ext: Path) -> None:
    try:
        df.to_parquet(path_no_ext.with_suffix(".parquet"), index=False)
    except ImportError:
        df.to_csv(path_no_ext.with_suffix(".csv"), index=False)


class OPTNSkewSafeV2:
    def __init__(self, order: int = 4, decay: float = 0.9990, min_visits: float = 14.0) -> None:
        self.m = order
        self.decay = decay
        self.min_visits = min_visits
        perms = list(itertools.permutations(range(order)))
        self.perm_to_id = {p: i for i, p in enumerate(perms)}
        self.n_states = len(perms) * 3
        self.T = np.zeros((self.n_states, self.n_states), dtype=np.float64)
        self.hist_rets = [deque(maxlen=120) for _ in range(self.n_states)]
        self.buf = deque(maxlen=order)

    def encode(self, price_v: float, flow_v: float) -> int:
        self.buf.append(price_v)
        if len(self.buf) < self.m:
            return -1
        arr = np.array(self.buf, dtype=np.float64)
        pid = self.perm_to_id[tuple(np.argsort(arr + np.arange(self.m) * 1e-12))]
        fbin = 0 if flow_v < -0.25 else (2 if flow_v > 0.25 else 1)
        return pid * 3 + fbin

    def predict(self, u: int) -> float:
        if u < 0 or len(self.hist_rets[u]) < int(self.min_visits):
            return 0.0
        vals = np.array(self.hist_rets[u], dtype=np.float64)
        # Trimmed mean / downside semi-deviation ratio suppresses win-small-lose-big traps
        lo, hi = np.quantile(vals, [0.10, 0.90])
        trimmed_mean = float(np.mean(vals[(vals >= lo) & (vals <= hi)]))
        raw_mean = float(np.mean(vals))
        sgn = np.sign(trimmed_mean)
        # Asymmetric tail penalty: measure adverse returns relative to signal direction
        adverse = np.minimum(0.0, sgn * vals)
        downside_dev = float(np.sqrt(np.mean(adverse ** 2))) + 1e-6
        sortino_like = (0.5 * trimmed_mean + 0.5 * raw_mean) / downside_dev

        row = self.T[u]
        rs = float(np.sum(row))
        if rs < self.min_visits:
            return 0.0
        p = row[row > 1e-12] / rs
        h_out = float(-np.sum(p * np.log(p)) / np.log(self.n_states))
        certainty = max(0.0, 1.0 - h_out)
        return float(np.tanh(sortino_like * 2.0) * (certainty ** 2))

    def update(self, u_prev: int, u_cur: int, r_realized: float) -> None:
        self.T *= self.decay
        if u_prev >= 0 and u_cur >= 0:
            self.T[u_prev, u_cur] += 1.0
        if u_prev >= 0:
            self.hist_rets[u_prev].append(r_realized)


class DualWassersteinV2:
    def __init__(self, win_len: int = 24, n_q: int = 11, forget: float = 0.992, deadzone_bps: float = 20.0) -> None:
        self.W = win_len
        self.q_grid = np.linspace(0.05, 0.95, n_q)
        self.forget = forget
        self.dz = deadzone_bps * 1e-4
        self.dim = 2 * n_q + 2
        self.bu = np.zeros(self.dim, dtype=np.float64)
        self.bd = np.zeros(self.dim, dtype=np.float64)
        self.wu, self.wd = 0.0, 0.0

    def encode(self, r_cur: np.ndarray, r_prev: np.ndarray, f_cur: np.ndarray, f_prev: np.ndarray) -> np.ndarray:
        qr_c, qr_p = np.quantile(r_cur, self.q_grid), np.quantile(r_prev, self.q_grid)
        qf_c, qf_p = np.quantile(f_cur, self.q_grid), np.quantile(f_prev, self.q_grid)
        # Separate robust MAD dispersion for volatility invariance
        mad = float(np.median(np.abs(np.concatenate([r_cur, r_prev]) - np.median(r_prev)))) * 1.4826 + 1e-6
        shape_r = np.clip((qr_c - np.median(r_cur)) / mad, -3.5, 3.5)
        vel_f = np.clip(qf_c - qf_p, -1.5, 1.5)
        skew_r = float(np.mean(shape_r[-3:]) + np.mean(shape_r[:3]))
        skew_f = float(np.mean(qf_c[-3:] - np.median(f_cur)) + np.mean(qf_c[:3] - np.median(f_cur)))
        return np.concatenate([shape_r, vel_f, [skew_r, skew_f]])

    def predict(self, v: np.ndarray) -> float:
        if self.wu < 8.0 or self.wd < 8.0:
            return 0.0
        bu = self.bu / self.wu
        bd = self.bd / self.wd
        # Cosine direction score in quantile space stabilizes extreme displacement scaling
        cu = float(np.dot(v, bu) / (np.linalg.norm(v) * np.linalg.norm(bu) + 1e-9))
        cd = float(np.dot(v, bd) / (np.linalg.norm(v) * np.linalg.norm(bd) + 1e-9))
        return cu - cd

    def update(self, v_past: np.ndarray, r_realized: float) -> None:
        if abs(r_realized) < self.dz:
            return
        w = float(np.clip(abs(r_realized) / self.dz, 1.0, 2.5))
        if r_realized > 0.0:
            self.bu = self.forget * self.bu + w * v_past
            self.wu = self.forget * self.wu + w
        else:
            self.bd = self.forget * self.bd + w * v_past
            self.wd = self.forget * self.wd + w


def eval_pair(p: np.ndarray, r: np.ndarray, horizon: int, fee_bps: float, q: float) -> dict:
    idx = np.arange(0, len(p), horizon)
    ph, rh = p[idx], r[idx]
    th = float(np.quantile(np.abs(ph), q)) if q > 0 else 0.0
    pos = np.where(np.abs(ph) > th, np.sign(ph), 0.0)
    turn = np.abs(np.diff(pos, prepend=0.0))
    gross = pos * rh
    net5 = gross - (fee_bps * 1e-4) * turn
    act = pos != 0.0
    na = int(np.sum(act))
    return {
        "n_active": na,
        "spearman": round(float(spearmanr(p, r).statistic), 5) if np.std(p) > 1e-12 else 0.0,
        "act_dir": round(float(np.mean(pos[act] == np.sign(rh[act]))) if na > 0 else 0.0, 5),
        "gross_bps": round(float(np.mean(gross[act]) * 1e4) if na > 0 else 0.0, 3),
        "net5_bps": round(float(np.sum(net5) / max(na, 1) * 1e4) if na > 0 else 0.0, 3),
        "cum_net5": round(float(np.sum(net5)), 5),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 3 Engine D: OPTN v2 & Wasserstein v2")
    parser.add_argument("--mode", choices=["synthetic", "market"], default="market")
    parser.add_argument("--data-path", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um/BTCUSDT_1h.parquet")
    parser.add_argument("--vol-preds-path", type=str, default="")
    parser.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/wave3_frameworks")
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1800)
    parser.add_argument("--max-bars", type=int, default=26000)
    parser.add_argument("--fee-bps", type=float, default=5.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "synthetic":
        rng = np.random.default_rng(151)
        n = 6000
        log_p = np.zeros(n)
        flow = rng.normal(0.0, 0.45, n)
        for t in range(1, n):
            step = rng.normal(0.0002, 0.0020)
            if t >= 4 and log_p[t - 4] < log_p[t - 3] < log_p[t - 2] < log_p[t - 1] and flow[t - 1] > 0.2:
                step = -0.0070 + rng.normal(0.0, 0.0012)
            elif t >= 4 and log_p[t - 4] > log_p[t - 3] > log_p[t - 2] > log_p[t - 1] and flow[t - 1] < -0.2:
                step = 0.0070 + rng.normal(0.0, 0.0012)
            log_p[t] = log_p[t - 1] + step
        price = 100.0 * np.exp(log_p)
        lr = np.zeros(n); lr[1:] = np.diff(log_p)
        ret_next = np.zeros(n); ret_next[:-1] = np.diff(log_p)
        ts = np.arange(n)
        horizon, warmup = 1, 1200
        tag = "ow_v2_synthetic"
    else:
        df = pd.read_parquet(args.data_path)
        df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
        close = df["close"].astype("float64")
        vol = df["volume"].astype("float64")
        lr_s = np.log(close / close.shift(1))
        imb_s = ((2.0 * df["taker_buy_base"].astype("float64") / (vol + 1e-12)) - 1.0) if "taker_buy_base" in df.columns else (close - df["open"].astype("float64")) / (df["high"] - df["low"]).clip(lower=1e-12)
        rn_s = np.log(close.shift(-args.horizon) / close)
        valid = lr_s.notna() & imb_s.notna() & rn_s.notna()
        price = close.loc[valid].to_numpy(dtype=np.float64)
        lr = lr_s.loc[valid].to_numpy(dtype=np.float64)
        flow = imb_s.loc[valid].clip(-1.0, 1.0).to_numpy(dtype=np.float64)
        ret_next = rn_s.loc[valid].to_numpy(dtype=np.float64)
        ts = df.loc[valid, "open_time"].to_numpy()
        if args.max_bars > 0 and len(price) > args.max_bars:
            price, lr, flow, ret_next, ts = price[-args.max_bars:], lr[-args.max_bars:], flow[-args.max_bars:], ret_next[-args.max_bars:], ts[-args.max_bars:]
        horizon = args.horizon
        warmup = min(args.warmup, len(price) // 3)
        tag = f"ow_v2_{Path(args.data_path).stem}_h{horizon}"

    optn = OPTNSkewSafeV2(order=4)
    wass = DualWassersteinV2(win_len=24, deadzone_bps=25.0)
    p_optn = np.full(len(price), np.nan)
    p_wass = np.full(len(price), np.nan)
    pend_o, pend_w = deque(), deque()
    win_l = 24

    for t in range(len(price)):
        u = optn.encode(price[t], flow[t])
        if len(pend_o) >= horizon:
            up, rp = pend_o.popleft()
            if t % horizon == 0:
                optn.update(up, u, rp)
        p_optn[t] = optn.predict(u)
        pend_o.append((u, ret_next[t]))

        if t >= 2 * win_l:
            if len(pend_w) >= horizon:
                vp, rp = pend_w.popleft()
                if t % horizon == 0:
                    wass.update(vp, rp)
            if t % horizon == 0:
                vec = wass.encode(lr[t - win_l : t], lr[t - 2 * win_l : t - win_l], flow[t - win_l : t], flow[t - 2 * win_l : t - win_l])
                p_wass[t] = wass.predict(vec)
            else:
                vec = pend_w[-1][0] if pend_w else np.zeros(wass.dim)
                p_wass[t] = p_wass[t - 1]
            pend_w.append((vec, ret_next[t]))
        else:
            p_wass[t] = 0.0

    # Causal rolling realized-volatility crisis flag (or external HLCFN vol_score if supplied)
    rv = pd.Series(lr).rolling(12).std()
    rv_q75 = rv.rolling(400, min_periods=100).quantile(0.75)
    calm_mask = (rv <= rv_q75).fillna(True).to_numpy()
    if args.vol_preds_path and Path(args.vol_preds_path).exists():
        vdf = pd.read_parquet(args.vol_preds_path) if args.vol_preds_path.endswith(".parquet") else pd.read_csv(args.vol_preds_path)
        vdf["timestamp"] = pd.to_datetime(vdf["timestamp"], utc=True)
        tmp = pd.DataFrame({"timestamp": pd.to_datetime(ts, utc=True)}).merge(vdf[["timestamp", "vol_score"]], on="timestamp", how="left")
        vc = tmp["vol_score"].expanding(min_periods=100).quantile(0.75)
        ext_calm = (tmp["vol_score"] <= vc).fillna(True).to_numpy()
        calm_mask = ext_calm

    # In synthetic mode, also verify DualWassersteinV2 on its own zero-mean skew distribution dataset
    if args.mode == "synthetic":
        rw_rng = np.random.default_rng(191)
        nw = 5000
        lr_w, fl_w, rn_w = np.zeros(nw), np.zeros(nw), np.zeros(nw)
        for s in range(0, nw, 40):
            e = min(nw, s + 40)
            m_len = e - s
            md = rw_rng.choice([0, 1, 2], p=[0.4, 0.3, 0.3])
            if md == 0:
                lr_w[s:e] = rw_rng.normal(0.0, 0.0020, m_len)
                fl_w[s:e] = np.clip(rw_rng.normal(0.0, 0.35, m_len), -1.0, 1.0)
                rn_w[s:e] = rw_rng.normal(0.0, 0.0015, m_len)
            elif md == 1:
                lr_w[s:e] = rw_rng.exponential(0.0022, m_len) - 0.0022
                fl_w[s:e] = np.clip(rw_rng.exponential(0.40, m_len) - 0.40, -1.0, 1.0)
                rn_w[s:e] = 0.0045 + rw_rng.normal(0.0, 0.0018, m_len)
            else:
                lr_w[s:e] = -(rw_rng.exponential(0.0022, m_len) - 0.0022)
                fl_w[s:e] = np.clip(-(rw_rng.exponential(0.40, m_len) - 0.40), -1.0, 1.0)
                rn_w[s:e] = -0.0045 + rw_rng.normal(0.0, 0.0018, m_len)
        wass_syn = DualWassersteinV2(win_len=24, deadzone_bps=25.0)
        pw_s = np.zeros(nw)
        for t in range(2 * win_l, nw):
            if t >= 2 * win_l + 1:
                v_prev = wass_syn.encode(lr_w[t - 1 - win_l : t - 1], lr_w[t - 1 - 2 * win_l : t - 1 - win_l], fl_w[t - 1 - win_l : t - 1], fl_w[t - 1 - 2 * win_l : t - 1 - win_l])
                wass_syn.update(v_prev, rn_w[t - 1])
            v_cur = wass_syn.encode(lr_w[t - win_l : t], lr_w[t - 2 * win_l : t - win_l], fl_w[t - win_l : t], fl_w[t - 2 * win_l : t - win_l])
            pw_s[t] = wass_syn.predict(v_cur)
        print("=== wasserstein_v2_skew_synthetic (Zero-Mean Tail Skew Test) ===")
        for q in [0.0, 0.70, 0.85, 0.92]:
            print(f"  [wass_v2_skew      q={q:.2f}] {eval_pair(pw_s[1000:], rn_w[1000:], 1, args.fee_bps, q)}")

    oos = slice(warmup, None)
    p_optn_gated = np.where(calm_mask[oos], p_optn[oos], 0.0)
    print(f"=== {tag} ===")
    for name, arr in [("optn_v2_raw", p_optn[oos]), ("optn_v2_volgated", p_optn_gated), ("wasserstein_v2", p_wass[oos])]:
        for q in [0.0, 0.70, 0.85, 0.92]:
            print(f"  [{name:17s} q={q:.2f}] {eval_pair(arr, ret_next[oos], horizon, args.fee_bps, q)}")

    save_table(pd.DataFrame({"timestamp": ts[oos], "ret_next": ret_next[oos], "pred": p_optn[oos]}), out_dir / f"{tag}_optn_raw_preds")
    save_table(pd.DataFrame({"timestamp": ts[oos], "ret_next": ret_next[oos], "pred": p_optn_gated}), out_dir / f"{tag}_optn_gated_preds")
    save_table(pd.DataFrame({"timestamp": ts[oos], "ret_next": ret_next[oos], "pred": p_wass[oos]}), out_dir / f"{tag}_wass_preds")
    print(f"[DONE] Saved {tag} outputs to {out_dir}")


if __name__ == "__main__":
    main()
