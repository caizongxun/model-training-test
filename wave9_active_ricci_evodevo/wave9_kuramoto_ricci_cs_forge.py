"""
Wave 9 Step 3: Kuramoto + Forman-Ricci Fragility + Carry Cross-Sectional Dollar-Neutral Forge
=============================================================================================
Builds on Wave 8's h=48 Kuramoto Dynamic-Polarity synergy breakthrough (+2.32 bps gross
when BOTH static MOM and REV parents were negative!) with:
  1) Dual Geometric Regime Router: blends CS_MOM(+1) and CS_REV(-1) using BOTH:
       - Kuramoto Cross-Asset Phase Synchronization r_sync(t)
       - Forman-Ricci Correlation-Network Curvature fragility z_ricci(t)
       - Rolling 14-day realized cross-sectional IC edge
  2) Exports exact timestamped Locked-Test CS return streams (5 bps Taker, 2 bps Maker,
     and Pessimistic Maker Limit execution!) to `*_cs_locked_returns.parquet` for
     Dual-Engine Orthogonal Synthesis with Time-Series h=24!
"""
import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from wave9_active_ricci_lib import (
    COUPLING_OPS,
    ELITE_ORGANS,
    MEMORY_MODES,
    CorticalClockGenome,
    build_cortical_features,
    compute_forman_ricci_fragility,
    load_modality_split_full,
    make_synthetic_wave9_world,
    save_table,
)

ALL_15_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT",
    "DOTUSDT", "UNIUSDT", "NEARUSDT", "ARBUSDT", "OPUSDT",
]


@dataclass
class KuramotoRicciCSGenome:
    genome_id: str
    sensory_organ: str
    assoc_organ: str
    coupling_op: str
    memory_mode: str
    cs_polarity: int
    entry_k: int
    exit_buf: int
    gp_rate: float
    leak: float
    gain: float
    asym_alpha: float
    lr_cs: float
    clock_warp: float
    carry_tilt: float
    seed: int = 42

    def sig(self) -> str:
        pol = "MOM(+1)" if self.cs_polarity > 0 else "REV(-1)"
        return f"CS_{pol}|{self.sensory_organ}+{self.coupling_op}({self.assoc_organ})|k={self.entry_k}/b={self.exit_buf}|gp={self.gp_rate:.2f}|ct={self.carry_tilt:+.2f}"

    def to_dict(self) -> dict:
        d = asdict(self); d["signature"] = self.sig(); return d

    @classmethod
    def from_dict(cls, d: dict) -> "KuramotoRicciCSGenome":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__.keys()})


def random_cs_genome(rng: np.random.Generator, gid: str, forced_pol: int = 0) -> KuramotoRicciCSGenome:
    s_org = str(rng.choice(ELITE_ORGANS))
    a_org = str(rng.choice([o for o in ELITE_ORGANS if o != s_org]))
    ek = int(rng.choice([2, 3, 4]))
    eb = int(rng.choice([ek + 2, ek + 3, ek + 4]))
    pol = forced_pol if forced_pol in (-1, 1) else int(rng.choice([-1, 1]))
    return KuramotoRicciCSGenome(
        genome_id=gid, sensory_organ=s_org, assoc_organ=a_org,
        coupling_op=str(rng.choice(COUPLING_OPS, p=[0.45, 0.25, 0.15, 0.15])),
        memory_mode=str(rng.choice(MEMORY_MODES, p=[0.35, 0.25, 0.20, 0.20])),
        cs_polarity=pol, entry_k=ek, exit_buf=eb,
        gp_rate=float(rng.uniform(0.18, 0.55)),
        leak=float(rng.uniform(0.05, 0.38)),
        gain=float(rng.uniform(0.30, 0.95)),
        asym_alpha=float(rng.uniform(0.15, 0.85)),
        lr_cs=float(10.0 ** rng.uniform(-2.6, -1.2)),
        clock_warp=float(rng.uniform(0.0, 0.85)),
        carry_tilt=float(rng.uniform(-0.10, 0.45)),
        seed=int(rng.integers(1, 10000)),
    )


def mutate_cs_genome(parent: KuramotoRicciCSGenome, rng: np.random.Generator, gid: str, struct_p: float = 0.48) -> KuramotoRicciCSGenome:
    d = asdict(parent); d["genome_id"] = gid
    if rng.random() < struct_p:
        pick = str(rng.choice(["sensory", "assoc", "coupling", "memory", "polarity", "buffer"]))
        if pick == "sensory":
            d["sensory_organ"] = str(rng.choice(ELITE_ORGANS))
            if d["assoc_organ"] == d["sensory_organ"]:
                d["assoc_organ"] = str(rng.choice([o for o in ELITE_ORGANS if o != d["sensory_organ"]]))
        elif pick == "assoc":
            d["assoc_organ"] = str(rng.choice([o for o in ELITE_ORGANS if o != d["sensory_organ"]]))
        elif pick == "coupling":
            d["coupling_op"] = str(rng.choice(COUPLING_OPS))
        elif pick == "memory":
            d["memory_mode"] = str(rng.choice(MEMORY_MODES))
        elif pick == "polarity":
            d["cs_polarity"] = -int(d["cs_polarity"])
        else:
            d["entry_k"] = int(rng.choice([2, 3, 4]))
            d["exit_buf"] = int(np.clip(d["entry_k"] + int(rng.choice([2, 3, 4])), 4, 8))
    d["gp_rate"] = float(np.clip(d["gp_rate"] + rng.normal(0.0, 0.08), 0.15, 0.58))
    d["leak"] = float(np.clip(d["leak"] * rng.uniform(0.75, 1.28), 0.04, 0.50))
    d["gain"] = float(np.clip(d["gain"] * rng.uniform(0.75, 1.28), 0.22, 1.25))
    d["asym_alpha"] = float(np.clip(d["asym_alpha"] + rng.normal(0.0, 0.12), 0.10, 0.90))
    d["lr_cs"] = float(np.clip(d["lr_cs"] * rng.uniform(0.65, 1.50), 0.001, 0.10))
    d["clock_warp"] = float(np.clip(d["clock_warp"] + rng.normal(0.0, 0.15), 0.0, 1.0))
    d["carry_tilt"] = float(np.clip(d["carry_tilt"] + rng.normal(0.0, 0.10), -0.35, 0.65))
    return KuramotoRicciCSGenome(**d)


def compute_kuramoto_sync(X_px_panel: np.ndarray) -> np.ndarray:
    theta = np.arctan2(X_px_panel[:, :, 1], X_px_panel[:, :, 2] + 1e-6)
    cx = np.mean(np.cos(theta), axis=1); sy = np.mean(np.sin(theta), axis=1)
    return pd.Series(np.sqrt(cx ** 2 + sy ** 2)).rolling(24, min_periods=4).mean().bfill().to_numpy(dtype=np.float64)


def run_cs_genome_panel(g: KuramotoRicciCSGenome, X_px_p: np.ndarray, X_pos_p: np.ndarray, R_p: np.ndarray, F_p: np.ndarray, horizon: int) -> np.ndarray:
    T, N, _ = X_px_p.shape
    proto = CorticalClockGenome(
        genome_id=g.genome_id, sensory_organ=g.sensory_organ, assoc_organ=g.assoc_organ,
        coupling_op=g.coupling_op, memory_mode=g.memory_mode, gate_type="MASS_GATE",
        plasticity_law="DEADZONE_HEBBIAN", infant_bars=400, prune_frac=0.3, myelin_factor=0.5,
        reopen_z=3.0, leak=g.leak, gain=g.gain, theta=0.0, lr_infant=g.lr_cs,
        deadzone_bps=10.0, asym_alpha=g.asym_alpha, gp_rate=g.gp_rate, clock_warp=g.clock_warp, seed=g.seed,
    )
    F_feat = np.empty((T, N, 16), dtype=np.float64)
    for c in range(N):
        Fc, _ = build_cortical_features(proto, X_px_p[:, c, :], X_pos_p[:, c, :])
        F_feat[:, c, :] = Fc

    F_feat -= np.mean(F_feat, axis=1, keepdims=True)
    carry_sig = -(X_pos_p[:, :, 0] - np.mean(X_pos_p[:, :, 0], axis=1, keepdims=True))
    tot_R = R_p - F_p
    w_cs = np.ones(16, dtype=np.float64) / 4.0
    lr_step = g.lr_cs / float(max(1, horizon))
    scores = np.zeros((T, N), dtype=np.float64)

    for t in range(T):
        if t >= horizon:
            Fp = F_feat[t - horizon]; rp = tot_R[t - horizon]
            r_rel = rp - float(np.mean(rp))
            r_z = np.tanh(r_rel / (1.5 * (float(np.std(r_rel)) + 1e-6)))
            w_cs = np.clip(w_cs * (1.0 - 0.003 / max(1, horizon)) + lr_step * ((Fp.T @ r_z) / float(N)), -2.5, 2.5)
        raw_s = (F_feat[t] @ w_cs) * float(g.cs_polarity)
        scores[t] = (raw_s / (float(np.std(raw_s)) + 1e-6)) + g.carry_tilt * carry_sig[t]
    return scores


def eval_cs_carry_and_maker(
    scores: np.ndarray,
    R_p: np.ndarray,
    F_p: np.ndarray,
    OHLC_p: np.ndarray,        # (T, N, 4) [open, high, low, close]
    horizon: int,
    entry_k: int,
    exit_buf: int,
    gp_rate: float,
    fee_bps: float = 5.0,
    ricci_throttle: np.ndarray = None,
    limit_offset_bps: float = 0.0, pierce_bps: float = 4.0,
    timeout_bars: int = 2,
) -> dict:
    T, N = scores.shape
    k_use = min(entry_k, N // 2)
    b_use = min(max(exit_buf, k_use), N // 2)
    offsets = sorted(set([int(round(j * horizon / min(4, horizon))) % horizon for j in range(min(4, horizon))]))
    ppy = 8760.0 / float(horizon)

    ph_n5, ph_n2, ph_pess, ph_cry, ph_gr, ph_turn, ph_sh5, ph_sh2, ph_shpess = [], [], [], [], [], [], [], [], []
    tr_n5_list, tr_n2_list, tr_pess_list, tr_ew_list = [], [], [], []
    p0_n5, p0_ew = None, None
    maker_fills, taker_chases = 0, 0

    for off in offsets:
        idx = np.arange(off, T - max(timeout_bars, 1), horizon)
        Sh, Rh, Fh = scores[idx], R_p[idx], F_p[idx]
        Mp = len(idx)
        W = np.zeros((Mp, N), dtype=np.float64)
        long_set, short_set = set(), set()
        w_prev = np.zeros(N, dtype=np.float64)
        net_pess = np.zeros(Mp, dtype=np.float64)

        for j in range(Mp):
            t_bar = int(idx[j])
            order = np.argsort(Sh[j])
            r_hi = np.empty(N, dtype=int); r_lo = np.empty(N, dtype=int)
            r_hi[order[::-1]] = np.arange(N); r_lo[order] = np.arange(N)

            long_set = {c for c in long_set if r_hi[c] < b_use}
            for c in order[::-1]:
                if len(long_set) >= k_use:
                    break
                if c not in short_set:
                    long_set.add(int(c))
            short_set = {c for c in short_set if r_lo[c] < b_use and c not in long_set}
            for c in order:
                if len(short_set) >= k_use:
                    break
                if c not in long_set:
                    short_set.add(int(c))

            w_aim = np.zeros(N, dtype=np.float64)
            for c in long_set:
                w_aim[c] = +0.5 / len(long_set)
            for c in short_set:
                w_aim[c] = -0.5 / len(short_set)

            w_cur = (1.0 - gp_rate) * w_prev + gp_rate * w_aim
            w_cur -= float(np.mean(w_cur))
            gl1 = float(np.sum(np.abs(w_cur)))
            if gl1 > 1e-6:
                w_cur /= gl1
            if ricci_throttle is not None:
                w_cur *= float(ricci_throttle[t_bar])
            W[j] = w_cur

            # Pessimistic Maker Execution across all N legs on this rebalance!
            exec_cost = 0.0
            for c in range(N):
                dw = float(w_cur[c] - w_prev[c])
                adw = abs(dw)
                if adw <= 1e-4:
                    continue
                P0 = float(OHLC_p[t_bar, c, 3])
                win_hi = float(np.max(OHLC_p[t_bar + 1 : t_bar + 1 + timeout_bars, c, 1]))
                win_lo = float(np.min(OHLC_p[t_bar + 1 : t_bar + 1 + timeout_bars, c, 2]))
                P_ch = float(OHLC_p[t_bar + timeout_bars, c, 3])
                if dw > 0.0:
                    P_lim = P0 * (1.0 - limit_offset_bps * 1e-4)
                    if win_lo < P_lim * (1.0 - pierce_bps * 1e-4):
                        maker_fills += 1
                        exec_cost += adw * (max(1.5, 2.0 - 0.5 * limit_offset_bps) * 1e-4)
                    else:
                        taker_chases += 1
                        slip = max(0.0, float(np.log(max(1e-9, P_ch) / max(1e-9, P0))))
                        exec_cost += adw * (fee_bps * 1e-4 + slip)
                else:
                    P_lim = P0 * (1.0 + limit_offset_bps * 1e-4)
                    if win_hi > P_lim * (1.0 + pierce_bps * 1e-4):
                        maker_fills += 1
                        exec_cost += adw * (max(1.5, 2.0 - 0.5 * limit_offset_bps) * 1e-4)
                    else:
                        taker_chases += 1
                        slip = max(0.0, float(np.log(max(1e-9, P0) / max(1e-9, P_ch))))
                        exec_cost += adw * (fee_bps * 1e-4 + slip)

            px_j = float(np.dot(w_cur, Rh[j]))
            cry_j = -float(np.dot(w_cur, Fh[j]))
            net_pess[j] = px_j + cry_j - exec_cost
            w_prev = w_cur

        turn = np.sum(np.abs(np.diff(W, axis=0, prepend=0.0)), axis=1)
        px_pnl = np.sum(W * Rh, axis=1)
        cry_pnl = -np.sum(W * Fh, axis=1)
        gross = px_pnl + cry_pnl
        net5 = gross - (fee_bps * 1e-4) * turn
        net2 = gross - (2.0 * 1e-4) * turn

        ph_gr.append(float(np.mean(gross) * 1e4))
        ph_cry.append(float(np.mean(cry_pnl) * 1e4))
        ph_n5.append(float(np.mean(net5) * 1e4))
        ph_n2.append(float(np.mean(net2) * 1e4))
        ph_pess.append(float(np.mean(net_pess) * 1e4))
        ph_turn.append(float(np.mean(turn)))
        ph_sh5.append(float(np.mean(net5) / (np.std(net5) + 1e-12) * np.sqrt(ppy)))
        ph_sh2.append(float(np.mean(net2) / (np.std(net2) + 1e-12) * np.sqrt(ppy)))
        ph_shpess.append(float(np.mean(net_pess) / (np.std(net_pess) + 1e-12) * np.sqrt(ppy)))

        tr_n5_list.append(net5); tr_n2_list.append(net2); tr_pess_list.append(net_pess); tr_ew_list.append(np.mean(Rh, axis=1))
        if off == 0:
            p0_n5 = net5; p0_ew = np.mean(Rh, axis=1)

    ml = min(len(x) for x in tr_n5_list)
    tr_n5 = np.mean([x[:ml] for x in tr_n5_list], axis=0)
    tr_n2 = np.mean([x[:ml] for x in tr_n2_list], axis=0)
    tr_pess = np.mean([x[:ml] for x in tr_pess_list], axis=0)
    tr_ew = np.mean([x[:ml] for x in tr_ew_list], axis=0)

    beta = float(np.cov(tr_n5, tr_ew)[0, 1] / (np.var(tr_ew) + 1e-12)) if len(tr_n5) > 15 else 0.0
    t_stat = float(np.mean(tr_n5) / ((np.std(tr_n5) + 1e-12) / np.sqrt(len(tr_n5)))) if len(tr_n5) > 10 else 0.0
    t_pess = float(np.mean(tr_pess) / ((np.std(tr_pess) + 1e-12) / np.sqrt(len(tr_pess)))) if len(tr_pess) > 10 else 0.0
    eq = np.cumsum(tr_n5)
    dd = float(np.min(eq - np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:])) if len(eq) > 0 else 0.0
    mid = len(tr_n5) // 2
    s1 = float(np.mean(tr_n5[:mid]) / (np.std(tr_n5[:mid]) + 1e-12)) if mid > 10 else 0.0
    s2 = float(np.mean(tr_n5[mid:]) / (np.std(tr_n5[mid:]) + 1e-12)) if mid > 10 else 0.0
    fit = float(np.mean(ph_sh5)) / np.sqrt(ppy) - 0.15 * abs(dd) - 0.25 * abs(s1 - s2)

    return {
        "cs_fitness": round(fit, 5),
        "gross_bps": round(float(np.mean(ph_gr)), 3),
        "carry_bps": round(float(np.mean(ph_cry)), 3),
        "net5_bps": round(float(np.mean(ph_n5)), 3),
        "pess_bps": round(float(np.mean(ph_pess)), 3),
        "net2_bps": round(float(np.mean(ph_n2)), 3),
        "avg_turn": round(float(np.mean(ph_turn)), 3),
        "maker_fill": round(maker_fills / max(1, maker_fills + taker_chases), 4),
        "ann_sh5": round(float(np.mean(ph_sh5)), 3),
        "ann_shpess": round(float(np.mean(ph_shpess)), 3),
        "ann_sh2": round(float(np.mean(ph_sh2)), 3),
        "beta": round(beta, 3),
        "t_stat": round(t_stat, 2),
        "t_pess": round(t_pess, 2),
        "max_dd": round(dd, 4),
        "tr_n5": tr_n5, "tr_n2": tr_n2, "tr_pess": tr_pess, "tr_ew": tr_ew,
    }


def kuramoto_ricci_dynamic_blend(
    sc_mom: np.ndarray,
    sc_rev: np.ndarray,
    R_p: np.ndarray,
    F_p: np.ndarray,
    r_sync: np.ndarray,
    ricci_curv: np.ndarray,
    horizon: int,
) -> Tuple[np.ndarray, np.ndarray]:
    T, N = sc_mom.shape
    tot_R = R_p - F_p
    sc_blend = np.zeros((T, N), dtype=np.float64)
    w_mom_hist = np.zeros(T, dtype=np.float64)

    ic_m_ema, ic_r_ema = 0.0, 0.0
    sync_med = pd.Series(r_sync).rolling(240, min_periods=24).median().bfill().to_numpy()
    r_mu = pd.Series(ricci_curv).rolling(360, min_periods=48).mean().bfill().to_numpy()
    r_sd = pd.Series(ricci_curv).rolling(360, min_periods=48).std().clip(lower=1e-4).bfill().to_numpy()
    z_ricci = np.clip((ricci_curv - r_mu) / r_sd, -3.0, 3.0)
    alpha_ema = 1.0 / float(max(24, 14 * 24))

    for t in range(T):
        if t >= horizon:
            rp = tot_R[t - horizon]; rc = rp - float(np.mean(rp)); rn = float(np.linalg.norm(rc)) + 1e-8
            sm = sc_mom[t - horizon] - float(np.mean(sc_mom[t - horizon]))
            sr = sc_rev[t - horizon] - float(np.mean(sc_rev[t - horizon]))
            ic_m = float(np.dot(sm, rc) / ((float(np.linalg.norm(sm)) + 1e-8) * rn))
            ic_r = float(np.dot(sr, rc) / ((float(np.linalg.norm(sr)) + 1e-8) * rn))
            ic_m_ema = (1.0 - alpha_ema) * ic_m_ema + alpha_ema * ic_m
            ic_r_ema = (1.0 - alpha_ema) * ic_r_ema + alpha_ema * ic_r

        sync_ex = float(r_sync[t] - sync_med[t])
        # High Kuramoto sync OR negative Ricci fragility drop favors Reversal over Momentum
        logit = 8.0 * (ic_m_ema - ic_r_ema) - 1.5 * sync_ex + 0.35 * float(z_ricci[t])
        w_mom = float(np.clip(1.0 / (1.0 + np.exp(-np.clip(logit, -5.0, 5.0))), 0.15, 0.85))
        w_mom_hist[t] = w_mom

        sm_n = sc_mom[t] / (float(np.std(sc_mom[t])) + 1e-6)
        sr_n = sc_rev[t] / (float(np.std(sc_rev[t])) + 1e-6)
        sc_blend[t] = w_mom * sm_n + (1.0 - w_mom) * sr_n
    return sc_blend, w_mom_hist


def load_aligned_panel_full(data_dir: Path, ext_dir: Path, interval: str, horizon: int, max_bars: int, use_pos: bool, mode: str):
    if mode == "synthetic":
        syn = make_synthetic_wave9_world(n_bars=3400, n_coins=8, seed=901)
        syms = list(syn.keys())
        Xp = np.stack([syn[s][0] for s in syms], axis=1)
        Xz = np.stack([syn[s][1] for s in syms], axis=1)
        R = np.stack([syn[s][2] for s in syms], axis=1)
        F = np.stack([syn[s][3] for s in syms], axis=1)
        OHLC = np.stack([syn[s][4] for s in syms], axis=1)
        ts = syn[syms[0]][5]
        return syms, Xp, Xz, R, F, OHLC, ts

    dfs_px, dfs_pos, dfs_r, dfs_f, dfs_ohlc = {}, {}, {}, {}, {}
    syms = []
    for sym in ALL_15_SYMBOLS:
        pq = data_dir / f"{sym}_{interval}.parquet"
        if not pq.exists():
            continue
        Xp, Xz, r, ff, ohlc, ts, _ = load_modality_split_full(data_dir, ext_dir, sym, interval, horizon, use_pos)
        idx = pd.to_datetime(ts, utc=True)
        dfs_px[sym] = pd.DataFrame(Xp, index=idx)
        dfs_pos[sym] = pd.DataFrame(Xz, index=idx)
        dfs_r[sym] = pd.Series(r, index=idx)
        dfs_f[sym] = pd.Series(ff, index=idx)
        dfs_ohlc[sym] = pd.DataFrame(ohlc, index=idx)
        syms.append(sym)

    cidx = dfs_r[syms[0]].index
    for s in syms[1:]:
        cidx = cidx.intersection(dfs_r[s].index)
    cidx = cidx.sort_values()
    if max_bars > 0 and len(cidx) > max_bars:
        cidx = cidx[-max_bars:]

    Xp = np.stack([dfs_px[s].loc[cidx].to_numpy(dtype=np.float64) for s in syms], axis=1)
    Xz = np.stack([dfs_pos[s].loc[cidx].to_numpy(dtype=np.float64) for s in syms], axis=1)
    R = np.stack([dfs_r[s].loc[cidx].to_numpy(dtype=np.float64) for s in syms], axis=1)
    F = np.stack([dfs_f[s].loc[cidx].to_numpy(dtype=np.float64) for s in syms], axis=1)
    OHLC = np.stack([dfs_ohlc[s].loc[cidx].to_numpy(dtype=np.float64) for s in syms], axis=1)
    return syms, Xp, Xz, R, F, OHLC, cidx.to_numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 9 Kuramoto + Forman-Ricci CS Forge")
    parser.add_argument("--mode", choices=["synthetic", "market"], default="market")
    parser.add_argument("--interval", type=str, default="1h")
    parser.add_argument("--horizon", type=int, default=48)
    parser.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um")
    parser.add_argument("--ext-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_ext")
    parser.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/wave9_active_ricci/cs_kuramoto_ricci")
    parser.add_argument("--max-bars", type=int, default=26000)
    parser.add_argument("--train-frac", type=float, default=0.55)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--n-init", type=int, default=12)
    parser.add_argument("--n-evo-steps", type=int, default=28)
    parser.add_argument("--use-positioning", action="store_true")
    parser.add_argument("--fee-bps", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=88)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    horizon = 1 if args.mode == "synthetic" else args.horizon
    syms, Xp, Xz, R, F, OHLC, ts = load_aligned_panel_full(
        Path(args.data_dir), Path(args.ext_dir), args.interval, horizon, args.max_bars, args.use_positioning, args.mode
    )
    T, N = R.shape
    tr_end = int(T * args.train_frac)
    val_end = int(T * (args.train_frac + args.val_frac))
    tag = f"wave9_krcs_{'synthetic' if args.mode=='synthetic' else f'{N}c_pos_{args.interval}_h{horizon}'}"

    r_sync = compute_kuramoto_sync(Xp)
    # 1h raw price log return panel for Forman-Ricci correlation graph
    r1_panel = np.diff(np.log(np.clip(OHLC[:, :, 3], 1e-8, None)), axis=0, prepend=np.log(np.clip(OHLC[0:1, :, 3], 1e-8, None)))
    ricci_curv, ricci_throt = compute_forman_ricci_fragility(r1_panel, win=72)
    print(
        f"[W9-KRCS] tag={tag} coins={N} T={T} mean_r_sync={np.mean(r_sync):.3f} mean_ricci={np.mean(ricci_curv):.2f} "
        f"| TRAIN=[0:{tr_end-horizon}] VAL=[{tr_end}:{val_end-horizon}] TEST=[{val_end}:{T}]"
    )

    archive: Dict[Tuple[int, str], dict] = {}
    t0 = time.time()
    warm = min(300, (tr_end - horizon) // 5)

    def eval_tr(g: KuramotoRicciCSGenome) -> None:
        sc = run_cs_genome_panel(g, Xp[: tr_end - horizon], Xz[: tr_end - horizon], R[: tr_end - horizon], F[: tr_end - horizon], horizon)
        m = eval_cs_carry_and_maker(sc[warm:], R[warm : tr_end - horizon], F[warm : tr_end - horizon], OHLC[warm : tr_end - horizon], horizon, g.entry_k, g.exit_buf, g.gp_rate, args.fee_bps)
        mc = {k: v for k, v in m.items() if not isinstance(v, np.ndarray)}
        niche = (g.cs_polarity, g.sensory_organ)
        if niche not in archive or m["cs_fitness"] > archive[niche]["train"]["cs_fitness"]:
            archive[niche] = {"niche": f"pol{g.cs_polarity:+d}_{g.sensory_organ}", "genome": g.to_dict(), "train": mc}

    for i in range(args.n_init):
        eval_tr(random_cs_genome(rng, f"krcs_init_{i}", forced_pol=(1 if i % 2 == 0 else -1)))
    for step in range(args.n_evo_steps):
        elites = list(archive.values())
        kt = min(3, len(elites))
        p_idx = max(rng.choice(len(elites), size=kt, replace=False), key=lambda i: elites[i]["train"]["cs_fitness"])
        eval_tr(mutate_cs_genome(KuramotoRicciCSGenome.from_dict(elites[p_idx]["genome"]), rng, f"krcs_evo_{step}"))
        if (step + 1) % max(1, args.n_evo_steps // 3) == 0:
            bf = max(v["train"]["cs_fitness"] for v in archive.values())
            print(f"  [KRCS-Evo {step+1:2d}/{args.n_evo_steps}] niches={len(archive):2d}/10 | best_train_fit={bf:+.4f} | {time.time()-t0:.1f}s")

    val_rows = []
    for item in archive.values():
        g = KuramotoRicciCSGenome.from_dict(item["genome"])
        sc_tv = run_cs_genome_panel(g, Xp[:val_end], Xz[:val_end], R[:val_end], F[:val_end], horizon)
        vm = eval_cs_carry_and_maker(sc_tv[tr_end : val_end - horizon], R[tr_end : val_end - horizon], F[tr_end : val_end - horizon], OHLC[tr_end : val_end - horizon], horizon, g.entry_k, g.exit_buf, g.gp_rate, args.fee_bps)
        vmc = {k: v for k, v in vm.items() if not isinstance(v, np.ndarray)}
        val_rows.append({"niche": item["niche"], "genome": g, "val": vmc})

    val_rows.sort(key=lambda x: x["val"]["cs_fitness"], reverse=True)
    mom_cands = [x for x in val_rows if x["genome"].cs_polarity > 0]
    rev_cands = [x for x in val_rows if x["genome"].cs_polarity < 0]
    best_mom = mom_cands[0] if mom_cands else val_rows[0]
    best_rev = rev_cands[0] if rev_cands else val_rows[-1]

    print(f"\n=== VALIDATED POLARITY CHAMPIONS (out of {len(val_rows)} niches) ===")
    for lbl, ch in [("BEST_MOM(+1)", best_mom), ("BEST_REV(-1)", best_rev)]:
        v = ch["val"]
        print(f"  {lbl:14s} | VAL gross={v['gross_bps']:+6.2f} net5={v['net5_bps']:+6.2f} pess={v['pess_bps']:+6.2f} turn={v['avg_turn']:.2f} sh5={v['ann_sh5']:+5.2f} | {ch['genome'].sig()}")

    g_m, g_r = best_mom["genome"], best_rev["genome"]
    sc_m_full = run_cs_genome_panel(g_m, Xp, Xz, R, F, horizon)
    sc_r_full = run_cs_genome_panel(g_r, Xp, Xz, R, F, horizon)
    sc_dyn_full, w_mom_hist = kuramoto_ricci_dynamic_blend(sc_m_full, sc_r_full, R, F, r_sync, ricci_curv, horizon)

    print(f"\n=== LOCKED HOLDOUT TEST: {N}-COIN KURAMOTO+RICCI DYNAMIC-POLARITY + PESSIMISTIC MAKER ===")
    report = {"tag": tag, "horizon": horizon, "coins": syms, "results": {}}
    gp_avg = 0.5 * (g_m.gp_rate + g_r.gp_rate)
    ek_use = g_m.entry_k
    eb_use = max(g_m.exit_buf, g_r.exit_buf)

    for lbl, sc_seg, ek, eb, gp, throt in [
        ("STATIC_MOM(+1)", sc_m_full[val_end:], g_m.entry_k, g_m.exit_buf, g_m.gp_rate, None),
        ("STATIC_REV(-1)", sc_r_full[val_end:], g_r.entry_k, g_r.exit_buf, g_r.gp_rate, None),
        ("KURAMOTO_RICCI_ROUTER", sc_dyn_full[val_end:], ek_use, eb_use, gp_avg, ricci_throt[val_end:]),
    ]:
        tm = eval_cs_carry_and_maker(sc_seg, R[val_end:], F[val_end:], OHLC[val_end:], horizon, ek, eb, gp, args.fee_bps, ricci_throttle=throt)
        tr_n5 = tm.pop("tr_n5"); tr_n2 = tm.pop("tr_n2"); tr_pess = tm.pop("tr_pess"); tr_ew = tm.pop("tr_ew")
        rng_b = np.random.default_rng(42)
        nb = int(np.ceil(len(tr_n5) / 8))
        bp5 = float(np.mean([float(np.mean(tr_n5[np.concatenate([(np.arange(s, s + 8) % len(tr_n5)) for s in rng_b.integers(0, len(tr_n5), size=nb)])[: len(tr_n5)]])) <= 0.0 for _ in range(600)]))
        bpp = float(np.mean([float(np.mean(tr_pess[np.concatenate([(np.arange(s, s + 8) % len(tr_pess)) for s in rng_b.integers(0, len(tr_pess), size=nb)])[: len(tr_pess)]])) <= 0.0 for _ in range(600)]))
        tm["boot_p5"] = round(bp5, 4); tm["boot_ppess"] = round(bpp, 4)
        report["results"][lbl] = tm
        print(
            f"  [{lbl:21s}] gr={tm['gross_bps']:+5.2f} n5={tm['net5_bps']:+5.2f} pess={tm['pess_bps']:+5.2f} (fill={tm['maker_fill']*100:.0f}%) "
            f"n2={tm['net2_bps']:+5.2f} turn={tm['avg_turn']:.2f} b={tm['beta']:+.3f} sh5={tm['ann_sh5']:+5.2f} shP={tm['ann_shpess']:+5.2f} p5={bp5:.3f} pP={bpp:.3f} dd={tm['max_dd']:.4f}"
        )
        if lbl == "KURAMOTO_RICCI_ROUTER":
            # Save timestamped locked-test returns for Dual-Engine Orthogonal Synthesis!
            ts_sub = ts[val_end : val_end + len(tr_n5) * horizon : horizon][: len(tr_n5)]
            save_table(
                pd.DataFrame({
                    "timestamp": ts_sub, "cs_net5": tr_n5, "cs_pess": tr_pess, "cs_net2": tr_n2, "cs_ew_bench": tr_ew,
                }),
                out_dir / f"{tag}_cs_locked_returns",
            )

    (out_dir / f"{tag}_kuramoto_ricci_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Saved Kuramoto+Ricci CS report & locked returns to {out_dir}")


if __name__ == "__main__":
    main()
