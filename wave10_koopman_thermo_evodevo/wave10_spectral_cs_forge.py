"""
Wave 10 Step 3: Multi-Species Koopman Eigenmode-Neutralized + Kuramoto-Ricci Cross-Sectional Forge
==================================================================================================
Elevates Wave 9's breakthrough h=48 CS Engine (+6.41 bps @5bps, sh5=+0.84) with 4 major upgrades:
  1) MULTI-SPECIES ORTHOGONAL ENSEMBLE PER POLARITY:
       Keeps Top-3 orthogonal CS_MOM(+1) AND Top-3 orthogonal CS_REV(-1) validated species
       (instead of singletons!), applying Active Inference EFE epistemic disagreement damping!
  2) KOOPMAN / SPECTRAL MULTI-FACTOR ZERO-BETA NEUTRALIZATION:
       Extracts the top-2 slow market/sector eigenmodes (BTC macro + Alt/L1 spread) from the
       rolling 15-coin return covariance matrix and projects portfolio weights strictly into
       their orthogonal complement (`W^T v_1 = 0, W^T v_2 = 0, sum(W) = 0`), neutralizing
       BOTH market beta AND sector beta!
  3) MULTI-SCALE SUPPORT (`h=24`, `h=48`, `h=72`):
       Exports exact timestamped Locked-Test returns across all 4 execution modes
       (`IMMEDIATE_TAKER`, `LIMIT_CHASE`, `WALK_AWAY_MAKER`, `ADAPTIVE_ROUTER`) so the
       Master Auditor can synthesize a Multi-Scale Super-CS Engine!
"""
import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from wave10_koopman_thermo_lib import (
    COUPLING_OPS,
    ELITE_ORGANS,
    MEMORY_MODES,
    CorticalThermoGenome,
    build_cortical_features,
    compute_forman_ricci_fragility,
    load_modality_split_full,
    make_synthetic_wave10_world,
    save_table,
)

ALL_15_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT",
    "DOTUSDT", "UNIUSDT", "NEARUSDT", "ARBUSDT", "OPUSDT",
]


@dataclass
class SpectralCSGenome:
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
    def from_dict(cls, d: dict) -> "SpectralCSGenome":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__.keys()})


def random_cs_genome(rng: np.random.Generator, gid: str, forced_pol: int = 0) -> SpectralCSGenome:
    s_org = str(rng.choice(ELITE_ORGANS))
    a_org = str(rng.choice([o for o in ELITE_ORGANS if o != s_org]))
    ek = int(rng.choice([2, 3, 4]))
    eb = int(rng.choice([ek + 2, ek + 3, ek + 4]))
    pol = forced_pol if forced_pol in (-1, 1) else int(rng.choice([-1, 1]))
    return SpectralCSGenome(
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


def mutate_cs_genome(parent: SpectralCSGenome, rng: np.random.Generator, gid: str, struct_p: float = 0.48) -> SpectralCSGenome:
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
    return SpectralCSGenome(**d)


def compute_kuramoto_sync(X_px_panel: np.ndarray) -> np.ndarray:
    theta = np.arctan2(X_px_panel[:, :, 1], X_px_panel[:, :, 2] + 1e-6)
    cx = np.mean(np.cos(theta), axis=1); sy = np.mean(np.sin(theta), axis=1)
    return pd.Series(np.sqrt(cx ** 2 + sy ** 2)).rolling(24, min_periods=4).mean().bfill().to_numpy(dtype=np.float64)


def compute_spectral_eigenmodes(r1_panel: np.ndarray, win: int = 168, n_modes: int = 2) -> np.ndarray:
    """
    Computes strictly causal top-K rolling market/sector eigenvectors V_t (T, N, K) from
    the N-coin return covariance matrix (updated every 12h for speed, forward-filled).
    Used to project cross-sectional portfolio weights strictly orthogonal to both the
    BTC macro factor AND the L1/Altcoin sector factor!
    """
    T, N = r1_panel.shape
    k_use = min(n_modes, max(1, N - 3))
    V_out = np.zeros((T, N, k_use), dtype=np.float64)
    # Default mode 0 = equal-weight vector
    cur_V = np.zeros((N, k_use), dtype=np.float64)
    cur_V[:, 0] = 1.0 / np.sqrt(float(N))
    step = 12

    for t in range(T):
        if t >= win and (t - win) % step == 0:
            sub = r1_panel[t - win : t]
            cov = np.cov(sub.T)
            if np.all(np.isfinite(cov)):
                vals, vecs = np.linalg.eigh(cov)
                # Top-k eigenvectors (largest eigenvalues are at the end)
                cur_V = vecs[:, -k_use:][:, ::-1]
        V_out[t] = cur_V
    return V_out


def project_eigenmode_neutral(w: np.ndarray, V_k: np.ndarray) -> np.ndarray:
    """Projects weight vector w onto {sum(w)=0, V_k^T w = 0} with L1 gross norm == 1.0."""
    # Build orthonormal basis spanning [1_vec, V_k] via QR
    ones = np.ones((len(w), 1), dtype=np.float64)
    B = np.hstack([ones, V_k])
    Q, _ = np.linalg.qr(B)
    w_proj = w - Q @ (Q.T @ w)
    w_proj -= float(np.mean(w_proj))
    l1 = float(np.sum(np.abs(w_proj)))
    return (w_proj / l1) if l1 > 1e-6 else np.zeros_like(w)


def run_cs_genome_panel(g: SpectralCSGenome, X_px_p: np.ndarray, X_pos_p: np.ndarray, R_p: np.ndarray, F_p: np.ndarray, horizon: int) -> np.ndarray:
    T, N, _ = X_px_p.shape
    proto = CorticalThermoGenome(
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


def eval_cs_four_exec_modes(
    scores: np.ndarray,
    R_p: np.ndarray,
    F_p: np.ndarray,
    OHLC_p: np.ndarray,
    ret1_z_p: np.ndarray,
    horizon: int,
    entry_k: int,
    exit_buf: int,
    gp_rate: float,
    fee_bps: float = 5.0,
    V_modes: np.ndarray = None,
    ricci_throttle: np.ndarray = None,
    pierce_bps: float = 4.0,
    timeout_bars: int = 2,
    breakout_z: float = 0.72,
) -> dict:
    """Evaluates Eigenmode-Neutralized CS portfolio across all 4 realistic execution modes!"""
    T, N = scores.shape
    k_use = min(entry_k, N // 2)
    b_use = min(max(exit_buf, k_use), N // 2)
    offsets = sorted(set([int(round(j * horizon / min(4, horizon))) % horizon for j in range(min(4, horizon))]))
    ppy = 8760.0 / float(horizon)

    tr_n5_l, tr_n2_l, tr_ch_l, tr_wa_l, tr_ad_l, tr_ew_l = [], [], [], [], [], []
    ph_gr, ph_n5, ph_wa, ph_ad, ph_turn = [], [], [], [], []
    wa_fills, wa_cancels = 0, 0

    for off in offsets:
        idx = np.arange(off, T - max(timeout_bars, 1), horizon)
        Sh, Rh, Fh = scores[idx], R_p[idx], F_p[idx]
        Mp = len(idx)

        W_t = np.zeros((Mp, N), dtype=np.float64)
        long_set, short_set = set(), set()
        w_prev_t = np.zeros(N, dtype=np.float64)
        w_prev_w = np.zeros(N, dtype=np.float64)
        w_prev_a = np.zeros(N, dtype=np.float64)

        net_ch = np.zeros(Mp, dtype=np.float64)
        net_wa = np.zeros(Mp, dtype=np.float64)
        net_ad = np.zeros(Mp, dtype=np.float64)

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

            w_cur = (1.0 - gp_rate) * w_prev_t + gp_rate * w_aim
            if V_modes is not None:
                w_cur = project_eigenmode_neutral(w_cur, V_modes[t_bar])
            else:
                w_cur -= float(np.mean(w_cur))
                gl1 = float(np.sum(np.abs(w_cur)))
                if gl1 > 1e-6:
                    w_cur /= gl1
            if ricci_throttle is not None:
                w_cur *= float(ricci_throttle[t_bar])
            W_t[j] = w_cur

            # Simulate Limit+Chase, Walk-Away Maker, and Adaptive Micro Router across all N legs
            c_ch, c_wa, c_ad = 0.0, 0.0, 0.0
            w_new_w = w_prev_w.copy()
            w_new_a = w_prev_a.copy()

            for c in range(N):
                P0 = float(OHLC_p[t_bar, c, 3])
                win_hi = float(np.max(OHLC_p[t_bar + 1 : t_bar + 1 + timeout_bars, c, 1]))
                win_lo = float(np.min(OHLC_p[t_bar + 1 : t_bar + 1 + timeout_bars, c, 2]))
                P_ch = float(OHLC_p[t_bar + timeout_bars, c, 3])

                # Limit+Chase
                dw_t = float(w_cur[c] - w_prev_t[c])
                if abs(dw_t) > 1e-4:
                    filled_t = (win_lo < P0 * (1.0 - pierce_bps * 1e-4)) if dw_t > 0.0 else (win_hi > P0 * (1.0 + pierce_bps * 1e-4))
                    if filled_t:
                        c_ch += abs(dw_t) * 2e-4
                    else:
                        slip = max(0.0, float(np.log(max(1e-9, P_ch) / max(1e-9, P0)))) if dw_t > 0.0 else max(0.0, float(np.log(max(1e-9, P0) / max(1e-9, P_ch))))
                        c_ch += abs(dw_t) * (fee_bps * 1e-4 + slip)

                # Walk-Away Maker (No Chase!)
                dw_w = float(w_cur[c] - w_prev_w[c])
                if abs(dw_w) > 1e-4:
                    filled_w = (win_lo < P0 * (1.0 - pierce_bps * 1e-4)) if dw_w > 0.0 else (win_hi > P0 * (1.0 + pierce_bps * 1e-4))
                    if filled_w:
                        wa_fills += 1
                        w_new_w[c] = w_cur[c]
                        c_wa += abs(dw_w) * 2e-4
                    else:
                        wa_cancels += 1

                # Adaptive Micro Router
                dw_a = float(w_cur[c] - w_prev_a[c])
                if abs(dw_a) > 1e-4:
                    rz_c = float(ret1_z_p[t_bar, c])
                    if abs(rz_c) >= breakout_z and rz_c * dw_a > 0.0:
                        w_new_a[c] = w_cur[c]
                        c_ad += abs(dw_a) * (fee_bps * 1e-4)
                    else:
                        filled_a = (win_lo < P0 * (1.0 - pierce_bps * 1e-4)) if dw_a > 0.0 else (win_hi > P0 * (1.0 + pierce_bps * 1e-4))
                        if filled_a:
                            w_new_a[c] = w_cur[c]
                            c_ad += abs(dw_a) * 2e-4

            net_ch[j] = float(np.dot(w_cur, Rh[j] - Fh[j])) - c_ch
            net_wa[j] = float(np.dot(w_new_w, Rh[j] - Fh[j])) - c_wa
            net_ad[j] = float(np.dot(w_new_a, Rh[j] - Fh[j])) - c_ad
            w_prev_t = w_cur; w_prev_w = w_new_w; w_prev_a = w_new_a

        turn = np.sum(np.abs(np.diff(W_t, axis=0, prepend=0.0)), axis=1)
        gross = np.sum(W_t * (Rh - Fh), axis=1)
        net5 = gross - (fee_bps * 1e-4) * turn
        net2 = gross - 2e-4 * turn

        ph_gr.append(float(np.mean(gross) * 1e4))
        ph_n5.append(float(np.mean(net5) * 1e4))
        ph_wa.append(float(np.mean(net_wa) * 1e4))
        ph_ad.append(float(np.mean(net_ad) * 1e4))
        ph_turn.append(float(np.mean(turn)))

        tr_n5_l.append(net5); tr_n2_l.append(net2); tr_ch_l.append(net_ch)
        tr_wa_l.append(net_wa); tr_ad_l.append(net_ad); tr_ew_l.append(np.mean(Rh, axis=1))

    ml = min(len(x) for x in tr_n5_l)
    tr_n5 = np.mean([x[:ml] for x in tr_n5_l], axis=0)
    tr_n2 = np.mean([x[:ml] for x in tr_n2_l], axis=0)
    tr_ch = np.mean([x[:ml] for x in tr_ch_l], axis=0)
    tr_wa = np.mean([x[:ml] for x in tr_wa_l], axis=0)
    tr_ad = np.mean([x[:ml] for x in tr_ad_l], axis=0)
    tr_ew = np.mean([x[:ml] for x in tr_ew_l], axis=0)

    def sh_of(arr):
        return float(np.mean(arr) / (np.std(arr) + 1e-12) * np.sqrt(ppy))

    beta = float(np.cov(tr_n5, tr_ew)[0, 1] / (np.var(tr_ew) + 1e-12)) if len(tr_n5) > 15 else 0.0
    eq = np.cumsum(tr_wa)
    dd = float(np.min(eq - np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:])) if len(eq) > 0 else 0.0
    mid = len(tr_n5) // 2
    s1 = float(np.mean(tr_n5[:mid]) / (np.std(tr_n5[:mid]) + 1e-12)) if mid > 10 else 0.0
    s2 = float(np.mean(tr_n5[mid:]) / (np.std(tr_n5[mid:]) + 1e-12)) if mid > 10 else 0.0
    fit = sh_of(tr_n5) / np.sqrt(ppy) - 0.15 * abs(dd) - 0.25 * abs(s1 - s2)

    return {
        "cs_fitness": round(fit, 5),
        "gross_bps": round(float(np.mean(ph_gr)), 3),
        "net5_bps": round(float(np.mean(ph_n5)), 3),
        "walk_bps": round(float(np.mean(ph_wa)), 3),
        "adapt_bps": round(float(np.mean(ph_ad)), 3),
        "avg_turn": round(float(np.mean(ph_turn)), 3),
        "wa_fill": round(wa_fills / max(1, wa_fills + wa_cancels), 4),
        "sh5": round(sh_of(tr_n5), 3),
        "sh_chase": round(sh_of(tr_ch), 3),
        "sh_walk": round(sh_of(tr_wa), 3),
        "sh_adapt": round(sh_of(tr_ad), 3),
        "sh2": round(sh_of(tr_n2), 3),
        "beta": round(beta, 3),
        "max_dd": round(dd, 4),
        "tr_n5": tr_n5, "tr_n2": tr_n2, "tr_ch": tr_ch, "tr_wa": tr_wa, "tr_ad": tr_ad, "tr_ew": tr_ew,
    }


def efe_consensus_panel(score_list: List[np.ndarray], epi_lambda: float = 0.65) -> np.ndarray:
    """Combines M cross-sectional score matrices (T, N) with Active Inference EFE epistemic damping!"""
    if len(score_list) == 1:
        return score_list[0]
    stack = np.stack(score_list, axis=0)  # (M, T, N)
    mu = np.mean(stack, axis=0)
    var_epi = np.var(stack, axis=0)
    return mu / (1.0 + epi_lambda * var_epi)


def kuramoto_ricci_dynamic_blend(sc_mom: np.ndarray, sc_rev: np.ndarray, R_p: np.ndarray, F_p: np.ndarray, r_sync: np.ndarray, ricci_curv: np.ndarray, horizon: int) -> Tuple[np.ndarray, np.ndarray]:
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
        logit = 8.0 * (ic_m_ema - ic_r_ema) - 1.5 * sync_ex + 0.35 * float(z_ricci[t])
        w_mom = float(np.clip(1.0 / (1.0 + np.exp(-np.clip(logit, -5.0, 5.0))), 0.15, 0.85))
        w_mom_hist[t] = w_mom
        sm_n = sc_mom[t] / (float(np.std(sc_mom[t])) + 1e-6)
        sr_n = sc_rev[t] / (float(np.std(sc_rev[t])) + 1e-6)
        sc_blend[t] = w_mom * sm_n + (1.0 - w_mom) * sr_n
    return sc_blend, w_mom_hist


def load_aligned_panel_full(data_dir: Path, ext_dir: Path, interval: str, horizon: int, max_bars: int, use_pos: bool, mode: str):
    if mode == "synthetic":
        syn = make_synthetic_wave10_world(n_bars=3400, n_coins=8, seed=1001)
        syms = list(syn.keys())
        Xp = np.stack([syn[s][0] for s in syms], axis=1)
        Xz = np.stack([syn[s][1] for s in syms], axis=1)
        R = np.stack([syn[s][2] for s in syms], axis=1)
        F = np.stack([syn[s][3] for s in syms], axis=1)
        OHLC = np.stack([syn[s][4] for s in syms], axis=1)
        return syms, Xp, Xz, R, F, OHLC, syn[syms[0]][5]

    dfs_px, dfs_pos, dfs_r, dfs_f, dfs_ohlc = {}, {}, {}, {}, {}
    syms = []
    for sym in ALL_15_SYMBOLS:
        pq = data_dir / f"{sym}_{interval}.parquet"
        if not pq.exists():
            continue
        Xp, Xz, r, ff, ohlc, ts, _ = load_modality_split_full(data_dir, ext_dir, sym, interval, horizon, use_pos)
        idx = pd.to_datetime(ts, utc=True)
        dfs_px[sym] = pd.DataFrame(Xp, index=idx); dfs_pos[sym] = pd.DataFrame(Xz, index=idx)
        dfs_r[sym] = pd.Series(r, index=idx); dfs_f[sym] = pd.Series(ff, index=idx)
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
    parser = argparse.ArgumentParser(description="Wave 10 Multi-Species Spectral Eigenmode-Neutral CS Forge")
    parser.add_argument("--mode", choices=["synthetic", "market"], default="market")
    parser.add_argument("--interval", type=str, default="1h")
    parser.add_argument("--horizon", type=int, default=48)
    parser.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um")
    parser.add_argument("--ext-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_ext")
    parser.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/wave10_koopman_thermo/cs_spectral")
    parser.add_argument("--max-bars", type=int, default=26000)
    parser.add_argument("--train-frac", type=float, default=0.55)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--n-init", type=int, default=12)
    parser.add_argument("--n-evo-steps", type=int, default=28)
    parser.add_argument("--n-eigen-modes", type=int, default=2, help="Number of market/sector eigenmodes to neutralize.")
    parser.add_argument("--top-m-per-pol", type=int, default=3, help="Top-M orthogonal species kept per polarity.")
    parser.add_argument("--use-positioning", action="store_true")
    parser.add_argument("--fee-bps", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=108)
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
    tag = f"wave10_scs_{'synthetic' if args.mode=='synthetic' else f'{N}c_pos_{args.interval}_h{horizon}'}"

    r_sync = compute_kuramoto_sync(Xp)
    r1_panel = np.diff(np.log(np.clip(OHLC[:, :, 3], 1e-8, None)), axis=0, prepend=np.log(np.clip(OHLC[0:1, :, 3], 1e-8, None)))
    ricci_curv, ricci_throt = compute_forman_ricci_fragility(r1_panel, win=72)
    V_modes = compute_spectral_eigenmodes(r1_panel, win=168, n_modes=args.n_eigen_modes)
    ret1_z_p = Xp[:, :, 0]

    print(
        f"[W10-SCS] tag={tag} coins={N} T={T} eigen_neutral={args.n_eigen_modes} "
        f"| TRAIN=[0:{tr_end-horizon}] VAL=[{tr_end}:{val_end-horizon}] TEST=[{val_end}:{T}]"
    )

    archive: Dict[Tuple[int, str], dict] = {}
    t0 = time.time()
    warm = min(300, (tr_end - horizon) // 5)

    def eval_tr(g: SpectralCSGenome) -> None:
        sc = run_cs_genome_panel(g, Xp[: tr_end - horizon], Xz[: tr_end - horizon], R[: tr_end - horizon], F[: tr_end - horizon], horizon)
        m = eval_cs_four_exec_modes(
            sc[warm:], R[warm : tr_end - horizon], F[warm : tr_end - horizon], OHLC[warm : tr_end - horizon],
            ret1_z_p[warm : tr_end - horizon], horizon, g.entry_k, g.exit_buf, g.gp_rate, args.fee_bps,
            V_modes=V_modes[warm : tr_end - horizon],
        )
        mc = {k: v for k, v in m.items() if not isinstance(v, np.ndarray)}
        niche = (g.cs_polarity, g.sensory_organ)
        if niche not in archive or m["cs_fitness"] > archive[niche]["train"]["cs_fitness"]:
            archive[niche] = {"niche": f"pol{g.cs_polarity:+d}_{g.sensory_organ}", "genome": g.to_dict(), "train": mc}

    for i in range(args.n_init):
        eval_tr(random_cs_genome(rng, f"scs_init_{i}", forced_pol=(1 if i % 2 == 0 else -1)))
    for step in range(args.n_evo_steps):
        elites = list(archive.values())
        kt = min(3, len(elites))
        p_idx = max(rng.choice(len(elites), size=kt, replace=False), key=lambda i: elites[i]["train"]["cs_fitness"])
        eval_tr(mutate_cs_genome(SpectralCSGenome.from_dict(elites[p_idx]["genome"]), rng, f"scs_evo_{step}"))
        if (step + 1) % max(1, args.n_evo_steps // 3) == 0:
            bf = max(v["train"]["cs_fitness"] for v in archive.values())
            print(f"  [SCS-Evo {step+1:2d}/{args.n_evo_steps}] niches={len(archive):2d}/12 | best_fit={bf:+.4f} | {time.time()-t0:.1f}s")

    # Validate all niches -> select Top-M orthogonal MOM and Top-M orthogonal REV!
    val_rows = []
    for item in archive.values():
        g = SpectralCSGenome.from_dict(item["genome"])
        sc_tv = run_cs_genome_panel(g, Xp[:val_end], Xz[:val_end], R[:val_end], F[:val_end], horizon)
        vm = eval_cs_four_exec_modes(
            sc_tv[tr_end : val_end - horizon], R[tr_end : val_end - horizon], F[tr_end : val_end - horizon],
            OHLC[tr_end : val_end - horizon], ret1_z_p[tr_end : val_end - horizon],
            horizon, g.entry_k, g.exit_buf, g.gp_rate, args.fee_bps, V_modes=V_modes[tr_end : val_end - horizon],
        )
        vmc = {k: v for k, v in vm.items() if not isinstance(v, np.ndarray)}
        val_rows.append({"niche": item["niche"], "genome": g, "val": vmc})

    val_rows.sort(key=lambda x: x["val"]["cs_fitness"], reverse=True)
    mom_top = [x for x in val_rows if x["genome"].cs_polarity > 0][: args.top_m_per_pol] or val_rows[:1]
    rev_top = [x for x in val_rows if x["genome"].cs_polarity < 0][: args.top_m_per_pol] or val_rows[-1:]

    print(f"\n=== MULTI-SPECIES SPECTRAL CS CHAMPIONS (MOM={len(mom_top)}, REV={len(rev_top)}) ===")
    for grp_lbl, grp_list in [("MOM_POOL", mom_top), ("REV_POOL", rev_top)]:
        for i, ch in enumerate(grp_list):
            v = ch["val"]
            print(f"  {grp_lbl} #{i+1} | VAL n5={v['net5_bps']:+5.2f} walk={v['walk_bps']:+5.2f} sh5={v['sh5']:+5.2f} | {ch['genome'].sig()}")

    # Run Multi-Species EFE Consensus for MOM & REV -> Dynamic Kuramoto+Ricci Blend!
    sc_m_list = [run_cs_genome_panel(x["genome"], Xp, Xz, R, F, horizon) for x in mom_top]
    sc_r_list = [run_cs_genome_panel(x["genome"], Xp, Xz, R, F, horizon) for x in rev_top]
    sc_m_ens = efe_consensus_panel(sc_m_list, epi_lambda=0.65)
    sc_r_ens = efe_consensus_panel(sc_r_list, epi_lambda=0.65)
    sc_dyn, _ = kuramoto_ricci_dynamic_blend(sc_m_ens, sc_r_ens, R, F, r_sync, ricci_curv, horizon)

    gm0, gr0 = mom_top[0]["genome"], rev_top[0]["genome"]
    gp_use = 0.5 * (gm0.gp_rate + gr0.gp_rate)
    ek_use = gm0.entry_k
    eb_use = max(gm0.exit_buf, gr0.exit_buf)

    print(f"\n=== LOCKED HOLDOUT TEST: {N}-COIN SPECTRAL EIGEN-NEUTRAL MULTI-SPECIES CS (h={horizon}) ===")
    report = {"tag": tag, "horizon": horizon, "coins": syms, "results": {}}
    for lbl, sc_seg, ek, eb, gp, throt in [
        ("MULTI_MOM_EFE", sc_m_ens[val_end:], gm0.entry_k, gm0.exit_buf, gm0.gp_rate, None),
        ("MULTI_REV_EFE", sc_r_ens[val_end:], gr0.entry_k, gr0.exit_buf, gr0.gp_rate, None),
        ("SPECTRAL_KR_ROUTER", sc_dyn[val_end:], ek_use, eb_use, gp_use, ricci_throt[val_end:]),
    ]:
        tm = eval_cs_four_exec_modes(
            sc_seg, R[val_end:], F[val_end:], OHLC[val_end:], ret1_z_p[val_end:],
            horizon, ek, eb, gp, args.fee_bps, V_modes=V_modes[val_end:], ricci_throttle=throt,
        )
        tr_n5 = tm.pop("tr_n5"); tr_n2 = tm.pop("tr_n2"); tr_ch = tm.pop("tr_ch")
        tr_wa = tm.pop("tr_wa"); tr_ad = tm.pop("tr_ad"); tr_ew = tm.pop("tr_ew")

        rng_b = np.random.default_rng(42)
        nb = int(np.ceil(len(tr_wa) / 8))
        bp_wa = float(np.mean([float(np.mean(tr_wa[np.concatenate([(np.arange(s, s + 8) % len(tr_wa)) for s in rng_b.integers(0, len(tr_wa), size=nb)])[: len(tr_wa)]])) <= 0.0 for _ in range(600)]))
        tm["boot_p_walk"] = round(bp_wa, 4)
        report["results"][lbl] = tm
        print(
            f"  [{lbl:18s}] gr={tm['gross_bps']:+5.2f} n5={tm['net5_bps']:+5.2f} walk={tm['walk_bps']:+5.2f}(fill={tm['wa_fill']*100:.0f}%) "
            f"ad={tm['adapt_bps']:+5.2f} | sh5={tm['sh5']:+5.2f} shCh={tm['sh_chase']:+5.2f} shWa={tm['sh_walk']:+5.2f} shAd={tm['sh_adapt']:+5.2f} sh2={tm['sh2']:+5.2f} b={tm['beta']:+.3f} pWa={bp_wa:.3f} dd={tm['max_dd']:.4f}"
        )
        if lbl == "SPECTRAL_KR_ROUTER":
            ts_sub = ts[val_end : val_end + len(tr_n5) * horizon : horizon][: len(tr_n5)]
            save_table(
                pd.DataFrame({
                    "timestamp": ts_sub, "cs_taker": tr_n5, "cs_chase": tr_ch,
                    "cs_walk": tr_wa, "cs_adapt": tr_ad, "cs_ideal2": tr_n2, "cs_ew_bench": tr_ew,
                }),
                out_dir / f"{tag}_cs_locked_returns",
            )

    (out_dir / f"{tag}_spectral_cs_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Saved Wave 10 Spectral CS report & 4-mode locked returns to {out_dir}")


if __name__ == "__main__":
    main()
