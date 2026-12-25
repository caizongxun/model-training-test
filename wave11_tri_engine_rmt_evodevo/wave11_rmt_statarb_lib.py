"""
Wave 11 Core Library (Cross-Disciplinary Edition):
  1) RMT Marchenko-Pastur Eigenmode Denoising + DSR & CSCV PBO Ledger
  2) Greedy Basket Decorrelation + Kalman-OU Posterior Precision Filter + Level-2 Levy Area
  3) NEW: Seismic Cascade Taker-Ratio Variance Compression Invariant
  4) NEW: Algebraic Topology Persistent Homology (H0 MST Persistence + Multi-Scale Euler Profile)
  5) NEW: Theoretical Ecology Chaotic Causality (S-Map Nonlinearity Index & TDCCM Lead-Lag)
  6) Fast 14-Day EWMA Target-Vol Calibration & Honest 5.0 bps Immediate Taker Primary Standard
===============================================================================================
Pure Python / NumPy / SciPy (ZERO Backprop).
"""
from collections import deque
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.stats import norm

ELITE_ORGANS = [
    "LINDBLAD_QUBIT",
    "TROPICAL_DUAL",
    "PADIC_TREE",
    "FRACTIONAL_MEM",
    "LIE_HOLONOMY",
    "KOOPMAN_EDMD",
]
COUPLING_OPS = ["DIFF", "GATE", "RESIDUAL", "PRODUCT"]
MEMORY_MODES = ["POWER_LAW_FRAC", "PREISACH_HYST", "EXP_FAST_SLOW", "STOCHASTIC_RESET"]
GATE_TYPES = ["ENTROPY_GATE", "MASS_GATE", "STICK_SLIP", "POLARIZATION", "THERMO_TUR_GATE"]
PLASTICITY_LAWS = ["PRED_CODING_PREC", "DEADZONE_HEBBIAN", "METAPLASTIC_BF", "ONLINE_RLS"]

CONT_BOUNDS = {
    "infant_bars": (300.0, 2000.0),
    "prune_frac": (0.18, 0.72),
    "myelin_factor": (0.12, 0.70),
    "reopen_z": (1.6, 4.4),
    "leak": (0.04, 0.50),
    "gain": (0.22, 1.25),
    "theta": (0.02, 0.80),
    "log10_lr": (-2.4, -0.90),
    "deadzone_bps": (4.0, 32.0),
    "asym_alpha": (0.10, 0.90),
    "gp_rate": (0.20, 0.65),
    "clock_warp": (0.00, 1.00),
}
CONT_KEYS = list(CONT_BOUNDS.keys())


@dataclass
class CorticalThermoGenome:
    genome_id: str
    sensory_organ: str
    assoc_organ: str
    coupling_op: str
    memory_mode: str
    gate_type: str
    plasticity_law: str
    infant_bars: int
    prune_frac: float
    myelin_factor: float
    reopen_z: float
    leak: float
    gain: float
    theta: float
    lr_infant: float
    deadzone_bps: float
    asym_alpha: float
    gp_rate: float
    clock_warp: float = 0.35
    seed: int = 42

    def structural_signature(self) -> str:
        return (
            f"{self.sensory_organ}+{self.coupling_op}({self.assoc_organ})"
            f"|{self.memory_mode}|{self.gate_type}|{self.plasticity_law}"
            f"|th={self.theta:.2f}|pr={self.prune_frac:.2f}|gp={self.gp_rate:.2f}|cw={self.clock_warp:.2f}"
        )

    def to_cont_vec(self) -> np.ndarray:
        vals = {
            "infant_bars": float(self.infant_bars), "prune_frac": self.prune_frac,
            "myelin_factor": self.myelin_factor, "reopen_z": self.reopen_z,
            "leak": self.leak, "gain": self.gain, "theta": self.theta,
            "log10_lr": float(np.log10(max(1e-4, self.lr_infant))),
            "deadzone_bps": self.deadzone_bps, "asym_alpha": self.asym_alpha,
            "gp_rate": self.gp_rate, "clock_warp": self.clock_warp,
        }
        return np.array(
            [np.clip((vals[k] - CONT_BOUNDS[k][0]) / (CONT_BOUNDS[k][1] - CONT_BOUNDS[k][0]), 0.0, 1.0) for k in CONT_KEYS],
            dtype=np.float64,
        )

    def with_cont_vec(self, u_vec: np.ndarray, gid: str) -> "CorticalThermoGenome":
        uc = np.clip(u_vec, 0.0, 1.0); d = asdict(self); d["genome_id"] = gid
        for idx, k in enumerate(CONT_KEYS):
            lo, hi = CONT_BOUNDS[k]; val = float(lo + uc[idx] * (hi - lo))
            if k == "infant_bars": d["infant_bars"] = int(round(val))
            elif k == "log10_lr": d["lr_infant"] = float(10.0 ** val)
            else: d[k] = val
        return CorticalThermoGenome(**d)

    def to_dict(self) -> dict:
        d = asdict(self); d["signature"] = self.structural_signature(); return d

    @classmethod
    def from_dict(cls, d: dict) -> "CorticalThermoGenome":
        fields = {}
        for k in cls.__dataclass_fields__.keys():
            if k in d: fields[k] = d[k]
            elif k == "clock_warp": fields[k] = 0.0
        return cls(**fields)


def random_genome(rng: np.random.Generator, gid: str, forced_organ: Optional[str] = None, theta_hint: Optional[float] = None) -> CorticalThermoGenome:
    s_org = forced_organ if forced_organ is not None else str(rng.choice(ELITE_ORGANS))
    a_org = str(rng.choice([o for o in ELITE_ORGANS if o != s_org]))
    th = float(theta_hint) if theta_hint is not None else float(rng.uniform(0.05, 0.76))
    return CorticalThermoGenome(
        genome_id=gid, sensory_organ=s_org, assoc_organ=a_org,
        coupling_op=str(rng.choice(COUPLING_OPS, p=[0.50, 0.20, 0.16, 0.14])),
        memory_mode=str(rng.choice(MEMORY_MODES, p=[0.35, 0.22, 0.20, 0.23])),
        gate_type=str(rng.choice(GATE_TYPES, p=[0.18, 0.18, 0.18, 0.20, 0.26])),
        plasticity_law=str(rng.choice(PLASTICITY_LAWS)),
        infant_bars=int(rng.choice([450, 750, 1100, 1500])),
        prune_frac=float(rng.uniform(0.25, 0.65)), myelin_factor=float(rng.uniform(0.16, 0.58)),
        reopen_z=float(rng.uniform(2.0, 3.8)), leak=float(rng.uniform(0.05, 0.38)),
        gain=float(rng.uniform(0.30, 0.98)), theta=th,
        lr_infant=float(10.0 ** rng.uniform(-2.1, -1.0)), deadzone_bps=float(rng.uniform(6.0, 26.0)),
        asym_alpha=float(rng.uniform(0.15, 0.85)), gp_rate=float(rng.uniform(0.22, 0.58)),
        clock_warp=float(rng.uniform(0.0, 0.90)), seed=int(rng.integers(1, 10000)),
    )


def mutate_genome(parent: CorticalThermoGenome, rng: np.random.Generator, gid: str, structural_prob: float = 0.42, sigma_cont: float = 0.13) -> CorticalThermoGenome:
    d = asdict(parent); d["genome_id"] = gid
    if rng.random() < structural_prob:
        pick = str(rng.choice(["sensory", "assoc", "coupling", "memory", "gate", "plasticity"]))
        if pick == "sensory":
            d["sensory_organ"] = str(rng.choice(ELITE_ORGANS))
            if d["assoc_organ"] == d["sensory_organ"]: d["assoc_organ"] = str(rng.choice([o for o in ELITE_ORGANS if o != d["sensory_organ"]]))
        elif pick == "assoc": d["assoc_organ"] = str(rng.choice([o for o in ELITE_ORGANS if o != d["sensory_organ"]]))
        elif pick == "coupling": d["coupling_op"] = str(rng.choice(COUPLING_OPS))
        elif pick == "memory": d["memory_mode"] = str(rng.choice(MEMORY_MODES))
        elif pick == "gate": d["gate_type"] = str(rng.choice(GATE_TYPES))
        else: d["plasticity_law"] = str(rng.choice(PLASTICITY_LAWS))
    base = CorticalThermoGenome(**d)
    return base.with_cont_vec(base.to_cont_vec() + rng.normal(0.0, sigma_cont, size=len(CONT_KEYS)), gid=gid)


def crossover_genomes(p1: CorticalThermoGenome, p2: CorticalThermoGenome, rng: np.random.Generator, gid: str) -> CorticalThermoGenome:
    s_org = p1.sensory_organ if rng.random() < 0.5 else p2.sensory_organ
    a_org = p2.sensory_organ if (rng.random() < 0.5 and p2.sensory_organ != s_org) else (p1.assoc_organ if p1.assoc_organ != s_org else p2.assoc_organ)
    if a_org == s_org: a_org = str(rng.choice([o for o in ELITE_ORGANS if o != s_org]))
    w_b = float(rng.uniform(0.25, 0.75))
    proto = CorticalThermoGenome(
        genome_id=gid, sensory_organ=s_org, assoc_organ=a_org,
        coupling_op=p1.coupling_op if rng.random() < 0.5 else p2.coupling_op,
        memory_mode=p1.memory_mode if rng.random() < 0.5 else p2.memory_mode,
        gate_type=p1.gate_type if rng.random() < 0.5 else p2.gate_type,
        plasticity_law=p1.plasticity_law if rng.random() < 0.5 else p2.plasticity_law,
        infant_bars=p1.infant_bars, prune_frac=p1.prune_frac, myelin_factor=p1.myelin_factor,
        reopen_z=p1.reopen_z, leak=p1.leak, gain=p1.gain, theta=p1.theta,
        lr_infant=p1.lr_infant, deadzone_bps=p1.deadzone_bps, asym_alpha=p1.asym_alpha,
        gp_rate=p1.gp_rate, clock_warp=p1.clock_warp, seed=p1.seed,
    )
    return proto.with_cont_vec(w_b * p1.to_cont_vec() + (1.0 - w_b) * p2.to_cont_vec(), gid=gid)


def save_table(df: pd.DataFrame, path_no_ext: Path) -> None:
    try: df.to_parquet(path_no_ext.with_suffix(".parquet"), index=False)
    except ImportError: df.to_csv(path_no_ext.with_suffix(".csv"), index=False)


# ==============================================================================
# NEW DOMAIN 1: Seismic Cascade Taker-Ratio Variance Compression Invariant
# ==============================================================================
def compute_taker_var_compression(imb_panel: np.ndarray, short_win: int = 12, long_win: int = 168) -> Tuple[np.ndarray, np.ndarray]:
    """
    Seismic Cascade Precursor Invariant (2026 Crypto Liquidation Cascade Study):
      Computes cross-asset mean Taker-Ratio variance compression ratio:
        C_t = mean_c [ Var_{12h}(imb_c) / (Var_{168h}(imb_c) + eps) ]
      Abnormal compression (C_t << 1.0, z < -1.2) signals endogenous leverage buildup
      prior to forced liquidation cascades!
    Returns:
      comp_ratio (T,): raw compression ratio
      throttle   (T,): causal leverage throttle in [0.60, 1.0]
    """
    df = pd.DataFrame(imb_panel)
    v_s = df.rolling(short_win, min_periods=4).var().bfill()
    v_l = df.rolling(long_win, min_periods=24).var().clip(lower=1e-6).bfill()
    comp = (v_s / v_l).mean(axis=1).to_numpy(dtype=np.float64)
    s = pd.Series(comp)
    z_c = (comp - s.rolling(360, min_periods=48).mean().bfill().to_numpy()) / s.rolling(360, min_periods=48).std().clip(lower=1e-4).bfill().to_numpy()
    # Strong downward variance compression (z_c < -1.2) triggers preemptive throttle
    stress = np.maximum(0.0, -z_c - 1.2)
    throttle = np.clip(1.0 - 0.18 * stress, 0.60, 1.0)
    return comp, throttle


# ==============================================================================
# NEW DOMAIN 2: Algebraic Topology — Persistent Homology (H0 MST + Euler Profile)
# ==============================================================================
def compute_persistent_homology_euler(r1_panel: np.ndarray, win: int = 168) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Algebraic Topology Multi-Scale Vietoris-Rips Filtration (2025-2026 TDA Finance):
      On the rolling N-coin correlation distance matrix D_{ij} = sqrt(2*(1 - rho_{ij})),
      computes:
        1) H0 Total Persistence Norm = sum of edge lengths in the Minimum Spanning Tree
           (exact 0-dimensional persistent homology barcode sum!). Collapses sharply
           when all assets lock into a single topological cluster during crises.
        2) Multi-Scale Euler Characteristic Profile Area: integrates
           chi(eps) = V - E(eps) + F_triangles(eps) across eps in [0.4, 0.6, 0.8, 1.0].
      Returns (h0_norm, euler_area, topo_throttle in [0.60, 1.0]).
    """
    T, N = r1_panel.shape
    h0_arr = np.ones(T, dtype=np.float64) * float(N - 1)
    euler_arr = np.zeros(T, dtype=np.float64)
    eps_grid = [0.45, 0.65, 0.85, 1.05]
    step = 12
    last_h0, last_eu = float(N - 1), 0.0

    for t in range(T):
        if t >= win and (t - win) % step == 0:
            sub = r1_panel[t - win : t]
            if np.all(np.std(sub, axis=0) > 1e-9):
                C = np.corrcoef(sub.T)
                if np.all(np.isfinite(C)):
                    D = np.sqrt(np.clip(2.0 * (1.0 - C), 0.0, 4.0))
                    np.fill_diagonal(D, 0.0)
                    mst = minimum_spanning_tree(D)
                    last_h0 = float(mst.sum())
                    # Multi-scale Euler Characteristic chi(eps) = N - E(eps) + Triangles(eps)
                    chi_vals = []
                    for eps in eps_grid:
                        A = ((D > 0.0) & (D <= eps)).astype(np.float64)
                        n_edges = 0.5 * float(np.sum(A))
                        n_tri = float(np.trace(A @ A @ A)) / 6.0
                        chi_vals.append(float(N) - n_edges + n_tri)
                    last_eu = float(np.mean(chi_vals))
        h0_arr[t] = last_h0
        euler_arr[t] = last_eu

    s_h0 = pd.Series(h0_arr)
    z_h0 = (h0_arr - s_h0.rolling(360, min_periods=48).mean().bfill().to_numpy()) / s_h0.rolling(360, min_periods=48).std().clip(lower=1e-4).bfill().to_numpy()
    # Sharp H0 topological collapse (z_h0 < -1.5) signals global phase-locking crisis
    topo_throttle = np.clip(1.0 - 0.16 * np.maximum(0.0, -z_h0 - 1.5), 0.60, 1.0)
    return h0_arr, euler_arr, topo_throttle


# ==============================================================================
# NEW DOMAIN 3: Theoretical Ecology — S-Map Nonlinearity Index (Chaotic Regime)
# ==============================================================================
def compute_smap_nonlinearity_index(btc_ret: np.ndarray, win: int = 168, emb_dim: int = 3) -> np.ndarray:
    """
    Theoretical Ecology S-Map Nonlinearity Test (Sugihara / TDCCM, 2025):
      Embeds BTC returns into Takens' delay coordinates E=3 and compares out-of-sample
      one-step prediction error of linear map (theta=0) vs state-dependent nonlinear
      S-Map (theta=2.0) on rolling windows.
      Returns `nl_score` in [-1, +1]: positive => nonlinear/chaotic regime (favor Engine A
      non-linear physics organs); negative/zero => linear regime (favor Engine B/C StatArb).
    """
    T = len(btc_ret)
    nl_arr = np.zeros(T, dtype=np.float64)
    step = 24
    last_nl = 0.0

    for t in range(win + emb_dim + 2, T):
        if (t - win) % step == 0:
            y_seg = btc_ret[t - win : t]
            M = win - emb_dim
            if M < 24:
                continue
            X_emb = np.column_stack([y_seg[emb_dim - 1 - k : win - 1 - k] for k in range(emb_dim)])
            y_tgt = y_seg[emb_dim:]
            # Evaluate on last 16 points causally using preceding points as library
            n_eval = 16
            X_lib, y_lib = X_emb[:-n_eval], y_tgt[:-n_eval]
            X_ev, y_ev = X_emb[-n_eval:], y_tgt[-n_eval:]
            X_lib_b = np.hstack([np.ones((len(X_lib), 1)), X_lib])
            X_ev_b = np.hstack([np.ones((len(X_ev), 1)), X_ev])

            # Linear fit (theta=0)
            w_lin = np.linalg.lstsq(X_lib_b, y_lib, rcond=None)[0]
            err_lin = float(np.mean((y_ev - X_ev_b @ w_lin) ** 2))

            # Nonlinear S-Map (theta=2.0) local weighted ridge
            preds_nl = np.zeros(n_eval)
            for j in range(n_eval):
                dists = np.linalg.norm(X_lib - X_ev[j], axis=1)
                d_bar = float(np.mean(dists)) + 1e-8
                w_loc = np.exp(-2.0 * dists / d_bar)
                Xw = X_lib_b * w_loc[:, None]
                yw = y_lib * w_loc
                beta_loc = np.linalg.solve(Xw.T @ Xw + 1e-4 * np.eye(emb_dim + 1), Xw.T @ yw)
                preds_nl[j] = float(X_ev_b[j] @ beta_loc)
            err_nl = float(np.mean((y_ev - preds_nl) ** 2))
            last_nl = float(np.tanh(3.0 * (err_lin - err_nl) / (err_lin + 1e-9)))
        nl_arr[t] = last_nl
    return pd.Series(nl_arr).rolling(48, min_periods=4).mean().bfill().to_numpy(dtype=np.float64)


# ==============================================================================
# DSR, CSCV PBO, RMT Denoising, Greedy Decorrelation, Kalman-OU, Levy Area, Fast EWMA
# ==============================================================================
def compute_deflated_sharpe_ratio(returns: np.ndarray, n_trials: int, trial_sr_var: float = 0.02) -> float:
    r = np.asarray(returns, dtype=np.float64); r = r[np.isfinite(r)]; n = len(r)
    if n < 20 or np.std(r) < 1e-12: return 0.0
    sr = float(np.mean(r) / np.std(r)); z = (r - np.mean(r)) / np.std(r)
    skew = float(np.mean(z ** 3)); kurt = float(np.mean(z ** 4))
    nt = max(2, int(n_trials)); emc = 0.5772156649
    sr0 = np.sqrt(max(1e-6, trial_sr_var)) * ((1.0 - emc) * float(norm.ppf(1.0 - 1.0 / nt)) + emc * float(norm.ppf(1.0 - 1.0 / (nt * np.e))))
    denom = np.sqrt(max(1e-9, 1.0 - skew * sr + 0.25 * (kurt - 1.0) * (sr ** 2)))
    return float(norm.cdf((sr - sr0) * np.sqrt(n - 1.0) / denom))


def compute_cscv_pbo(trial_ret_mat: np.ndarray, n_blocks: int = 12, max_combos: int = 400, seed: int = 42) -> float:
    T, N = trial_ret_mat.shape
    if T < n_blocks * 4 or N < 2: return 0.5
    S = n_blocks if (n_blocks % 2 == 0) else (n_blocks - 1); blk_len = T // S
    blocks = [trial_ret_mat[i * blk_len : (i + 1) * blk_len] for i in range(S)]
    all_combos = list(combinations(range(S), S // 2))
    rng = np.random.default_rng(seed)
    combos = [all_combos[i] for i in rng.choice(len(all_combos), size=max_combos, replace=False)] if len(all_combos) > max_combos else all_combos
    under = 0
    for tr_idx in combos:
        tr_set = set(tr_idx); te_idx = [i for i in range(S) if i not in tr_set]
        R_tr = np.vstack([blocks[i] for i in tr_idx]); R_te = np.vstack([blocks[i] for i in te_idx])
        sr_tr = np.mean(R_tr, axis=0) / (np.std(R_tr, axis=0) + 1e-12)
        sr_te = np.mean(R_te, axis=0) / (np.std(R_te, axis=0) + 1e-12)
        if float(np.mean(sr_te <= sr_te[int(np.argmax(sr_tr))])) <= 0.50: under += 1
    return round(under / max(1, len(combos)), 4)


def compute_rmt_dynamic_eigenmodes(r1_panel: np.ndarray, win: int = 168, min_modes: int = 1, max_modes: int = 3) -> Tuple[List[np.ndarray], np.ndarray]:
    T, N = r1_panel.shape; mp_upper = (1.0 + np.sqrt(float(N) / float(max(N + 1, win)))) ** 2
    V_list: List[np.ndarray] = []; k_hist = np.ones(T, dtype=np.int64)
    cur_V = np.full((N, 1), 1.0 / np.sqrt(float(N))); cur_k = 1
    for t in range(T):
        if t >= win and (t - win) % 12 == 0:
            sub = r1_panel[t - win : t]
            if np.all(np.std(sub, axis=0) > 1e-9):
                C = np.corrcoef(sub.T)
                if np.all(np.isfinite(C)):
                    vals, vecs = np.linalg.eigh(C); vals = vals[::-1]; vecs = vecs[:, ::-1]
                    cur_k = int(np.clip(int(np.sum(vals > mp_upper)), min_modes, min(max_modes, max(1, N - 3))))
                    cur_V = vecs[:, :cur_k]
        V_list.append(cur_V); k_hist[t] = cur_k
    return V_list, k_hist


def project_eigenmode_neutral(w: np.ndarray, V_k: np.ndarray) -> np.ndarray:
    B = np.hstack([np.ones((len(w), 1)), V_k]); Q, _ = np.linalg.qr(B)
    w_proj = w - Q @ (Q.T @ w); w_proj -= float(np.mean(w_proj))
    l1 = float(np.sum(np.abs(w_proj)))
    return (w_proj / l1) if l1 > 1e-6 else np.zeros_like(w)


def greedy_decorrelated_basket(scores: np.ndarray, corr_mat: np.ndarray, k_use: int, lam_corr: float = 0.45) -> Tuple[List[int], List[int]]:
    N = len(scores); s_norm = (scores - float(np.mean(scores))) / (float(np.std(scores)) + 1e-6)
    longs, shorts = [], []
    for _ in range(k_use):
        bc, bv = -1, -1e9
        for c in range(N):
            if c in longs or c in shorts: continue
            val = float(s_norm[c]) - lam_corr * max(0.0, max([float(corr_mat[c, j]) for j in longs], default=0.0))
            if val > bv: bv, bc = val, c
        if bc >= 0: longs.append(bc)
    for _ in range(k_use):
        bc, bv = -1, -1e9
        for c in range(N):
            if c in longs or c in shorts: continue
            val = float(-s_norm[c]) - lam_corr * max(0.0, max([float(corr_mat[c, j]) for j in shorts], default=0.0))
            if val > bv: bv, bc = val, c
        if bc >= 0: shorts.append(bc)
    return longs, shorts


def compute_kalman_ou_precision(R_panel: np.ndarray, win_init: int = 48, q_proc: float = 1e-5) -> np.ndarray:
    T, N = R_panel.shape; resid = R_panel - np.mean(R_panel, axis=1, keepdims=True)
    mu = np.zeros(N); P = np.full(N, 1e-3); R_var = np.full(N, 1e-3); prec_out = np.ones((T, N))
    for t in range(T):
        P_pred = (0.92 ** 2) * P + q_proc
        if t >= 1:
            y = resid[t - 1]; R_var = 0.96 * R_var + 0.04 * ((y - mu) ** 2)
            K_g = P_pred / (P_pred + R_var + 1e-8)
            mu = 0.92 * mu + K_g * (y - 0.92 * mu); P = (1.0 - K_g) * P_pred
        if t >= win_init:
            inv_p = 1.0 / (P + 1e-6); prec_out[t] = np.clip(inv_p / (float(np.mean(inv_p)) + 1e-9), 0.45, 1.80)
    return prec_out


def compute_levy_area_lead_lag(r1_panel: np.ndarray, btc_idx: int = 0, win: int = 24) -> np.ndarray:
    T, N = r1_panel.shape; r_btc = r1_panel[:, btc_idx : btc_idx + 1]
    inc = 0.5 * (r_btc * np.vstack([np.zeros((1, N)), r1_panel[:-1]]) - r1_panel * np.vstack([np.zeros((1, 1)), r_btc[:-1]]))
    cs = np.vstack([np.zeros((1, N)), np.cumsum(inc, axis=0)]); area = np.zeros((T, N))
    if T > win: area[win:] = cs[win + 1 :] - cs[1 : -win + 1] if win > 1 else inc[1:]
    return np.tanh((area - np.mean(area, axis=1, keepdims=True)) / (1.5 * (np.std(area, axis=1, keepdims=True) + 1e-8)))


def apply_fast_ewma_target_vol(port_ret: np.ndarray, horizon: int, target_ann_vol: float = 0.10, halflife_days: float = 14.0, max_lev: float = 3.5) -> Tuple[np.ndarray, np.ndarray]:
    ppy = 8760.0 / float(max(1, horizon)); target_p_vol = target_ann_vol / np.sqrt(ppy)
    hl_p = max(3.0, (halflife_days * 24.0) / float(max(1, horizon)))
    r_std = pd.Series(port_ret).ewm(halflife=hl_p, min_periods=4).std().shift(1).bfill().clip(lower=1e-4).to_numpy()
    lev = np.clip(target_p_vol / r_std, 0.30, max_lev)
    return port_ret * lev, lev


def load_modality_split_full(data_dir: Path, ext_dir: Path, symbol: str, interval: str, horizon: int, use_positioning: bool = True, vol_win: int = 96):
    df = pd.read_parquet(data_dir / f"{symbol}_{interval}.parquet")
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], utc=True) if "close_time" in df.columns else df["open_time"] + pd.Timedelta(hours=1)
    df = df.sort_values("open_time").reset_index(drop=True)
    close = df["close"].astype("float64"); open_p = df["open"].astype("float64")
    high = df["high"].astype("float64"); low = df["low"].astype("float64"); vol = df["volume"].astype("float64")
    lr = np.log(close / close.shift(1)); rng = (high - low).clip(lower=1e-12)
    imb = (2.0 * df["taker_buy_base"].astype("float64") / (vol + 1e-12)) - 1.0 if "taker_buy_base" in df.columns else (close - open_p) / rng
    qv = np.log1p((df["quote_volume"].astype("float64") if "quote_volume" in df.columns else vol * close).clip(lower=0.0))
    rstd = lr.rolling(vol_win, min_periods=20).std().clip(lower=1e-8)
    vol_z = np.tanh((qv - qv.rolling(vol_win, min_periods=20).mean()) / (2.0 * qv.rolling(vol_win, min_periods=20).std().clip(lower=1e-8)))
    rng_z = np.tanh((rng / close - (rng / close).rolling(vol_win, min_periods=20).mean()) / (2.0 * (rng / close).rolling(vol_win, min_periods=20).std().clip(lower=1e-8)))
    px_df = pd.DataFrame({"ret1": np.tanh(lr / (2.0 * rstd)), "ret4": np.tanh(lr.rolling(4).sum() / (4.0 * rstd)), "ret16": np.tanh(lr.rolling(16).sum() / (8.0 * rstd)), "body": ((close - open_p) / rng).clip(-1.0, 1.0), "imb": imb.clip(-1.0, 1.0), "imb_ma": imb.rolling(8).mean().clip(-1.0, 1.0), "vol_z": vol_z, "rng_z": rng_z})
    pos_dict = {"fund_z": pd.Series(0.0, index=df.index), "prem_z": pd.Series(0.0, index=df.index), "oi_d_z": pd.Series(0.0, index=df.index), "top_ls_z": pd.Series(0.0, index=df.index), "glob_ls_z": pd.Series(0.0, index=df.index), "taker_ls_z": pd.Series(0.0, index=df.index), "vol_z": vol_z, "rng_z": rng_z}
    funding_step = np.zeros(len(df)); raw_fund_rate = np.zeros(len(df)); raw_prem_rate = np.zeros(len(df)); has_pos = False

    if ext_dir.exists():
        fp = ext_dir / f"{symbol}_funding.parquet"
        if fp.exists():
            ff = pd.read_parquet(fp); ff["funding_time"] = pd.to_datetime(ff["funding_time"], utc=True); ff = ff.sort_values("funding_time").drop_duplicates("funding_time")
            fr_s = pd.merge_asof(df[["close_time"]], ff[["funding_time", "funding_rate"]], left_on="close_time", right_on="funding_time", direction="backward")["funding_rate"].astype("float64").fillna(0.0)
            raw_fund_rate = fr_s.to_numpy(dtype=np.float64)
            if use_positioning:
                pos_dict["fund_z"] = np.tanh((fr_s - fr_s.rolling(vol_win, min_periods=20).mean()) / (2.0 * fr_s.rolling(vol_win, min_periods=20).std().clip(lower=1e-8))).fillna(0.0); has_pos = True
            ff_hr = ff.copy(); ff_hr["bar_hour"] = ff_hr["funding_time"].dt.round("h")
            funding_step = df["open_time"].dt.round("h").map(ff_hr.groupby("bar_hour")["funding_rate"].sum()).fillna(0.0).to_numpy(dtype=np.float64)
        pp = ext_dir / f"{symbol}_premium_{interval}.parquet"
        if pp.exists():
            pf = pd.read_parquet(pp); pf["close_time"] = pd.to_datetime(pf["close_time"], utc=True)
            pr_s = pd.merge_asof(df[["close_time"]], pf.sort_values("close_time")[["close_time", "close"]].rename(columns={"close": "prem"}), on="close_time", direction="backward")["prem"].astype("float64").fillna(0.0)
            raw_prem_rate = pr_s.to_numpy(dtype=np.float64)
            if use_positioning:
                pos_dict["prem_z"] = np.tanh((pr_s - pr_s.rolling(vol_win, min_periods=20).mean()) / (2.0 * pr_s.rolling(vol_win, min_periods=20).std().clip(lower=1e-8))).fillna(0.0); has_pos = True
        if use_positioning and (ext_dir / f"{symbol}_metrics_1h.parquet").exists():
            mf = pd.read_parquet(ext_dir / f"{symbol}_metrics_1h.parquet"); mf["available_time"] = pd.to_datetime(mf["available_time"], utc=True)
            df_mf = pd.merge_asof(df[["close_time"]], mf.sort_values("available_time"), left_on="close_time", right_on="available_time", direction="backward")
            oi_d = np.log((df_mf["sum_open_interest"] + 1e-6) / (df_mf["sum_open_interest"].shift(4) + 1e-6))
            pos_dict["oi_d_z"] = np.tanh(oi_d / (2.0 * oi_d.rolling(vol_win, min_periods=20).std().clip(lower=1e-8))).fillna(0.0)
            for cname, fname in [("sum_toptrader_long_short_ratio", "top_ls_z"), ("count_long_short_ratio", "glob_ls_z"), ("sum_taker_long_short_vol_ratio", "taker_ls_z")]:
                if cname in df_mf.columns:
                    lv = np.log(df_mf[cname].clip(lower=1e-4))
                    pos_dict[fname] = np.tanh((lv - lv.rolling(vol_win, min_periods=20).mean()) / (2.0 * lv.rolling(vol_win, min_periods=20).std().clip(lower=1e-8))).fillna(0.0)
            has_pos = True

    if not has_pos:
        pos_dict["fund_z"] = px_df["ret16"]; pos_dict["prem_z"] = px_df["imb_ma"]; pos_dict["oi_d_z"] = px_df["vol_z"]
        pos_dict["top_ls_z"] = px_df["ret4"]; pos_dict["glob_ls_z"] = px_df["body"]; pos_dict["taker_ls_z"] = px_df["imb"]

    csum_f = np.concatenate([[0.0], np.cumsum(funding_step)]); fwd_fund = np.full(len(df), np.nan)
    if len(df) > horizon: fwd_fund[:-horizon] = csum_f[horizon + 1 :] - csum_f[1 : -horizon]
    pos_df = pd.DataFrame(pos_dict); ret_next = np.log(close.shift(-horizon) / close)
    hours_utc = df["close_time"].dt.round("h").dt.hour.to_numpy(dtype=np.int64)
    ohlc = np.column_stack([open_p.to_numpy(), high.to_numpy(), low.to_numpy(), close.to_numpy()])
    raw_carry_pair = np.column_stack([raw_fund_rate, raw_prem_rate])
    valid = px_df.notna().all(axis=1) & pos_df.notna().all(axis=1) & ret_next.notna() & np.isfinite(fwd_fund)
    vm = valid.to_numpy()
    return px_df.loc[valid].to_numpy(), pos_df.loc[valid].to_numpy(), ret_next.loc[valid].to_numpy(), fwd_fund[vm], ohlc[vm], df.loc[valid, "open_time"].to_numpy(), hours_utc[vm], raw_carry_pair[vm]


def make_synthetic_wave11_world(n_bars: int = 3400, n_coins: int = 8, seed: int = 1101):
    rng = np.random.default_rng(seed); world = {}; mkt1 = np.zeros(n_bars); mkt2 = rng.normal(0.0, 0.0020, n_bars)
    mkt1[: int(n_bars * 0.55)] = rng.normal(+0.0004, 0.0028, int(n_bars * 0.55))
    mkt1[int(n_bars * 0.55) : int(n_bars * 0.70)] = rng.normal(0.0, 0.0030, int(n_bars * 0.70) - int(n_bars * 0.55))
    mkt1[int(n_bars * 0.70) :] = rng.normal(-0.0009, 0.0036, n_bars - int(n_bars * 0.70))
    hours = (np.arange(n_bars) % 24).astype(np.int64)
    for c in range(n_coins):
        X_px = np.clip(rng.normal(0.0, 0.40, (n_bars, 8)), -1.0, 1.0); X_pos = np.clip(rng.normal(0.0, 0.40, (n_bars, 8)), -1.0, 1.0)
        r = mkt1.copy() + 0.6 * (+1.0 if c < n_coins // 2 else -1.0) * mkt2 + rng.normal(0.0, 0.0014, n_bars)
        fwd_f = np.zeros(n_bars); raw_cp = np.zeros((n_bars, 2)); fast_flow, slow_crowd = 0.0, 0.0; is_bleeder = (c >= n_coins - 2)
        for t in range(4, n_bars):
            X_px[t, 0] = np.clip(0.55 * X_px[t - 1, 0] + rng.normal(0.0, 0.35), -1.0, 1.0)
            X_pos[t, 0] = np.clip(0.84 * X_pos[t - 1, 0] + rng.normal(0.0, 0.22), -1.0, 1.0)
            fr = 0.0001 + 0.0004 * X_pos[t, 0]; raw_cp[t, 0] = fr; raw_cp[t, 1] = 0.0005 * X_pos[t, 0]
            fwd_f[t] = fr if (hours[t] % 8 == 0) else 0.25 * fr
            fast_flow = 0.70 * fast_flow + 0.35 * X_px[t, 0]; slow_crowd = 0.85 * slow_crowd + 0.25 * X_pos[t, 0]; div = fast_flow - 0.90 * slow_crowd
            if is_bleeder:
                if abs(div) > 0.35: r[t] -= 0.0025 * np.tanh(div)
            else:
                if abs(div) > 0.28: r[t] += 0.0052 * np.tanh(div)
                r[t] -= 0.0012 * X_pos[t, 0]
        close = 100.0 * np.exp(np.cumsum(np.concatenate([[0.0], r[:-1]]))); open_p = np.concatenate([[100.0], close[:-1]])
        ohlc = np.column_stack([open_p, np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.0025, 0.0015, n_bars))), np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.0025, 0.0015, n_bars))), close])
        world[f"SYN_{c}"] = (X_px, X_pos, r, fwd_f, ohlc, np.arange(n_bars), hours, raw_cp)
    return world


def compute_subordinated_dt(X_px: np.ndarray, clock_warp: float) -> np.ndarray:
    return np.ones(len(X_px)) if clock_warp <= 1e-4 else np.clip(np.exp(clock_warp * 0.55 * 0.5 * (X_px[:, 6] + X_px[:, 7])), 0.35, 2.50)


def causal_zero_center(S: np.ndarray, win: int = 240) -> np.ndarray:
    df = pd.DataFrame(S)
    return np.tanh((S - df.rolling(win, min_periods=24).mean().bfill().to_numpy()) / (1.8 * df.rolling(win, min_periods=24).std().clip(lower=1e-4).bfill().to_numpy()))


def causal_unit_norm(arr: np.ndarray, win: int = 240) -> np.ndarray:
    s = pd.Series(arr)
    return 0.5 * (1.0 + np.tanh(0.75 * (arr - s.rolling(win, min_periods=24).mean().bfill().to_numpy()) / s.rolling(win, min_periods=24).std().clip(lower=1e-6).bfill().to_numpy()))


def compute_epr_tur_gate(X_px: np.ndarray, X_pos: np.ndarray, decay: float = 0.96) -> np.ndarray:
    T = len(X_px); states = 2 * (X_px[:, 0] + 0.5 * X_px[:, 4] >= 0.0).astype(np.int64) + (X_pos[:, 0] + 0.5 * X_pos[:, 2] >= 0.0).astype(np.int64)
    N_mat = np.ones((4, 4)) * 0.25; epr = np.zeros(T)
    for t in range(1, T):
        N_mat *= decay; N_mat[states[t - 1], states[t]] += 1.0
        P = N_mat / (float(np.sum(N_mat)) + 1e-12)
        epr[t] = 0.5 * float(np.sum((P - P.T) * np.log((P + 1e-9) / (P.T + 1e-9))))
    return causal_unit_norm(epr, win=240)


def apply_memory_geometry(X: np.ndarray, mode: str, leak: float, asym_alpha: float) -> np.ndarray:
    T, D = X.shape; xc = np.clip(X, -1.0, 1.0)
    if mode == "EXP_FAST_SLOW":
        out = np.empty_like(xc); sf = np.zeros(D); ss = np.zeros(D)
        af = float(np.clip(leak * 1.5, 0.05, 0.85)); as_ = float(np.clip(leak * 0.25, 0.01, 0.25))
        for t in range(T): sf = (1.0 - af) * sf + af * xc[t]; ss = (1.0 - as_) * ss + as_ * xc[t]; out[t] = 0.55 * xc[t] + 0.30 * sf + 0.15 * ss
        return np.clip(out, -1.0, 1.0)
    if mode == "POWER_LAW_FRAC":
        K = 24; alpha = float(np.clip(0.15 + 0.65 * asym_alpha, 0.15, 0.80)); w = np.ones(K)
        for k in range(1, K): w[k] = w[k - 1] * ((k - 1.0 + alpha) / float(k))
        w /= np.sum(w); out = np.zeros_like(xc)
        for k in range(K):
            if k == 0: out += w[0] * xc
            else: out[k:] += w[k] * xc[:-k]
        return np.clip(0.5 * xc + 0.5 * out, -1.0, 1.0)
    if mode == "PREISACH_HYST":
        thr = np.array([0.15, 0.30, 0.45, 0.60, 0.75]); st = np.zeros((D, len(thr))); out = np.empty_like(xc); dec = 1.0 - float(np.clip(leak * 0.5, 0.02, 0.30))
        for t in range(T): v = xc[t][:, None]; st *= dec; st[v >= thr] = 1.0; st[v <= -thr] = -1.0; out[t] = 0.55 * xc[t] + 0.45 * np.mean(st, axis=1)
        return np.clip(out, -1.0, 1.0)
    out = np.empty_like(xc); st = np.zeros(D); rthr = float(0.45 + 0.45 * asym_alpha); a = float(np.clip(leak, 0.05, 0.50))
    for t in range(T): st = xc[t].copy() if float(np.mean(np.abs(xc[t] - st))) > rthr else ((1.0 - a) * st + a * xc[t]); out[t] = 0.5 * xc[t] + 0.5 * st
    return np.clip(out, -1.0, 1.0)


def run_elite_organ(organ_name: str, X_8d: np.ndarray, dt_sub: np.ndarray, leak: float, gain: float, asym_alpha: float, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    T, _ = X_8d.shape; rng = np.random.default_rng(seed); Q_rand, _ = np.linalg.qr(rng.normal(0.0, 1.0, (8, 8)))
    U = np.tanh((X_8d @ (0.78 * np.eye(8) + 0.22 * Q_rand)) * gain)
    leak_arr = np.clip(1.0 - np.power(float(np.clip(1.0 - leak, 0.35, 0.98)), dt_sub), 0.02, 0.72)
    S_out = np.zeros((T, 8)); meta = np.ones(T)
    if organ_name == "KOOPMAN_EDMD":
        P_inv = np.eye(12) * 2.0; K_op = np.zeros((8, 12)); K_op[:, :8] = np.eye(8) * 0.5; psi_prev = np.zeros(12); lam_base = float(np.clip(1.0 - 0.06 * leak, 0.94, 0.996))
        for t in range(T):
            u = U[t]; psi = np.empty(12); psi[:8] = u; psi[8] = u[0] * u[0] - 0.3; psi[9] = u[1] * u[1] - 0.3; psi[10] = u[0] * u[4]; psi[11] = u[2] * u[5]
            if t > 0:
                innov = u - (K_op @ psi_prev); lam_t = float(np.clip(lam_base ** dt_sub[t], 0.92, 0.998)); Pp = P_inv @ psi_prev
                k_g = Pp / (lam_t + float(psi_prev @ Pp) + 1e-9); K_op = np.clip(K_op + np.outer(innov, k_g), -2.5, 2.5); P_inv = (P_inv - np.outer(k_g, Pp)) / lam_t
                S_out[t] = np.tanh((1.0 - asym_alpha) * (K_op @ psi) + asym_alpha * innov * 1.6); meta[t] = float(np.linalg.norm(innov) + 0.25 * np.linalg.norm(K_op[:, :8], ord="fro"))
            else: S_out[t] = u
            psi_prev = psi
        return causal_zero_center(S_out), meta
    if organ_name == "LINDBLAD_QUBIT":
        r = np.zeros(8); G0 = rng.normal(0.0, 0.32, (8, 8)); G0 = 0.5 * (G0 - G0.T); G1 = rng.normal(0.0, 0.32, (8, 8)); G1 = 0.5 * (G1 - G1.T)
        for t in range(T):
            rn = (1.0 - leak_arr[t]) * r + 0.32 * min(1.8, dt_sub[t]) * ((G0 * (1.0 + float(np.mean(U[t, :4]))) + G1 * float(np.mean(U[t, 4:]))) @ r) + 0.48 * U[t]
            nr = float(np.linalg.norm(rn))
            if nr > 1.732: rn *= 1.732 / nr; nr = 1.732
            r = rn; S_out[t] = r / 1.732; meta[t] = float((nr ** 2) / 3.0)
        return causal_zero_center(S_out), meta
    if organ_name == "TROPICAL_DUAL":
        A_p = rng.uniform(-0.65, -0.10, (8, 8)); np.fill_diagonal(A_p, -0.04); A_n = rng.uniform(0.10, 0.65, (8, 8)); np.fill_diagonal(A_n, 0.04); h_max = np.zeros(8); h_min = np.zeros(8)
        for t in range(T):
            lk = leak_arr[t]; u = U[t]; h_max = np.clip(np.maximum(np.max(A_p + (h_max - lk), axis=1), u), -2.5, 2.5); h_min = np.clip(np.minimum(np.min(A_n + (h_min + lk), axis=1), u), -2.5, 2.5)
            span = h_max + h_min; S_out[t] = np.tanh(span); meta[t] = float(np.max(np.abs(span)))
        return causal_zero_center(S_out), meta
    if organ_name == "PADIC_TREE":
        leaf = np.zeros(4); mid = np.zeros(2); root = 0.0
        for t in range(T):
            l0 = min(0.75, leak_arr[t] * 1.35); l1, l2 = l0 * 0.5, l0 * 0.25; u = U[t]
            leaf[0] = (1.0 - l0) * leaf[0] + l0 * (u[0] + 0.35 * mid[0]); leaf[1] = (1.0 - l0) * leaf[1] + l0 * (u[1] + 0.35 * mid[0])
            leaf[2] = (1.0 - l0) * leaf[2] + l0 * (u[2] + 0.35 * mid[1]); leaf[3] = (1.0 - l0) * leaf[3] + l0 * (u[3] + 0.35 * mid[1])
            mid[0] = (1.0 - l1) * mid[0] + l1 * (0.5 * (leaf[0] + leaf[1]) + 0.35 * root + 0.4 * u[4]); mid[1] = (1.0 - l1) * mid[1] + l1 * (0.5 * (leaf[2] + leaf[3]) + 0.35 * root + 0.4 * u[5])
            root = (1.0 - l2) * root + l2 * (0.5 * (mid[0] + mid[1]) + 0.4 * u[6])
            S_out[t] = np.tanh([leaf[0], leaf[1], leaf[2], leaf[3], mid[0], mid[1], root, mid[0] - mid[1]])
            meta[t] = float(abs(root) + 0.35 * (abs(mid[0] - mid[1]) + 0.5 * abs(leaf[0] - leaf[1]) + 0.5 * abs(leaf[2] - leaf[3])))
        return causal_zero_center(S_out), meta
    if organ_name == "FRACTIONAL_MEM":
        K = 28; alphas = np.linspace(0.12, 0.88, 8)
        for c in range(8):
            w = np.ones(K)
            for k in range(1, K): w[k] = w[k - 1] * ((k - 1.0 + alphas[c]) / float(k))
            w /= (np.sum(w) + 1e-9); series = U[:, c]; acc = np.zeros(T)
            for k in range(K):
                if k == 0: acc += w[0] * series
                else: acc[k:] += w[k] * series[:-k]
            S_out[:, c] = np.tanh((1.0 - asym_alpha) * acc + asym_alpha * (series - acc) * 1.8)
        return causal_zero_center(S_out), np.mean(np.abs(S_out), axis=1)
    d = 4; Id = np.eye(d); Id3 = 3.0 * Id; pi, pj = np.triu_indices(d, k=1); Om = np.zeros((T, d, d)); coeffs = U[:, :6] * (0.35 + 0.65 * asym_alpha)
    Om[:, pi, pj] = coeffs; Om[:, pj, pi] = -coeffs; U_rot = np.linalg.solve(Id[None, :, :] + 0.5 * Om, Id[None, :, :] - 0.5 * Om); R = Id.copy()
    for t in range(T):
        Rp = (1.0 - leak_arr[t]) * (R @ U_rot[t]) + leak_arr[t] * Id; Rp = 0.5 * Rp @ (Id3 - Rp.T @ Rp); R = 0.5 * Rp @ (Id3 - Rp.T @ Rp); gdist = float(np.linalg.norm(R - Id))
        S_out[t, :6] = (0.5 * (R - R.T))[pi, pj]; S_out[t, 6] = np.tanh(gdist - 0.5); S_out[t, 7] = np.tanh((float(np.trace(R)) - 4.0) * 0.25); meta[t] = gdist
    return causal_zero_center(S_out), meta


def build_cortical_features(genome: CorticalThermoGenome, X_px: np.ndarray, X_pos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    dt_sub = compute_subordinated_dt(X_px, genome.clock_warp)
    S_sens, m1 = run_elite_organ(genome.sensory_organ, apply_memory_geometry(X_px, genome.memory_mode, genome.leak, genome.asym_alpha), dt_sub, genome.leak, genome.gain, genome.asym_alpha, seed=genome.seed)
    S_assoc, m2 = run_elite_organ(genome.assoc_organ, apply_memory_geometry(X_pos, genome.memory_mode, float(np.clip(genome.leak * 0.55, 0.02, 0.45)), 1.0 - genome.asym_alpha), dt_sub, float(np.clip(genome.leak * 0.45, 0.02, 0.40)), genome.gain, 1.0 - genome.asym_alpha, seed=genome.seed + 193)
    m1n, m2n = causal_unit_norm(m1), causal_unit_norm(m2)
    if genome.coupling_op == "DIFF": S_cpl = np.tanh(S_sens - 0.75 * S_assoc); meta = np.abs(m1n - m2n)
    elif genome.coupling_op == "GATE": S_cpl = S_sens * (0.35 + 0.65 * m2n[:, None]); meta = 0.5 * (m1n + m2n)
    elif genome.coupling_op == "RESIDUAL": S_cpl = np.tanh(0.65 * S_sens + 0.45 * S_assoc); meta = np.maximum(m1n, m2n)
    else: S_cpl = np.tanh(0.55 * S_sens + 0.45 * (S_sens * S_assoc)); meta = np.sqrt(np.clip(m1n * m2n, 0.0, 1.0))
    F = np.hstack([S_sens, S_cpl])
    if genome.gate_type == "THERMO_TUR_GATE": return F, 0.65 * compute_epr_tur_gate(X_px, X_pos) + 0.35 * causal_unit_norm(meta)
    if genome.gate_type == "STICK_SLIP": raw_g = np.abs(np.mean(S_cpl, axis=1)) + 0.5 * meta
    elif genome.gate_type == "POLARIZATION": raw_g = meta
    elif genome.gate_type == "ENTROPY_GATE": p_abs = np.abs(S_cpl) + 1e-8; p_abs /= np.sum(p_abs, axis=1, keepdims=True); raw_g = 1.0 - (-np.sum(p_abs * np.log(p_abs), axis=1) / np.log(8.0))
    else: raw_g = np.sqrt(np.mean(S_cpl ** 2, axis=1))
    return F, causal_unit_norm(raw_g)


def develop_and_run_cortical_brain(genome: CorticalThermoGenome, X_px: np.ndarray, X_pos: np.ndarray, ret_next: np.ndarray, fwd_fund: np.ndarray, horizon: int) -> Tuple[np.ndarray, dict]:
    T = len(X_px); F, gate_norm = build_cortical_features(genome, X_px, X_pos); D_f = F.shape[1]
    tot_ret_long = ret_next - fwd_fund; dz = genome.deadzone_bps * 1e-4; base_lr = genome.lr_infant / float(max(1, horizon))
    theta = genome.theta; law = genome.plasticity_law; infant_end = min(genome.infant_bars, max(150, T // 3))
    w_fast = np.zeros(D_f); w_slow = np.zeros(D_f); syn_mask = np.ones(D_f); syn_utility = np.zeros(D_f)
    err_var = np.ones(D_f) * 0.25; P_rls = np.eye(D_f) * 2.5; lam_rls = 1.0 - (0.004 / float(max(1, horizon)))
    loss_ema, loss_var, reopen_cd, reopen_events, pruned_n, out_ema = 0.15, 0.05, 0, 0, 0, 0.0
    preds = np.zeros(T); pending = deque()
    for t in range(T):
        if t == infant_end:
            n_prune = int(np.floor(D_f * genome.prune_frac))
            if 0 < n_prune < D_f - 2:
                kill_idx = np.argsort(np.abs(w_fast) * (0.5 + np.maximum(0.0, syn_utility)))[:n_prune]
                syn_mask[kill_idx] = 0.0; w_fast *= syn_mask
                w_fast = np.clip(w_fast * np.sqrt(float(D_f / max(1.0, np.sum(syn_mask)))), -3.0, 3.0); w_slow = w_fast.copy(); pruned_n = n_prune
        lr_now = base_lr if t < infant_end else (base_lr * 0.85 if reopen_cd > 0 else base_lr * genome.myelin_factor)
        if t >= infant_end and reopen_cd > 0: reopen_cd -= 1
        if len(pending) >= horizon:
            f_p, out_p, tr_p = pending.popleft()
            tgt = 0.0 if abs(tr_p) <= dz else float(np.sign(tr_p) * np.tanh((abs(tr_p) - dz) / (2.5 * dz + 1e-6)))
            err = tgt - out_p; sq_err = err * err
            if t > infant_end and (sq_err - loss_ema) / (np.sqrt(loss_var) + 1e-4) > genome.reopen_z and reopen_cd == 0:
                reopen_cd = 96; reopen_events += 1
                if np.sum(syn_mask) < D_f: dormant = np.where(syn_mask == 0.0)[0]; syn_mask[dormant[: min(2, len(dormant))]] = 1.0
            loss_ema = 0.985 * loss_ema + 0.015 * sq_err; loss_var = 0.985 * loss_var + 0.015 * ((sq_err - loss_ema) ** 2)
            if t < infant_end: syn_utility = 0.99 * syn_utility + 0.01 * (f_p * tgt)
            pain = 2.0 if (out_p * tr_p < 0.0 and abs(tr_p) > dz) else 1.0; f_m = f_p * syn_mask
            if law == "DEADZONE_HEBBIAN": w_fast = np.clip(w_fast + lr_now * pain * err * f_m - (0.002 / max(1, horizon)) * w_fast, -3.0, 3.0) * syn_mask
            elif law == "METAPLASTIC_BF":
                w_fast = np.clip(w_fast + lr_now * pain * err * f_m - (0.010 / max(1, horizon)) * (w_fast - w_slow), -3.0, 3.0) * syn_mask
                w_slow = (w_slow + (0.004 / max(1, horizon)) * (w_fast - w_slow)) * syn_mask
            elif law == "PRED_CODING_PREC":
                eps = f_m - w_fast * tgt; eb = 1.0 - (0.015 / max(1, horizon)); err_var = eb * err_var + (1.0 - eb) * (eps ** 2)
                w_fast = np.clip(w_fast + lr_now * 0.55 * ((1.0 / (err_var + 0.05)) * syn_mask * eps * tgt) - (0.002 / max(1, horizon)) * w_fast, -3.0, 3.0) * syn_mask
            else:
                Pf = P_rls @ f_m; k_gain = Pf / (lam_rls + float(f_m @ Pf) + 1e-9)
                w_fast = np.clip(w_fast + ((lr_now / (base_lr + 1e-9)) / float(max(1, horizon))) * k_gain * (tgt - float(w_fast @ f_m)), -3.0, 3.0) * syn_mask
                P_rls = (P_rls - (1.0 / float(max(1, horizon))) * np.outer(k_gain, Pf)) / lam_rls
        f_cur = F[t] * syn_mask
        raw_sig = float(np.sum((1.0 / (err_var + 0.05)) * syn_mask * w_fast * f_cur) / (np.sum((1.0 / (err_var + 0.05)) * syn_mask * (w_fast ** 2)) + 0.5)) if law == "PRED_CODING_PREC" else float(np.dot(w_fast, f_cur))
        out_ema = 0.992 * out_ema + 0.008 * raw_sig
        out = 0.0 if gate_norm[t] < theta else float(np.tanh(raw_sig - 0.88 * out_ema))
        preds[t] = out; pending.append((F[t], out, tot_ret_long[t]))
    raw_fire = float(np.mean(np.abs(preds[infant_end:]) > 1e-6)) if T > infant_end else float(np.mean(np.abs(preds) > 1e-6))
    return preds, {"pruned": pruned_n, "surviving": int(np.sum(syn_mask)), "reopens": reopen_events, "raw_fire_rate": round(raw_fire, 4)}


def simulate_gp_positions_clean(aim: np.ndarray, gp_rate: float = 0.35, deadband: float = 0.14, continuous_aim: bool = False) -> np.ndarray:
    n = len(aim); pos = np.zeros(n); w = 0.0; r = float(np.clip(gp_rate, 0.15, 1.0))
    for i in range(n):
        target = 0.0 if abs(aim[i]) <= 1e-6 else (float(np.clip(aim[i], -1.0, 1.0)) if continuous_aim else float(np.sign(aim[i])))
        if target == 0.0:
            w = (1.0 - r) * w
            if abs(w) <= 0.18: w = 0.0
        elif abs(target - w) > deadband: w = (1.0 - r) * w + r * target
        pos[i] = w
    return pos


def compute_efe_aci_signal(P_members: np.ndarray, weights: np.ndarray, ret_next: np.ndarray, fwd_fund: np.ndarray, horizon: int, epi_lambda: float = 0.85, aci_gamma: float = 0.03, target_alpha: float = 0.35) -> Tuple[np.ndarray, np.ndarray]:
    T, M = P_members.shape; w = np.asarray(weights, dtype=np.float64); w /= np.sum(w); mu = P_members @ w
    var_epi = np.sum(w[None, :] * ((P_members - mu[:, None]) ** 2), axis=1) if M >= 2 else np.zeros(T)
    tot_ret = ret_next - fwd_fund; aci_alpha = target_alpha; out = np.zeros(T); conf_hist = np.ones(T); pending = deque()
    for t in range(T):
        if len(pending) >= horizon:
            p_old, r_old = pending.popleft()
            if abs(p_old) > 0.12 and abs(r_old) > 1e-4:
                aci_alpha = float(np.clip(aci_alpha + (aci_gamma / max(1.0, float(horizon))) * (target_alpha - (1.0 if p_old * r_old < 0.0 else 0.0)), 0.12, 0.72))
        conf_mult = float(np.clip(0.45 + 1.45 * (aci_alpha - 0.12), 0.40, 1.15)); conf_hist[t] = conf_mult
        out[t] = 0.0 if abs(mu[t]) <= 1e-6 else float(np.clip(np.tanh(mu[t] / (1.0 + epi_lambda * var_epi[t])) * conf_mult, -1.0, 1.0))
        pending.append((mu[t], tot_ret[t]))
    return out, conf_hist


def compute_forman_ricci_fragility(R_panel: np.ndarray, win: int = 72, corr_thresh: float = 0.45) -> Tuple[np.ndarray, np.ndarray]:
    T, N = R_panel.shape; ricci = np.zeros(T); step = max(1, win // 12); last_val = 0.0
    for t in range(T):
        if t < win: continue
        if (t - win) % step == 0:
            sub = R_panel[t - win : t]; valid = np.std(sub, axis=0) > 1e-9
            if np.sum(valid) >= 4:
                C = np.corrcoef(sub[:, valid].T); np.fill_diagonal(C, 0.0); A = (C > corr_thresh).astype(np.float64)
                deg = np.sum(A, axis=1); A2 = A @ A; ui, vi = np.triu_indices(len(deg), k=1); emask = A[ui, vi] > 0.5
                last_val = float(np.mean(4.0 - deg[ui[emask]] - deg[vi[emask]] + 3.0 * A2[ui[emask], vi[emask]])) if np.any(emask) else 0.0
        ricci[t] = last_val
    s = pd.Series(ricci)
    z_r = (ricci - s.rolling(360, min_periods=48).mean().bfill().to_numpy()) / s.rolling(360, min_periods=48).std().clip(lower=1e-4).bfill().to_numpy()
    return ricci, np.clip(1.0 - 0.16 * np.maximum(0.0, np.abs(z_r) - 1.5), 0.55, 1.0)


def fisher_rao_capped_allocator(R_net_mat: np.ndarray, eta_fr: float = 0.20, w_floor: float = 0.02, w_cap: float = 0.16, shrink_uniform: float = 0.15, decay: float = 0.988, target_period_vol: float = 0.015) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    P, C = R_net_mat.shape; eff_cap = max(w_cap, 1.25 / max(1, C)); eff_floor = min(w_floor, 0.5 / max(1, C))
    theta = np.zeros(C); var_ema = np.full(C, target_period_vol ** 2); W_hist = np.zeros((P, C)); V_hist = np.ones((P, C)); port_ret = np.zeros(P)
    def proj(raw: np.ndarray) -> np.ndarray:
        w = raw / (float(np.sum(raw)) + 1e-12)
        for _ in range(12):
            w = np.clip(w, eff_floor, eff_cap); rem = 1.0 - float(np.sum(w))
            if abs(rem) < 1e-9: break
            free = (w < eff_cap - 1e-9) if rem > 0 else (w > eff_floor + 1e-9)
            if not np.any(free): break
            w[free] += rem * (w[free] / (float(np.sum(w[free])) + 1e-12))
        return w / (float(np.sum(w)) + 1e-12)
    for t in range(P):
        std_t = np.sqrt(var_ema) + 1e-4; v_sc = np.clip(target_period_vol / std_t, 0.40, 1.80); v_sc /= (float(np.mean(v_sc)) + 1e-9); V_hist[t] = v_sc
        w = proj((1.0 - shrink_uniform) * proj(np.exp(np.clip(theta - float(np.max(theta)), -6.0, 0.0))) + shrink_uniform * (1.0 / float(C))); W_hist[t] = w
        r_t = R_net_mat[t]; port_ret[t] = float(np.dot(w, r_t * v_sc))
        theta = np.clip(decay * theta + np.log1p(np.clip(eta_fr * np.clip(r_t / std_t, -3.0, 3.0), -0.60, 0.60)), -3.5, 3.0)
        var_ema = 0.95 * var_ema + 0.05 * (r_t ** 2)
    return port_ret, W_hist, V_hist


def eval_single_phase_carry_alpha(preds: np.ndarray, ret_next: np.ndarray, fwd_fund: np.ndarray, horizon: int, gp_rate: float = 0.35, fee_bps: float = 5.0, phase_offset: int = 0, continuous_aim: bool = False) -> dict:
    mask = np.isfinite(preds) & np.isfinite(ret_next) & np.isfinite(fwd_fund); p, r, ff = preds[mask], ret_next[mask], fwd_fund[mask]
    if len(p) < 30 + phase_offset: return {"n_active": 0, "active_ratio": 0.0, "beta": 0.0, "alpha_fitness": -99.0}
    idx = np.arange(phase_offset, len(p), horizon); ph, rh, fh = p[idx], r[idx], ff[idx]
    pos = simulate_gp_positions_clean(ph, gp_rate=gp_rate, deadband=0.14, continuous_aim=continuous_aim); turn = np.abs(np.diff(pos, prepend=0.0))
    gross_tot = pos * rh - pos * fh; net5 = gross_tot - (fee_bps * 1e-4) * turn; net2 = gross_tot - (2.0 * 1e-4) * turn
    eff_exp = float(np.sum(np.abs(pos))); act = np.abs(pos) > 0.05; na = int(np.sum(act)); raw_fire = float(np.mean(np.abs(ph) > 1e-6))
    beta = float(np.cov(net5, rh)[0, 1] / np.var(rh)) if (np.std(rh) > 1e-12 and len(rh) > 15) else 0.0
    alpha_arr = net5 - beta * rh; alpha_sh = (float(np.mean(alpha_arr)) / float(np.std(alpha_arr))) if float(np.std(alpha_arr)) > 1e-12 else 0.0
    trim_a_bps = float(np.mean(np.sort(alpha_arr[act])[:-max(1, int(na * 0.03))]) * 1e4) if na >= 20 else -10.0
    long_frac = float(np.mean(pos[act] > 0.0)) if na > 0 else 0.5; eq = np.cumsum(alpha_arr); max_dd = float(np.min(eq - np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]))
    mid = len(alpha_arr) // 2; s1 = float(np.mean(alpha_arr[:mid]) / (np.std(alpha_arr[:mid]) + 1e-12)) if mid > 10 else 0.0; s2 = float(np.mean(alpha_arr[mid:]) / (np.std(alpha_arr[mid:]) + 1e-12)) if mid > 10 else 0.0
    alpha_fitness = alpha_sh + 0.0020 * np.clip(trim_a_bps, -25.0, 25.0) - 0.15 * abs(max_dd) - 0.30 * abs(s1 - s2) - max(0.0, abs(beta) - 0.14) * 0.85 - max(0.0, abs(long_frac - 0.5) - 0.22) * 0.60 - max(0.0, float(np.mean(turn)) - 0.50) * 0.35 - (0.45 if raw_fire < 0.14 else 0.0)
    denom_exp = max(1.0, eff_exp)
    return {
        "n_periods": int(len(idx)), "n_active": na, "raw_fire_rate": round(raw_fire, 4),
        "net5_bps": round(float(np.sum(net5) / denom_exp * 1e4), 3), "net2_bps": round(float(np.sum(net2) / denom_exp * 1e4), 3),
        "alpha5_bps": round(float(np.sum(alpha_arr) / denom_exp * 1e4), 3),
        "h1_a5": round(float(np.sum(alpha_arr[:mid]) / max(1.0, float(np.sum(np.abs(pos[:mid])))) * 1e4), 2),
        "h2_a5": round(float(np.sum(alpha_arr[mid:]) / max(1.0, float(np.sum(np.abs(pos[mid:])))) * 1e4), 2),
        "beta": round(beta, 3), "avg_turn": round(float(np.mean(turn)), 4), "max_dd": round(max_dd, 4), "alpha_fitness": round(float(alpha_fitness), 5),
        "alpha_arr": alpha_arr, "net5_arr": net5, "net2_arr": net2, "gross_arr": gross_tot, "pos_arr": pos, "rh_arr": rh,
    }


def eval_tranche_carry_alpha(preds: np.ndarray, ret_next: np.ndarray, fwd_fund: np.ndarray, horizon: int, gp_rate: float = 0.35, fee_bps: float = 5.0, offsets: Optional[List[int]] = None, n_tranches: int = 4, continuous_aim: bool = False) -> dict:
    if offsets is None:
        k_use = min(n_tranches, max(1, horizon)); offsets = sorted(set([int(round(j * horizon / k_use)) % horizon for j in range(k_use)]))
    res_list = [eval_single_phase_carry_alpha(preds, ret_next, fwd_fund, horizon, gp_rate, fee_bps, phase_offset=o, continuous_aim=continuous_aim) for o in offsets]
    min_len = min(len(x["net5_arr"]) for x in res_list)
    tr_net5 = np.mean([x["net5_arr"][:min_len] for x in res_list], axis=0); tr_rh = np.mean([x["rh_arr"][:min_len] for x in res_list], axis=0)
    beta_tr = float(np.cov(tr_net5, tr_rh)[0, 1] / np.var(tr_rh)) if (np.std(tr_rh) > 1e-12 and min_len > 15) else 0.0
    tr_alpha = tr_net5 - beta_tr * tr_rh; ppy = 8760.0 / float(horizon)
    tr_ash = (float(np.mean(tr_alpha)) / float(np.std(tr_alpha))) if float(np.std(tr_alpha)) > 1e-12 else 0.0
    return {
        "alpha_fitness": round(0.50 * float(np.mean([x["alpha_fitness"] for x in res_list])) + 0.30 * float(np.min([x["alpha_fitness"] for x in res_list])) + 0.20 * tr_ash, 5),
        "tranche_ann_ash": round(float(tr_ash * np.sqrt(ppy)), 3), "tranche_alpha_t": round(float(tr_ash * np.sqrt(min_len)), 2),
        "tranche_beta": round(beta_tr, 3), "avg_ph_alpha5_bps": round(float(np.mean([x["alpha5_bps"] for x in res_list])), 3),
        "mean_n_active": round(float(np.mean([x["n_active"] for x in res_list])), 1),
        "mean_h1_a5": round(float(np.mean([x["h1_a5"] for x in res_list])), 2), "mean_h2_a5": round(float(np.mean([x["h2_a5"] for x in res_list])), 2),
        "mean_abs_beta": round(float(np.mean([abs(x["beta"]) for x in res_list])), 3), "avg_turn": round(float(np.mean([x["avg_turn"] for x in res_list])), 4),
        "tr_alpha_arr": tr_alpha,
    }
