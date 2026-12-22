"""
Wave 5 Core Library: Composable Exotic Physics/Math Sequence Genome Library
===========================================================================
Encodes foundational financial sequence backbones as evolvable 6-gene genomes
built from 8 unconventional mathematical/physical universes grounded in literature:
  1) NHSE_SKIN      : Non-Hermitian Liouvillian Skin Effect (asymmetric open-chain dissipation)
  2) PADIC_TREE     : p-adic Ultrametric Hierarchy (2-adic Bruhat-Tits tree diffusion)
  3) GENERIC_THERMO : GENERIC Metriplectic Thermodynamics (L*grad(E) + M*grad(S) brackets)
  4) LINDBLAD_QUBIT : Open Quantum Lindblad Bloch Engine (SU(3) coherent + decoherence)
  5) LENIA_SOLITON  : Lenia Continuous Cellular Automaton (morphogenetic soliton survival)
  6) FRACTIONAL_MEM : Fractional-Order Power-Law Memory (Grunwald-Letnikov kernel)
  7) TROPICAL_DUAL  : Dual Tropical Max-Plus / Min-Plus Bottleneck Semiring Automaton
  8) LIE_HOLONOMY   : Non-Abelian SO(4) Lie-Group Parallel-Transport & Holonomy

Every genome evolves:
  - Secondary structural fusion (NONE, GATE, RESIDUAL, PRODUCT)
  - Memory geometry (EXP_FAST_SLOW, POWER_LAW_FRAC, PREISACH_HYST, STOCHASTIC_RESET)
  - Decision gate physics (STICK_SLIP, POLARIZATION, ENTROPY_GATE, MASS_GATE)
  - Zero-backprop local learning law (DEADZONE_HEBBIAN, METAPLASTIC_BF, REPLICATOR_LV,
    PRED_CODING_PREC, ONLINE_RLS)
  - Phase-invariant delayed updates (lr / horizon every bar after strict h-bar purge)
"""
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PHYSICS_CORES = [
    "NHSE_SKIN",
    "PADIC_TREE",
    "GENERIC_THERMO",
    "LINDBLAD_QUBIT",
    "LENIA_SOLITON",
    "FRACTIONAL_MEM",
    "TROPICAL_DUAL",
    "LIE_HOLONOMY",
]
FUSION_OPS = ["NONE", "GATE", "RESIDUAL", "PRODUCT"]
MEMORY_MODES = ["EXP_FAST_SLOW", "POWER_LAW_FRAC", "PREISACH_HYST", "STOCHASTIC_RESET"]
GATE_TYPES = ["STICK_SLIP", "POLARIZATION", "ENTROPY_GATE", "MASS_GATE"]
LEARN_RULES = ["DEADZONE_HEBBIAN", "METAPLASTIC_BF", "REPLICATOR_LV", "PRED_CODING_PREC", "ONLINE_RLS"]


@dataclass
class ArchitectureGenome:
    genome_id: str
    physics_core: str
    secondary_core: str
    fusion_op: str
    memory_mode: str
    gate_type: str
    learn_rule: str
    leak: float
    gain: float
    theta: float
    lr: float
    deadzone_bps: float
    asym_alpha: float
    seed: int = 42

    def structural_signature(self) -> str:
        sec = f"+{self.fusion_op}({self.secondary_core})" if self.fusion_op != "NONE" else ""
        return f"{self.physics_core}{sec}|{self.memory_mode}|{self.gate_type}|{self.learn_rule}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["signature"] = self.structural_signature()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ArchitectureGenome":
        fields = {k: d[k] for k in cls.__dataclass_fields__.keys()}
        return cls(**fields)


def random_genome(rng: np.random.Generator, gid: str, forced_core: Optional[str] = None) -> ArchitectureGenome:
    core = forced_core if forced_core is not None else str(rng.choice(PHYSICS_CORES))
    fusion = str(rng.choice(FUSION_OPS, p=[0.42, 0.22, 0.20, 0.16]))
    others = [c for c in PHYSICS_CORES if c != core]
    sec = str(rng.choice(others)) if fusion != "NONE" else "NONE"
    return ArchitectureGenome(
        genome_id=gid,
        physics_core=core,
        secondary_core=sec,
        fusion_op=fusion,
        memory_mode=str(rng.choice(MEMORY_MODES)),
        gate_type=str(rng.choice(GATE_TYPES)),
        learn_rule=str(rng.choice(LEARN_RULES)),
        leak=float(rng.uniform(0.06, 0.42)),
        gain=float(rng.uniform(0.25, 0.95)),
        theta=float(rng.uniform(0.05, 0.82)),
        lr=float(10.0 ** rng.uniform(-2.5, -1.1)),
        deadzone_bps=float(rng.uniform(4.0, 24.0)),
        asym_alpha=float(rng.uniform(0.15, 0.85)),
        seed=int(rng.integers(1, 10000)),
    )


def mutate_genome(parent: ArchitectureGenome, rng: np.random.Generator, gid: str, structural_prob: float = 0.55) -> ArchitectureGenome:
    d = asdict(parent)
    d["genome_id"] = gid
    if rng.random() < structural_prob:
        gene_pick = str(rng.choice(["physics_core", "fusion", "memory_mode", "gate_type", "learn_rule"]))
        if gene_pick == "physics_core":
            d["physics_core"] = str(rng.choice(PHYSICS_CORES))
            if d["secondary_core"] == d["physics_core"]:
                d["fusion_op"] = "NONE"
                d["secondary_core"] = "NONE"
        elif gene_pick == "fusion":
            d["fusion_op"] = str(rng.choice(FUSION_OPS))
            if d["fusion_op"] == "NONE":
                d["secondary_core"] = "NONE"
            else:
                others = [c for c in PHYSICS_CORES if c != d["physics_core"]]
                d["secondary_core"] = str(rng.choice(others))
        elif gene_pick == "memory_mode":
            d["memory_mode"] = str(rng.choice(MEMORY_MODES))
        elif gene_pick == "gate_type":
            d["gate_type"] = str(rng.choice(GATE_TYPES))
        else:
            d["learn_rule"] = str(rng.choice(LEARN_RULES))

    d["leak"] = float(np.clip(d["leak"] * rng.uniform(0.75, 1.28), 0.03, 0.65))
    d["gain"] = float(np.clip(d["gain"] * rng.uniform(0.75, 1.28), 0.12, 1.35))
    d["theta"] = float(np.clip(d["theta"] + rng.normal(0.0, 0.12), 0.0, 0.88))
    d["lr"] = float(np.clip(d["lr"] * rng.uniform(0.65, 1.50), 0.001, 0.12))
    d["deadzone_bps"] = float(np.clip(d["deadzone_bps"] * rng.uniform(0.75, 1.28), 2.0, 35.0))
    d["asym_alpha"] = float(np.clip(d["asym_alpha"] + rng.normal(0.0, 0.12), 0.08, 0.92))
    return ArchitectureGenome(**d)


def crossover_genomes(p1: ArchitectureGenome, p2: ArchitectureGenome, rng: np.random.Generator, gid: str) -> ArchitectureGenome:
    core = p1.physics_core if rng.random() < 0.5 else p2.physics_core
    if rng.random() < 0.50 and p1.physics_core != p2.physics_core:
        sec = p2.physics_core if core == p1.physics_core else p1.physics_core
        fusion = str(rng.choice(["GATE", "RESIDUAL", "PRODUCT"]))
    else:
        fusion = p1.fusion_op if rng.random() < 0.5 else p2.fusion_op
        sec = p1.secondary_core if rng.random() < 0.5 else p2.secondary_core
        if fusion == "NONE" or sec == core or sec == "NONE":
            fusion, sec = "NONE", "NONE"
    return ArchitectureGenome(
        genome_id=gid,
        physics_core=core,
        secondary_core=sec,
        fusion_op=fusion,
        memory_mode=p1.memory_mode if rng.random() < 0.5 else p2.memory_mode,
        gate_type=p1.gate_type if rng.random() < 0.5 else p2.gate_type,
        learn_rule=p1.learn_rule if rng.random() < 0.5 else p2.learn_rule,
        leak=0.5 * (p1.leak + p2.leak),
        gain=0.5 * (p1.gain + p2.gain),
        theta=0.5 * (p1.theta + p2.theta),
        lr=float(np.sqrt(p1.lr * p2.lr)),
        deadzone_bps=0.5 * (p1.deadzone_bps + p2.deadzone_bps),
        asym_alpha=0.5 * (p1.asym_alpha + p2.asym_alpha),
        seed=p1.seed,
    )


def save_table(df: pd.DataFrame, path_no_ext: Path) -> None:
    try:
        df.to_parquet(path_no_ext.with_suffix(".parquet"), index=False)
    except ImportError:
        df.to_csv(path_no_ext.with_suffix(".csv"), index=False)


def load_table(path_no_ext: Path) -> pd.DataFrame:
    pq = path_no_ext.with_suffix(".parquet")
    cs = path_no_ext.with_suffix(".csv")
    if pq.exists():
        return pd.read_parquet(pq)
    if cs.exists():
        return pd.read_csv(cs)
    raise FileNotFoundError(f"Missing {pq} / {cs}")


def load_market_features(
    data_dir: Path,
    ext_dir: Path,
    symbol: str,
    interval: str,
    horizon: int,
    use_positioning: bool = True,
    vol_win: int = 96,
):
    dp = data_dir / f"{symbol}_{interval}.parquet"
    df = pd.read_parquet(dp)
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], utc=True) if "close_time" in df.columns else df["open_time"]
    df = df.sort_values("open_time").reset_index(drop=True)

    close = df["close"].astype("float64")
    open_p = df["open"].astype("float64")
    high = df["high"].astype("float64")
    low = df["low"].astype("float64")
    vol = df["volume"].astype("float64")

    lr = np.log(close / close.shift(1))
    rng = (high - low).clip(lower=1e-12)
    imb = (
        (2.0 * df["taker_buy_base"].astype("float64") / (vol + 1e-12)) - 1.0
        if "taker_buy_base" in df.columns
        else (close - open_p) / rng
    )
    qv = np.log1p((df["quote_volume"].astype("float64") if "quote_volume" in df.columns else vol * close).clip(lower=0.0))
    rstd = lr.rolling(vol_win, min_periods=20).std().clip(lower=1e-8)

    feats = {
        "ret1": np.tanh(lr / (2.0 * rstd)),
        "ret4": np.tanh(lr.rolling(4).sum() / (4.0 * rstd)),
        "ret16": np.tanh(lr.rolling(16).sum() / (8.0 * rstd)),
        "body": ((close - open_p) / rng).clip(-1.0, 1.0),
        "imb": imb.clip(-1.0, 1.0),
        "imb_ma": imb.rolling(8).mean().clip(-1.0, 1.0),
        "vol_z": np.tanh((qv - qv.rolling(vol_win, min_periods=20).mean()) / (2.0 * qv.rolling(vol_win, min_periods=20).std().clip(lower=1e-8))),
        "rng_z": np.tanh((rng / close - (rng / close).rolling(vol_win, min_periods=20).mean()) / (2.0 * (rng / close).rolling(vol_win, min_periods=20).std().clip(lower=1e-8))),
    }

    pos_cols = []
    if use_positioning and ext_dir.exists():
        fp = ext_dir / f"{symbol}_funding.parquet"
        if fp.exists():
            ff = pd.read_parquet(fp)
            ff["funding_time"] = pd.to_datetime(ff["funding_time"], utc=True)
            df = pd.merge_asof(df, ff.sort_values("funding_time")[["funding_time", "funding_rate"]], left_on="close_time", right_on="funding_time", direction="backward")
            fs = df["funding_rate"].rolling(vol_win, min_periods=20).std().clip(lower=1e-8)
            feats["fund_z"] = np.tanh((df["funding_rate"] - df["funding_rate"].rolling(vol_win, min_periods=20).mean()) / (2.0 * fs)).fillna(0.0)
            pos_cols.append("fund_z")
        pp = ext_dir / f"{symbol}_premium_{interval}.parquet"
        if pp.exists():
            pf = pd.read_parquet(pp)
            pf["close_time"] = pd.to_datetime(pf["close_time"], utc=True)
            df = pd.merge_asof(df, pf.sort_values("close_time")[["close_time", "close"]].rename(columns={"close": "prem"}), on="close_time", direction="backward")
            ps = df["prem"].rolling(vol_win, min_periods=20).std().clip(lower=1e-8)
            feats["prem_z"] = np.tanh((df["prem"] - df["prem"].rolling(vol_win, min_periods=20).mean()) / (2.0 * ps)).fillna(0.0)
            pos_cols.append("prem_z")
        mp = ext_dir / f"{symbol}_metrics_1h.parquet"
        if mp.exists():
            mf = pd.read_parquet(mp)
            mf["available_time"] = pd.to_datetime(mf["available_time"], utc=True)
            df = pd.merge_asof(df, mf.sort_values("available_time"), left_on="close_time", right_on="available_time", direction="backward")
            oi_d = np.log((df["sum_open_interest"] + 1e-6) / (df["sum_open_interest"].shift(4) + 1e-6))
            feats["oi_d_z"] = np.tanh(oi_d / (2.0 * oi_d.rolling(vol_win, min_periods=20).std().clip(lower=1e-8))).fillna(0.0)
            pos_cols.append("oi_d_z")
            for cname, fname in [
                ("sum_toptrader_long_short_ratio", "top_ls_z"),
                ("count_long_short_ratio", "glob_ls_z"),
                ("sum_taker_long_short_vol_ratio", "taker_ls_z"),
            ]:
                if cname in df.columns:
                    lv = np.log(df[cname].clip(lower=1e-4))
                    ls = lv.rolling(vol_win, min_periods=20).std().clip(lower=1e-8)
                    feats[fname] = np.tanh((lv - lv.rolling(vol_win, min_periods=20).mean()) / (2.0 * ls)).fillna(0.0)
                    pos_cols.append(fname)

    feat_df = pd.DataFrame(feats)
    ret_next = np.log(close.shift(-horizon) / close)
    valid = feat_df.notna().all(axis=1) & ret_next.notna()
    return (
        feat_df.loc[valid].to_numpy(dtype=np.float64),
        ret_next.loc[valid].to_numpy(dtype=np.float64),
        df.loc[valid, "open_time"].to_numpy(),
        pos_cols,
    )


def make_synthetic_multi_regime_data(n_bars: int = 4500, seed: int = 301):
    """Multi-regime synthetic sandbox mixing barrier spikes, non-Abelian order loops, and power-law drift."""
    rng = np.random.default_rng(seed)
    X = np.clip(rng.normal(0.0, 0.38, size=(n_bars, 10)), -1.0, 1.0)
    r = rng.normal(0.0, 0.0014, size=n_bars)
    ridge = 0.0
    for t in range(4, n_bars):
        reg = (t // 900) % 3
        if reg == 0:
            # Barrier breakout regime
            if rng.random() < 0.09:
                X[t, 0] = rng.choice([-0.92, 0.92])
            ridge = 0.80 * ridge + 0.55 * X[t, 0]
            if abs(ridge) > 0.70:
                r[t] = np.sign(ridge) * 0.0072 + rng.normal(0.0, 0.0015)
        elif reg == 1:
            # Hierarchical trend + contrarian crowding on positioning feature 8
            X[t, 1] = np.clip(0.70 * X[t - 1, 1] + rng.normal(0.0, 0.35), -1.0, 1.0)
            r[t] = 0.0045 * (X[t, 1] - 0.85 * X[t, 8]) + rng.normal(0.0, 0.0016)
        else:
            # Order-sensitive chiral pulse (f2 then f4 -> up; f4 then f2 -> down)
            if t % 8 == 0:
                sgn = rng.choice([-1.0, 1.0])
                X[t - 2, 2], X[t - 1, 4] = 0.88 * sgn, 0.88 * sgn
                X[t, 2], X[t, 4] = -0.50 * sgn, 0.20 * sgn
                r[t] = sgn * 0.0075 + rng.normal(0.0, 0.0014)
    return X, r, np.arange(n_bars)


def apply_memory_geometry(X: np.ndarray, mode: str, leak: float, asym_alpha: float) -> np.ndarray:
    T, D = X.shape
    xc = np.clip(X, -1.0, 1.0)
    if mode == "EXP_FAST_SLOW":
        out = np.empty_like(xc)
        s_fast = np.zeros(D, dtype=np.float64)
        s_slow = np.zeros(D, dtype=np.float64)
        a_f = float(np.clip(leak * 1.5, 0.05, 0.85))
        a_s = float(np.clip(leak * 0.25, 0.01, 0.25))
        for t in range(T):
            s_fast = (1.0 - a_f) * s_fast + a_f * xc[t]
            s_slow = (1.0 - a_s) * s_slow + a_s * xc[t]
            out[t] = 0.55 * xc[t] + 0.30 * s_fast + 0.15 * s_slow
        return np.clip(out, -1.0, 1.0)

    if mode == "POWER_LAW_FRAC":
        K = 24
        alpha = float(np.clip(0.15 + 0.65 * asym_alpha, 0.15, 0.80))
        w = np.ones(K, dtype=np.float64)
        for k in range(1, K):
            w[k] = w[k - 1] * ((k - 1.0 + alpha) / float(k))
        w /= np.sum(w)
        out = np.zeros_like(xc)
        for k in range(K):
            if k == 0:
                out += w[0] * xc
            else:
                out[k:] += w[k] * xc[:-k]
        return np.clip(0.5 * xc + 0.5 * out, -1.0, 1.0)

    if mode == "PREISACH_HYST":
        thr = np.array([0.15, 0.30, 0.45, 0.60, 0.75], dtype=np.float64)
        st = np.zeros((D, len(thr)), dtype=np.float64)
        out = np.empty_like(xc)
        decay = 1.0 - float(np.clip(leak * 0.5, 0.02, 0.30))
        for t in range(T):
            v = xc[t][:, None]
            st *= decay
            st[v >= thr] = 1.0
            st[v <= -thr] = -1.0
            out[t] = 0.55 * xc[t] + 0.45 * np.mean(st, axis=1)
        return np.clip(out, -1.0, 1.0)

    out = np.empty_like(xc)
    st = np.zeros(D, dtype=np.float64)
    reset_thr = float(0.45 + 0.45 * asym_alpha)
    a = float(np.clip(leak, 0.05, 0.50))
    for t in range(T):
        shock = float(np.mean(np.abs(xc[t] - st)))
        if shock > reset_thr:
            st = xc[t].copy()
        else:
            st = (1.0 - a) * st + a * xc[t]
        out[t] = 0.5 * xc[t] + 0.5 * st
    return np.clip(out, -1.0, 1.0)


def run_physics_core(
    core_name: str,
    X: np.ndarray,
    leak: float,
    gain: float,
    asym_alpha: float,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    T, D = X.shape
    rng = np.random.default_rng(seed)
    S_out = np.zeros((T, 8), dtype=np.float64)
    meta = np.ones(T, dtype=np.float64)

    W_in = rng.normal(0.0, 1.0 / np.sqrt(max(1, D)), size=(D, 8))
    U = np.tanh((X @ W_in) * gain)

    if core_name == "NHSE_SKIN":
        psi = np.zeros(8, dtype=np.float64)
        base_hop = 0.35
        damp = float(np.clip(leak, 0.05, 0.55))
        for t in range(T):
            u = U[t]
            chirality = float(np.clip(np.mean(u[:4]) * (0.5 + asym_alpha), -0.9, 0.9))
            j_r = base_hop * (1.0 + chirality)
            j_l = base_hop * (1.0 - chirality)
            next_psi = (1.0 - damp) * psi + 0.45 * u
            next_psi[1:] += j_r * psi[:-1]
            next_psi[:-1] += j_l * psi[1:]
            psi = np.tanh(next_psi)
            S_out[t] = psi
            edge_mass = abs(psi[0]) + abs(psi[-1]) + abs(psi[1]) + abs(psi[-2])
            meta[t] = float(edge_mass / (float(np.sum(np.abs(psi))) + 1e-8))
        return S_out, meta

    if core_name == "PADIC_TREE":
        leaf = np.zeros(4, dtype=np.float64)
        mid = np.zeros(2, dtype=np.float64)
        root = 0.0
        l0 = float(np.clip(leak * 1.4, 0.08, 0.70))
        l1, l2 = l0 * 0.5, l0 * 0.25
        for t in range(T):
            u = U[t]
            leaf[0] = (1.0 - l0) * leaf[0] + l0 * (u[0] + 0.35 * mid[0])
            leaf[1] = (1.0 - l0) * leaf[1] + l0 * (u[1] + 0.35 * mid[0])
            leaf[2] = (1.0 - l0) * leaf[2] + l0 * (u[2] + 0.35 * mid[1])
            leaf[3] = (1.0 - l0) * leaf[3] + l0 * (u[3] + 0.35 * mid[1])
            mid[0] = (1.0 - l1) * mid[0] + l1 * (0.5 * (leaf[0] + leaf[1]) + 0.35 * root + 0.4 * u[4])
            mid[1] = (1.0 - l1) * mid[1] + l1 * (0.5 * (leaf[2] + leaf[3]) + 0.35 * root + 0.4 * u[5])
            root = (1.0 - l2) * root + l2 * (0.5 * (mid[0] + mid[1]) + 0.4 * u[6])
            bdiv = float(abs(mid[0] - mid[1]) + 0.5 * abs(leaf[0] - leaf[1]) + 0.5 * abs(leaf[2] - leaf[3]))
            S_out[t] = np.tanh([leaf[0], leaf[1], leaf[2], leaf[3], mid[0], mid[1], root, mid[0] - mid[1]])
            meta[t] = float(abs(root) + 0.35 * bdiv)
        return S_out, meta

    if core_name == "GENERIC_THERMO":
        q = np.zeros(4, dtype=np.float64)
        p = np.zeros(4, dtype=np.float64)
        dt = float(np.clip(0.15 + 0.35 * gain, 0.10, 0.55))
        fric = float(np.clip(leak, 0.05, 0.60))
        for t in range(T):
            u_q, u_p = U[t, :4], U[t, 4:]
            ent_prod = fric * (1.0 + asym_alpha * (p ** 2))
            q_new = q + dt * (p - 0.35 * fric * q + 0.55 * u_q)
            p_new = p + dt * (-q - ent_prod * p + 0.55 * u_p)
            q, p = np.tanh(q_new), np.tanh(p_new)
            S_out[t, :4], S_out[t, 4:] = q, p
            meta[t] = float(np.sqrt(np.mean(q ** 2 + p ** 2)))
        return S_out, meta

    if core_name == "LINDBLAD_QUBIT":
        r = np.zeros(8, dtype=np.float64)
        G0 = rng.normal(0.0, 0.35, size=(8, 8))
        G0 = 0.5 * (G0 - G0.T)
        G1 = rng.normal(0.0, 0.35, size=(8, 8))
        G1 = 0.5 * (G1 - G1.T)
        gamma_d = float(np.clip(leak, 0.05, 0.55))
        for t in range(T):
            da = float(np.mean(U[t, :4]))
            db = float(np.mean(U[t, 4:]))
            coh = (G0 * (1.0 + da) + G1 * db) @ r
            rn = (1.0 - gamma_d) * r + 0.35 * coh + 0.45 * U[t]
            nr = float(np.linalg.norm(rn))
            if nr > 1.732:
                rn *= 1.732 / nr
                nr = 1.732
            r = rn
            S_out[t] = r / 1.732
            meta[t] = float((nr ** 2) / 3.0)
        return S_out, meta

    if core_name == "LENIA_SOLITON":
        A_p = np.full(8, 0.25, dtype=np.float64)
        A_n = np.full(8, 0.25, dtype=np.float64)
        K_mat = np.zeros((8, 8), dtype=np.float64)
        for i in range(8):
            K_mat[i, (i - 1) % 8] = 0.35
            K_mat[i, (i + 1) % 8] = 0.35
            K_mat[i, (i - 2) % 8] = 0.15
            K_mat[i, (i + 2) % 8] = 0.15
        mu = float(0.28 + 0.25 * asym_alpha)
        inv2s2 = 0.5 / (0.18 ** 2)
        dt = float(np.clip(0.15 + 0.45 * leak, 0.12, 0.50))
        for t in range(T):
            u = U[t]
            pp = K_mat @ A_p + np.maximum(0.0, u) * 0.45
            pn = K_mat @ A_n + np.maximum(0.0, -u) * 0.45
            A_p = np.clip(A_p + dt * (2.0 * np.exp(-((pp - mu) ** 2) * inv2s2) - 1.0), 0.0, 1.0)
            A_n = np.clip(A_n + dt * (2.0 * np.exp(-((pn - mu) ** 2) * inv2s2) - 1.0), 0.0, 1.0)
            S_out[t] = A_p - A_n
            meta[t] = float(abs(np.mean(A_p) - np.mean(A_n)))
        return S_out, meta

    if core_name == "FRACTIONAL_MEM":
        K = 28
        alphas = np.linspace(0.12, 0.88, 8)
        for c in range(8):
            a = alphas[c]
            w = np.ones(K, dtype=np.float64)
            for k in range(1, K):
                w[k] = w[k - 1] * ((k - 1.0 + a) / float(k))
            w /= (np.sum(w) + 1e-9)
            series = U[:, c]
            acc = np.zeros(T, dtype=np.float64)
            for k in range(K):
                if k == 0:
                    acc += w[0] * series
                else:
                    acc[k:] += w[k] * series[:-k]
            S_out[:, c] = np.tanh((1.0 - asym_alpha) * acc + asym_alpha * (series - acc) * 1.8)
        meta = np.mean(np.abs(S_out), axis=1)
        return S_out, meta

    if core_name == "TROPICAL_DUAL":
        A_p = rng.uniform(-0.7, -0.1, size=(8, 8))
        np.fill_diagonal(A_p, -0.04)
        A_n = rng.uniform(0.1, 0.7, size=(8, 8))
        np.fill_diagonal(A_n, 0.04)
        h_max = np.zeros(8, dtype=np.float64)
        h_min = np.zeros(8, dtype=np.float64)
        lk = float(np.clip(leak, 0.05, 0.45))
        for t in range(T):
            u = U[t]
            h_max = np.clip(np.maximum(np.max(A_p + (h_max - lk), axis=1), u), -2.5, 2.5)
            h_min = np.clip(np.minimum(np.min(A_n + (h_min + lk), axis=1), u), -2.5, 2.5)
            span = h_max + h_min
            S_out[t] = np.tanh(span)
            meta[t] = float(np.max(np.abs(span)))
        return S_out, meta

    # LIE_HOLONOMY: Non-Abelian SO(4) Lie Group Parallel Transport
    d = 4
    Id = np.eye(d, dtype=np.float64)
    Id3 = 3.0 * Id
    pi, pj = np.triu_indices(d, k=1)
    Om = np.zeros((T, d, d), dtype=np.float64)
    coeffs = U[:, :6] * (0.35 + 0.65 * asym_alpha)
    Om[:, pi, pj] = coeffs
    Om[:, pj, pi] = -coeffs
    U_rot = np.linalg.solve(Id[None, :, :] + 0.5 * Om, Id[None, :, :] - 0.5 * Om)

    R = Id.copy()
    gm = float(np.clip(leak, 0.05, 0.45))
    omg = 1.0 - gm
    for t in range(T):
        Rp = omg * (R @ U_rot[t]) + gm * Id
        Rp = 0.5 * Rp @ (Id3 - Rp.T @ Rp)
        R = 0.5 * Rp @ (Id3 - Rp.T @ Rp)
        twist = 0.5 * (R - R.T)
        gdist = float(np.linalg.norm(R - Id))
        S_out[t, :6] = twist[pi, pj]
        S_out[t, 6] = np.tanh(gdist - 0.5)
        S_out[t, 7] = np.tanh((float(np.trace(R)) - 4.0) * 0.25)
        meta[t] = gdist
    return S_out, meta


def causal_unit_norm(arr: np.ndarray, win: int = 240) -> np.ndarray:
    """Maps any raw physical gate intensity causally into smooth [0, 1] scale."""
    s = pd.Series(arr)
    mu = s.rolling(win, min_periods=20).mean().bfill().to_numpy()
    sd = s.rolling(win, min_periods=20).std().clip(lower=1e-6).bfill().to_numpy()
    z = (arr - mu) / sd
    return 0.5 * (1.0 + np.tanh(0.75 * z))


def execute_genome(
    genome: ArchitectureGenome,
    X: np.ndarray,
    ret_next: np.ndarray,
    horizon: int,
) -> np.ndarray:
    """
    Compiles & executes a 6-gene ArchitectureGenome strictly causally and phase-invariantly:
      - Zero backpropagation
      - Causal normalized gate intensity in [0, 1] so theta is universal across all cores
      - Continuous delayed updates scaled by (lr / horizon) at every bar t >= horizon
        eliminating single clock-phase lock-in while preserving strict h-bar purge
    """
    T = len(X)
    X_mem = apply_memory_geometry(X, genome.memory_mode, genome.leak, genome.asym_alpha)
    S1, m1 = run_physics_core(genome.physics_core, X_mem, genome.leak, genome.gain, genome.asym_alpha, seed=genome.seed)

    if genome.fusion_op != "NONE" and genome.secondary_core in PHYSICS_CORES:
        S2, m2 = run_physics_core(
            genome.secondary_core,
            X_mem,
            float(np.clip(genome.leak * 0.65, 0.03, 0.60)),
            genome.gain,
            1.0 - genome.asym_alpha,
            seed=genome.seed + 137,
        )
        m2n = causal_unit_norm(m2)
        if genome.fusion_op == "GATE":
            S_feat = S1 * (0.35 + 0.65 * m2n[:, None])
            meta = 0.5 * (causal_unit_norm(m1) + m2n)
        elif genome.fusion_op == "RESIDUAL":
            S_feat = np.tanh(0.65 * S1 + 0.45 * S2)
            meta = np.maximum(causal_unit_norm(m1), m2n)
        else:
            S_feat = np.tanh(0.55 * S1 + 0.45 * (S1 * S2))
            meta = np.sqrt(np.clip(causal_unit_norm(m1) * m2n, 0.0, 1.0))
    else:
        S_feat = S1
        meta = causal_unit_norm(m1)

    F = np.hstack([S_feat, np.ones((T, 1), dtype=np.float64) * 0.25])
    D_f = F.shape[1]

    if genome.gate_type == "STICK_SLIP":
        raw_g = np.abs(np.mean(S_feat, axis=1)) + 0.5 * meta
    elif genome.gate_type == "POLARIZATION":
        raw_g = meta
    elif genome.gate_type == "ENTROPY_GATE":
        p_abs = np.abs(S_feat) + 1e-8
        p_abs /= np.sum(p_abs, axis=1, keepdims=True)
        raw_g = 1.0 - (-np.sum(p_abs * np.log(p_abs), axis=1) / np.log(8.0))
    else:
        raw_g = np.sqrt(np.mean(S_feat ** 2, axis=1))

    gate_norm = causal_unit_norm(raw_g)

    dz = genome.deadzone_bps * 1e-4
    # Scale step by 1 / horizon so updating on every delayed bar keeps total step energy invariant
    lr_step = genome.lr / float(max(1, horizon))
    theta = genome.theta
    rule = genome.learn_rule

    w_fast = np.zeros(D_f, dtype=np.float64)
    w_slow = np.zeros(D_f, dtype=np.float64)
    bio = np.full(2 * D_f, 1.0 / (2 * D_f), dtype=np.float64)
    err_var = np.ones(D_f, dtype=np.float64) * 0.25
    P_rls = np.eye(D_f, dtype=np.float64) * 2.5
    lam_rls = 1.0 - (0.004 / float(max(1, horizon)))

    preds = np.zeros(T, dtype=np.float64)
    pending = deque()

    for t in range(T):
        if len(pending) >= horizon:
            f_p, out_p, r_p = pending.popleft()
            if abs(r_p) <= dz:
                tgt = 0.0
            else:
                tgt = float(np.sign(r_p) * np.tanh((abs(r_p) - dz) / (2.5 * dz + 1e-6)))
            err = tgt - out_p
            pain = 2.0 if (out_p * r_p < 0.0 and abs(r_p) > dz) else 1.0

            if rule == "DEADZONE_HEBBIAN":
                w_fast = np.clip(w_fast + lr_step * pain * err * f_p - (0.002 / max(1, horizon)) * w_fast, -3.0, 3.0)
            elif rule == "METAPLASTIC_BF":
                w_fast = np.clip(w_fast + lr_step * pain * err * f_p - (0.010 / max(1, horizon)) * (w_fast - w_slow), -3.0, 3.0)
                w_slow += (0.005 / max(1, horizon)) * (w_fast - w_slow)
            elif rule == "REPLICATOR_LV":
                sigs = np.concatenate([f_p, -f_p])
                fit = np.clip((sigs * r_p - 0.25 * dz * np.abs(sigs)) * 180.0, -2.0, 2.0)
                bio = np.clip(bio * (1.0 + lr_step * 2.0 * (fit - float(np.dot(bio, fit)))), 0.005, 0.5)
                bio /= np.sum(bio)
            elif rule == "PRED_CODING_PREC":
                eps = f_p - w_fast * tgt
                eb = 1.0 - (0.015 / max(1, horizon))
                err_var = eb * err_var + (1.0 - eb) * (eps ** 2)
                pi = 1.0 / (err_var + 0.05)
                w_fast = np.clip(w_fast + lr_step * 0.5 * (pi * eps * tgt) - (0.002 / max(1, horizon)) * w_fast, -3.0, 3.0)
            else:  # ONLINE_RLS
                Pf = P_rls @ f_p
                k_gain = Pf / (lam_rls + float(f_p @ Pf) + 1e-9)
                w_fast = np.clip(w_fast + (k_gain / float(max(1, horizon))) * (tgt - float(w_fast @ f_p)), -3.0, 3.0)
                P_rls = (P_rls - (1.0 / float(max(1, horizon))) * np.outer(k_gain, Pf)) / lam_rls

        f_cur = F[t]
        if rule == "REPLICATOR_LV":
            raw_sig = float(np.dot(bio, np.concatenate([f_cur, -f_cur])))
        elif rule == "PRED_CODING_PREC":
            pi = 1.0 / (err_var + 0.05)
            raw_sig = float(np.sum(pi * w_fast * f_cur) / (np.sum(pi * (w_fast ** 2)) + 0.5))
        else:
            raw_sig = float(np.dot(w_fast, f_cur))

        if gate_norm[t] < theta:
            out = 0.0
        else:
            out = float(np.tanh(raw_sig))

        preds[t] = out
        pending.append((f_cur, out, ret_next[t]))

    return preds


def eval_net_utility(
    preds: np.ndarray,
    ret_next: np.ndarray,
    horizon: int,
    fee_bps: float = 5.0,
    thresh: float = 0.0,
    phase_offset: int = 0,
) -> dict:
    mask = np.isfinite(preds) & np.isfinite(ret_next)
    p, r = preds[mask], ret_next[mask]
    if len(p) < 40 + phase_offset:
        return {"n_active": 0, "active_ratio": 0.0, "fitness": -99.0}

    idx = np.arange(phase_offset, len(p), horizon)
    ph, rh = p[idx], r[idx]
    pos = np.where(np.abs(ph) > thresh, np.sign(ph), 0.0)
    turn = np.abs(np.diff(pos, prepend=0.0))
    gross = pos * rh
    net5 = gross - (fee_bps * 1e-4) * turn
    net2 = gross - (2.0 * 1e-4) * turn

    act = pos != 0.0
    na = int(np.sum(act))
    act_ratio = float(na / max(1, len(idx)))
    std5 = float(np.std(net5))
    sh5 = (float(np.mean(net5)) / std5) if std5 > 1e-12 else 0.0

    if na >= 25:
        act_net = np.sort(net5[act])[:-max(1, int(na * 0.03))]
        trim_mean_bps = float(np.mean(act_net) * 1e4)
    else:
        trim_mean_bps = -10.0

    eq = np.cumsum(net5)
    dd = eq - np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    max_dd = float(np.min(dd))

    mid = len(net5) // 2
    s1 = float(np.mean(net5[:mid]) / (np.std(net5[:mid]) + 1e-12)) if mid > 10 else 0.0
    s2 = float(np.mean(net5[mid:]) / (np.std(net5[mid:]) + 1e-12)) if mid > 10 else 0.0

    dead_pen = 0.40 if act_ratio < 0.04 else 0.0
    fitness = sh5 + 0.0025 * np.clip(trim_mean_bps, -25.0, 25.0) - 0.15 * abs(max_dd) - 0.25 * abs(s1 - s2) - dead_pen

    return {
        "n_periods": int(len(idx)),
        "n_active": na,
        "active_ratio": round(act_ratio, 4),
        "act_dir": round(float(np.mean(pos[act] == np.sign(rh[act]))) if na > 0 else 0.0, 5),
        "gross_bps": round(float(np.mean(gross[act]) * 1e4) if na > 0 else 0.0, 3),
        "net5_bps": round(float(np.sum(net5) / max(na, 1) * 1e4) if na > 0 else 0.0, 3),
        "net2_bps": round(float(np.sum(net2) / max(na, 1) * 1e4) if na > 0 else 0.0, 3),
        "trim3_bps": round(trim_mean_bps, 3),
        "cum_net5": round(float(np.sum(net5)), 5),
        "avg_turn": round(float(np.mean(turn)), 4),
        "sharpe_p": round(sh5, 4),
        "max_dd": round(max_dd, 4),
        "fitness": round(float(fitness), 5),
    }


def eval_multi_phase_fitness(preds: np.ndarray, ret_next: np.ndarray, horizon: int, fee_bps: float) -> dict:
    """Evaluates average & worst-case net utility across evenly spaced clock phases."""
    offsets = sorted(set([0, horizon // 3, (2 * horizon) // 3])) if horizon >= 3 else [0]
    res_list = [eval_net_utility(preds, ret_next, horizon, fee_bps, thresh=0.0, phase_offset=off) for off in offsets]
    avg_fit = float(np.mean([x["fitness"] for x in res_list]))
    min_fit = float(np.min([x["fitness"] for x in res_list]))
    # Blend mean and worst-phase fitness to reward strictly phase-invariant architectures
    combined_fit = 0.65 * avg_fit + 0.35 * min_fit
    base = res_list[0].copy()
    base["fitness"] = round(combined_fit, 5)
    base["avg_phase_net5_bps"] = round(float(np.mean([x["net5_bps"] for x in res_list])), 3)
    base["min_phase_net5_bps"] = round(float(np.min([x["net5_bps"] for x in res_list])), 3)
    return base
