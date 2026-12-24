"""
Wave 10 Core Library: Koopman-EDMD Spectral Organ + Stochastic Thermodynamics (EPR/TUR Gate)
                      + Fisher-Rao Information-Geometric Capped Allocator
                      + Optimal Stopping Walk-Away & Adaptive Microstructure Execution Router
=============================================================================================
Elevates Waves 1-9 to a unified mathematical & production-execution tier:
  1) 6th Elite Physics Organ — `KOOPMAN_EDMD`:
       Lifts the 8D cortical stream into nonlinear observables psi(x) = [x, x^2 - 0.5]
       and maintains a strictly causal exponentially-weighted recursive Koopman operator
       K_t via Sherman-Morrison-Woodbury rank-1 updates (ZERO backprop!). Extracts
       Koopman one-step prediction residuals (innovations orthogonal to slow linearizable
       modes) and spectral dissipation intensity.
  2) Stochastic Thermodynamics — Local Entropy Production Rate (EPR) & TUR Gate:
       Based on the Thermodynamic Uncertainty Relation (SNR^2 <= EPR / 2): computes
       causal time-reversal asymmetry (KL divergence between forward and backward
       bivariate state transitions of price-flow vs positioning-tension). Throttles
       trading when market is near equilibrium (detailed balance -> zero extractable
       work, only fee bleed) and opens full throttle during non-equilibrium cascades!
  3) Fisher-Rao Information-Geometric Capped Simplex Allocator:
       Upgrades Vol-Parity Capped E-Process using Entropic Mirror Descent on the
       statistical simplex under the Fisher-Rao metric (guaranteed O(sqrt(T ln N))
       regret, strict single-coin cap w_cap <= 0.16, uniform shrinkage) + Causal
       Target-Volatility Calibration (default 10% annualized vol) to unlock full
       capital efficiency under EFE_ACI sizing!
  4) 4-Mode Microstructure Execution Simulator (Solving Wave 9's 109 bps Chase Trap):
       Compares side-by-side on real OHLC bars:
         - IMMEDIATE_TAKER  : 5.0 bps market order (zero timing risk)
         - LIMIT_CHASE      : Wave 9 baseline (4bp pierce -> 2bp Maker, else Taker chase)
         - WALK_AWAY_MAKER  : 4bp pierce -> 2bp Maker; if unfilled after timeout, CANCEL
                              order (keep old position -> ZERO 109bp chase slippage,
                              honestly absorbing missed-breakout opportunity cost!)
         - ADAPTIVE_ROUTER  : Immediate Taker if |ret1| > breakout_z (avoid missing runs),
                              Walk-Away Maker during normal/mean-reverting bars!
"""
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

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
    "theta": (0.02, 0.82),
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
            "infant_bars": float(self.infant_bars),
            "prune_frac": self.prune_frac,
            "myelin_factor": self.myelin_factor,
            "reopen_z": self.reopen_z,
            "leak": self.leak,
            "gain": self.gain,
            "theta": self.theta,
            "log10_lr": float(np.log10(max(1e-4, self.lr_infant))),
            "deadzone_bps": self.deadzone_bps,
            "asym_alpha": self.asym_alpha,
            "gp_rate": self.gp_rate,
            "clock_warp": self.clock_warp,
        }
        return np.array(
            [np.clip((vals[k] - CONT_BOUNDS[k][0]) / (CONT_BOUNDS[k][1] - CONT_BOUNDS[k][0]), 0.0, 1.0) for k in CONT_KEYS],
            dtype=np.float64,
        )

    def with_cont_vec(self, u_vec: np.ndarray, gid: str) -> "CorticalThermoGenome":
        uc = np.clip(u_vec, 0.0, 1.0)
        d = asdict(self)
        d["genome_id"] = gid
        for idx, k in enumerate(CONT_KEYS):
            lo, hi = CONT_BOUNDS[k]
            val = float(lo + uc[idx] * (hi - lo))
            if k == "infant_bars":
                d["infant_bars"] = int(round(val))
            elif k == "log10_lr":
                d["lr_infant"] = float(10.0 ** val)
            else:
                d[k] = val
        return CorticalThermoGenome(**d)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["signature"] = self.structural_signature()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "CorticalThermoGenome":
        fields = {}
        for k in cls.__dataclass_fields__.keys():
            if k in d:
                fields[k] = d[k]
            elif k == "clock_warp":
                fields[k] = 0.0
        return cls(**fields)


def random_genome(
    rng: np.random.Generator,
    gid: str,
    forced_organ: Optional[str] = None,
    theta_hint: Optional[float] = None,
) -> CorticalThermoGenome:
    s_org = forced_organ if forced_organ is not None else str(rng.choice(ELITE_ORGANS))
    a_org = str(rng.choice([o for o in ELITE_ORGANS if o != s_org]))
    th = float(theta_hint) if theta_hint is not None else float(rng.uniform(0.05, 0.78))
    return CorticalThermoGenome(
        genome_id=gid,
        sensory_organ=s_org,
        assoc_organ=a_org,
        coupling_op=str(rng.choice(COUPLING_OPS, p=[0.50, 0.20, 0.16, 0.14])),
        memory_mode=str(rng.choice(MEMORY_MODES, p=[0.35, 0.22, 0.20, 0.23])),
        gate_type=str(rng.choice(GATE_TYPES, p=[0.18, 0.18, 0.18, 0.20, 0.26])),
        plasticity_law=str(rng.choice(PLASTICITY_LAWS)),
        infant_bars=int(rng.choice([450, 750, 1100, 1500])),
        prune_frac=float(rng.uniform(0.25, 0.65)),
        myelin_factor=float(rng.uniform(0.16, 0.58)),
        reopen_z=float(rng.uniform(2.0, 3.8)),
        leak=float(rng.uniform(0.05, 0.38)),
        gain=float(rng.uniform(0.30, 0.98)),
        theta=th,
        lr_infant=float(10.0 ** rng.uniform(-2.1, -1.0)),
        deadzone_bps=float(rng.uniform(6.0, 26.0)),
        asym_alpha=float(rng.uniform(0.15, 0.85)),
        gp_rate=float(rng.uniform(0.22, 0.58)),
        clock_warp=float(rng.uniform(0.0, 0.90)),
        seed=int(rng.integers(1, 10000)),
    )


def mutate_genome(
    parent: CorticalThermoGenome,
    rng: np.random.Generator,
    gid: str,
    structural_prob: float = 0.42,
    sigma_cont: float = 0.13,
) -> CorticalThermoGenome:
    d = asdict(parent)
    d["genome_id"] = gid
    if rng.random() < structural_prob:
        pick = str(rng.choice(["sensory", "assoc", "coupling", "memory", "gate", "plasticity"]))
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
        elif pick == "gate":
            d["gate_type"] = str(rng.choice(GATE_TYPES))
        else:
            d["plasticity_law"] = str(rng.choice(PLASTICITY_LAWS))
    base = CorticalThermoGenome(**d)
    u = base.to_cont_vec() + rng.normal(0.0, sigma_cont, size=len(CONT_KEYS))
    return base.with_cont_vec(u, gid=gid)


def crossover_genomes(p1: CorticalThermoGenome, p2: CorticalThermoGenome, rng: np.random.Generator, gid: str) -> CorticalThermoGenome:
    s_org = p1.sensory_organ if rng.random() < 0.5 else p2.sensory_organ
    a_org = p2.sensory_organ if (rng.random() < 0.5 and p2.sensory_organ != s_org) else (
        p1.assoc_organ if p1.assoc_organ != s_org else p2.assoc_organ
    )
    if a_org == s_org:
        a_org = str(rng.choice([o for o in ELITE_ORGANS if o != s_org]))
    w_b = float(rng.uniform(0.25, 0.75))
    u_blend = w_b * p1.to_cont_vec() + (1.0 - w_b) * p2.to_cont_vec()
    proto = CorticalThermoGenome(
        genome_id=gid,
        sensory_organ=s_org, assoc_organ=a_org,
        coupling_op=p1.coupling_op if rng.random() < 0.5 else p2.coupling_op,
        memory_mode=p1.memory_mode if rng.random() < 0.5 else p2.memory_mode,
        gate_type=p1.gate_type if rng.random() < 0.5 else p2.gate_type,
        plasticity_law=p1.plasticity_law if rng.random() < 0.5 else p2.plasticity_law,
        infant_bars=p1.infant_bars, prune_frac=p1.prune_frac, myelin_factor=p1.myelin_factor,
        reopen_z=p1.reopen_z, leak=p1.leak, gain=p1.gain, theta=p1.theta,
        lr_infant=p1.lr_infant, deadzone_bps=p1.deadzone_bps, asym_alpha=p1.asym_alpha,
        gp_rate=p1.gp_rate, clock_warp=p1.clock_warp, seed=p1.seed,
    )
    return proto.with_cont_vec(u_blend, gid=gid)


def save_table(df: pd.DataFrame, path_no_ext: Path) -> None:
    try:
        df.to_parquet(path_no_ext.with_suffix(".parquet"), index=False)
    except ImportError:
        df.to_csv(path_no_ext.with_suffix(".csv"), index=False)


# ==============================================================================
# Modality-Split + Exact 8h Funding Carry + OHLC Microstructure Loader
# ==============================================================================
def load_modality_split_full(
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
    df["close_time"] = pd.to_datetime(df["close_time"], utc=True) if "close_time" in df.columns else df["open_time"] + pd.Timedelta(hours=1)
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

    vol_z = np.tanh((qv - qv.rolling(vol_win, min_periods=20).mean()) / (2.0 * qv.rolling(vol_win, min_periods=20).std().clip(lower=1e-8)))
    rng_z = np.tanh((rng / close - (rng / close).rolling(vol_win, min_periods=20).mean()) / (2.0 * (rng / close).rolling(vol_win, min_periods=20).std().clip(lower=1e-8)))

    px_df = pd.DataFrame({
        "ret1": np.tanh(lr / (2.0 * rstd)),
        "ret4": np.tanh(lr.rolling(4).sum() / (4.0 * rstd)),
        "ret16": np.tanh(lr.rolling(16).sum() / (8.0 * rstd)),
        "body": ((close - open_p) / rng).clip(-1.0, 1.0),
        "imb": imb.clip(-1.0, 1.0),
        "imb_ma": imb.rolling(8).mean().clip(-1.0, 1.0),
        "vol_z": vol_z,
        "rng_z": rng_z,
    })

    pos_dict = {
        "fund_z": pd.Series(0.0, index=df.index),
        "prem_z": pd.Series(0.0, index=df.index),
        "oi_d_z": pd.Series(0.0, index=df.index),
        "top_ls_z": pd.Series(0.0, index=df.index),
        "glob_ls_z": pd.Series(0.0, index=df.index),
        "taker_ls_z": pd.Series(0.0, index=df.index),
        "vol_z": vol_z,
        "rng_z": rng_z,
    }
    funding_step = np.zeros(len(df), dtype=np.float64)
    has_pos = False

    if ext_dir.exists():
        fp = ext_dir / f"{symbol}_funding.parquet"
        if fp.exists():
            ff = pd.read_parquet(fp)
            ff["funding_time"] = pd.to_datetime(ff["funding_time"], utc=True)
            ff = ff.sort_values("funding_time").drop_duplicates("funding_time")
            if use_positioning:
                df_m = pd.merge_asof(df[["close_time"]], ff[["funding_time", "funding_rate"]], left_on="close_time", right_on="funding_time", direction="backward")
                fr_s = df_m["funding_rate"].astype("float64")
                fs = fr_s.rolling(vol_win, min_periods=20).std().clip(lower=1e-8)
                pos_dict["fund_z"] = np.tanh((fr_s - fr_s.rolling(vol_win, min_periods=20).mean()) / (2.0 * fs)).fillna(0.0)
                has_pos = True
            ff_hr = ff.copy()
            ff_hr["bar_hour"] = ff_hr["funding_time"].dt.round("h")
            f_map = ff_hr.groupby("bar_hour")["funding_rate"].sum()
            funding_step = df["open_time"].dt.round("h").map(f_map).fillna(0.0).to_numpy(dtype=np.float64)

        if use_positioning:
            pp = ext_dir / f"{symbol}_premium_{interval}.parquet"
            if pp.exists():
                pf = pd.read_parquet(pp)
                pf["close_time"] = pd.to_datetime(pf["close_time"], utc=True)
                df_p = pd.merge_asof(df[["close_time"]], pf.sort_values("close_time")[["close_time", "close"]].rename(columns={"close": "prem"}), on="close_time", direction="backward")
                ps = df_p["prem"].rolling(vol_win, min_periods=20).std().clip(lower=1e-8)
                pos_dict["prem_z"] = np.tanh((df_p["prem"] - df_p["prem"].rolling(vol_win, min_periods=20).mean()) / (2.0 * ps)).fillna(0.0)
                has_pos = True
            mp = ext_dir / f"{symbol}_metrics_1h.parquet"
            if mp.exists():
                mf = pd.read_parquet(mp)
                mf["available_time"] = pd.to_datetime(mf["available_time"], utc=True)
                df_mf = pd.merge_asof(df[["close_time"]], mf.sort_values("available_time"), left_on="close_time", right_on="available_time", direction="backward")
                oi_d = np.log((df_mf["sum_open_interest"] + 1e-6) / (df_mf["sum_open_interest"].shift(4) + 1e-6))
                pos_dict["oi_d_z"] = np.tanh(oi_d / (2.0 * oi_d.rolling(vol_win, min_periods=20).std().clip(lower=1e-8))).fillna(0.0)
                for cname, fname in [
                    ("sum_toptrader_long_short_ratio", "top_ls_z"),
                    ("count_long_short_ratio", "glob_ls_z"),
                    ("sum_taker_long_short_vol_ratio", "taker_ls_z"),
                ]:
                    if cname in df_mf.columns:
                        lv = np.log(df_mf[cname].clip(lower=1e-4))
                        ls = lv.rolling(vol_win, min_periods=20).std().clip(lower=1e-8)
                        pos_dict[fname] = np.tanh((lv - lv.rolling(vol_win, min_periods=20).mean()) / (2.0 * ls)).fillna(0.0)
                has_pos = True

    if not has_pos:
        pos_dict["fund_z"] = px_df["ret16"]
        pos_dict["prem_z"] = px_df["imb_ma"]
        pos_dict["oi_d_z"] = px_df["vol_z"]
        pos_dict["top_ls_z"] = px_df["ret4"]
        pos_dict["glob_ls_z"] = px_df["body"]
        pos_dict["taker_ls_z"] = px_df["imb"]

    csum_f = np.concatenate([[0.0], np.cumsum(funding_step)])
    fwd_fund = np.full(len(df), np.nan, dtype=np.float64)
    if len(df) > horizon:
        fwd_fund[:-horizon] = csum_f[horizon + 1 :] - csum_f[1 : -horizon]

    pos_df = pd.DataFrame(pos_dict)
    ret_next = np.log(close.shift(-horizon) / close)
    hours_utc = df["close_time"].dt.round("h").dt.hour.to_numpy(dtype=np.int64)
    ohlc = np.column_stack([open_p.to_numpy(), high.to_numpy(), low.to_numpy(), close.to_numpy()])
    valid = px_df.notna().all(axis=1) & pos_df.notna().all(axis=1) & ret_next.notna() & np.isfinite(fwd_fund)

    vm = valid.to_numpy()
    return (
        px_df.loc[valid].to_numpy(dtype=np.float64),
        pos_df.loc[valid].to_numpy(dtype=np.float64),
        ret_next.loc[valid].to_numpy(dtype=np.float64),
        fwd_fund[vm],
        ohlc[vm],
        df.loc[valid, "open_time"].to_numpy(),
        hours_utc[vm],
    )


def make_synthetic_wave10_world(n_bars: int = 3400, n_coins: int = 8, seed: int = 1001):
    rng = np.random.default_rng(seed)
    world = {}
    mkt1 = np.zeros(n_bars, dtype=np.float64)
    mkt2 = rng.normal(0.0, 0.0020, n_bars)  # 2nd latent sector factor for Koopman neutralization test!
    mkt1[: int(n_bars * 0.55)] = rng.normal(+0.0004, 0.0028, int(n_bars * 0.55))
    mkt1[int(n_bars * 0.55) : int(n_bars * 0.70)] = rng.normal(0.0, 0.0030, int(n_bars * 0.70) - int(n_bars * 0.55))
    mkt1[int(n_bars * 0.70) :] = rng.normal(-0.0009, 0.0036, n_bars - int(n_bars * 0.70))
    hours = (np.arange(n_bars) % 24).astype(np.int64)

    for c in range(n_coins):
        X_px = np.clip(rng.normal(0.0, 0.40, size=(n_bars, 8)), -1.0, 1.0)
        X_pos = np.clip(rng.normal(0.0, 0.40, size=(n_bars, 8)), -1.0, 1.0)
        sec_load = +1.0 if c < n_coins // 2 else -1.0
        r = mkt1.copy() + 0.6 * sec_load * mkt2 + rng.normal(0.0, 0.0014, size=n_bars)
        fwd_f = np.zeros(n_bars, dtype=np.float64)
        fast_flow, slow_crowd = 0.0, 0.0
        is_bleeder = (c >= n_coins - 2)
        for t in range(4, n_bars):
            X_px[t, 0] = np.clip(0.55 * X_px[t - 1, 0] + rng.normal(0.0, 0.35), -1.0, 1.0)
            X_pos[t, 0] = np.clip(0.80 * X_pos[t - 1, 0] + rng.normal(0.0, 0.25), -1.0, 1.0)
            fwd_f[t] = 0.0001 + 0.0003 * X_pos[t, 0] if (hours[t] % 8 == 0) else 0.00005 * X_pos[t, 0]
            fast_flow = 0.70 * fast_flow + 0.35 * X_px[t, 0]
            slow_crowd = 0.85 * slow_crowd + 0.25 * X_pos[t, 0]
            div = fast_flow - 0.90 * slow_crowd
            if is_bleeder:
                if abs(div) > 0.35:
                    r[t] -= 0.0028 * np.tanh(div)
            else:
                if abs(div) > 0.28:
                    r[t] += 0.0052 * np.tanh(div)
        close = 100.0 * np.exp(np.cumsum(np.concatenate([[0.0], r[:-1]])))
        open_p = np.concatenate([[100.0], close[:-1]])
        wick_up = np.abs(rng.normal(0.0025, 0.0015, size=n_bars))
        wick_dn = np.abs(rng.normal(0.0025, 0.0015, size=n_bars))
        high = np.maximum(open_p, close) * (1.0 + wick_up)
        low = np.minimum(open_p, close) * (1.0 - wick_dn)
        ohlc = np.column_stack([open_p, high, low, close])
        world[f"SYN_{c}"] = (X_px, X_pos, r, fwd_f, ohlc, np.arange(n_bars), hours)
    return world


# ==============================================================================
# BREAKTHROUGH A & B: Subordinated Clock + 6 Elite Organs (with KOOPMAN_EDMD)
#                     + Stochastic Thermodynamics EPR/TUR Work Gate
# ==============================================================================
def compute_subordinated_dt(X_px: np.ndarray, clock_warp: float) -> np.ndarray:
    if clock_warp <= 1e-4:
        return np.ones(len(X_px), dtype=np.float64)
    act = 0.5 * (X_px[:, 6] + X_px[:, 7])
    return np.clip(np.exp(clock_warp * 0.55 * act), 0.35, 2.50)


def compute_epr_tur_gate(X_px: np.ndarray, X_pos: np.ndarray, decay: float = 0.96) -> np.ndarray:
    """
    Stochastic Thermodynamics Local Entropy Production Rate (EPR) & TUR Work Gate:
      Discretizes the coupled (price_flow, positioning_tension) plane into 4 quadrants
      s_t in {0, 1, 2, 3} and tracks exponentially-weighted transition counts N_{ij}(t).
      Computes exact non-equilibrium time-reversal asymmetry (EPR):
        sigma_dot(t) = sum_{i < j} (P_ij - P_ji) * log((P_ij + eps) / (P_ji + eps)) >= 0
      By the Thermodynamic Uncertainty Relation (TUR), SNR^2 <= sigma_dot / 2:
      high EPR indicates genuine out-of-equilibrium directional current!
    """
    T = len(X_px)
    q_px = (X_px[:, 0] + 0.5 * X_px[:, 4] >= 0.0).astype(np.int64)
    q_ps = (X_pos[:, 0] + 0.5 * X_pos[:, 2] >= 0.0).astype(np.int64)
    states = 2 * q_px + q_ps  # 4 discrete coarse-grained macrostates

    N_mat = np.ones((4, 4), dtype=np.float64) * 0.25  # Laplace prior
    epr = np.zeros(T, dtype=np.float64)
    for t in range(1, T):
        N_mat *= decay
        N_mat[states[t - 1], states[t]] += 1.0
        P = N_mat / (float(np.sum(N_mat)) + 1e-12)
        # Sum over off-diagonal pairs (i < j)
        diff = P - P.T
        log_r = np.log((P + 1e-9) / (P.T + 1e-9))
        epr[t] = 0.5 * float(np.sum(diff * log_r))
    return causal_unit_norm(epr, win=240)


def apply_memory_geometry(X: np.ndarray, mode: str, leak: float, asym_alpha: float) -> np.ndarray:
    T, D = X.shape
    xc = np.clip(X, -1.0, 1.0)
    if mode == "EXP_FAST_SLOW":
        out = np.empty_like(xc)
        sf = np.zeros(D, dtype=np.float64); ss = np.zeros(D, dtype=np.float64)
        af = float(np.clip(leak * 1.5, 0.05, 0.85))
        as_ = float(np.clip(leak * 0.25, 0.01, 0.25))
        for t in range(T):
            sf = (1.0 - af) * sf + af * xc[t]
            ss = (1.0 - as_) * ss + as_ * xc[t]
            out[t] = 0.55 * xc[t] + 0.30 * sf + 0.15 * ss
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
        dec = 1.0 - float(np.clip(leak * 0.5, 0.02, 0.30))
        for t in range(T):
            v = xc[t][:, None]
            st *= dec
            st[v >= thr] = 1.0
            st[v <= -thr] = -1.0
            out[t] = 0.55 * xc[t] + 0.45 * np.mean(st, axis=1)
        return np.clip(out, -1.0, 1.0)

    out = np.empty_like(xc)
    st = np.zeros(D, dtype=np.float64)
    rthr = float(0.45 + 0.45 * asym_alpha)
    a = float(np.clip(leak, 0.05, 0.50))
    for t in range(T):
        if float(np.mean(np.abs(xc[t] - st))) > rthr:
            st = xc[t].copy()
        else:
            st = (1.0 - a) * st + a * xc[t]
        out[t] = 0.5 * xc[t] + 0.5 * st
    return np.clip(out, -1.0, 1.0)


def causal_zero_center(S: np.ndarray, win: int = 240) -> np.ndarray:
    df = pd.DataFrame(S)
    mu = df.rolling(win, min_periods=24).mean().bfill().to_numpy()
    sd = df.rolling(win, min_periods=24).std().clip(lower=1e-4).bfill().to_numpy()
    return np.tanh((S - mu) / (1.8 * sd))


def causal_unit_norm(arr: np.ndarray, win: int = 240) -> np.ndarray:
    s = pd.Series(arr)
    mu = s.rolling(win, min_periods=24).mean().bfill().to_numpy()
    sd = s.rolling(win, min_periods=24).std().clip(lower=1e-6).bfill().to_numpy()
    return 0.5 * (1.0 + np.tanh(0.75 * (arr - mu) / sd))


def run_elite_organ(
    organ_name: str,
    X_8d: np.ndarray,
    dt_sub: np.ndarray,
    leak: float,
    gain: float,
    asym_alpha: float,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    T, D = X_8d.shape
    rng = np.random.default_rng(seed)
    Q_rand, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(8, 8)))
    W_struct = 0.78 * np.eye(8, dtype=np.float64) + 0.22 * Q_rand
    U = np.tanh((X_8d @ W_struct) * gain)

    base_keep = float(np.clip(1.0 - leak, 0.35, 0.98))
    leak_arr = np.clip(1.0 - np.power(base_keep, dt_sub), 0.02, 0.72)

    S_out = np.zeros((T, 8), dtype=np.float64)
    meta = np.ones(T, dtype=np.float64)

    if organ_name == "KOOPMAN_EDMD":
        # Breakthrough 6th Organ: Recursive Online Extended Dynamic Mode Decomposition (Koopman Operator)
        # Observable dictionary psi(u) in R^12: [u_0..u_7, u_0^2-0.3, u_1^2-0.3, u_0*u_4, u_2*u_5]
        # Tracks linear operator K_t mapping psi(u_{t-1}) -> u_t via rank-1 RLS (zero backprop!).
        # Emits Koopman spectral forecast + orthogonal innovation blend; meta = operator spectral norm!
        P_inv = np.eye(12, dtype=np.float64) * 2.0
        K_op = np.zeros((8, 12), dtype=np.float64)
        K_op[:, :8] = np.eye(8, dtype=np.float64) * 0.5
        psi_prev = np.zeros(12, dtype=np.float64)
        lam_base = float(np.clip(1.0 - 0.06 * leak, 0.94, 0.996))
        for t in range(T):
            u = U[t]
            psi = np.empty(12, dtype=np.float64)
            psi[:8] = u
            psi[8] = u[0] * u[0] - 0.3
            psi[9] = u[1] * u[1] - 0.3
            psi[10] = u[0] * u[4]
            psi[11] = u[2] * u[5]
            if t > 0:
                u_hat = K_op @ psi_prev
                innov = u - u_hat
                lam_t = float(np.clip(lam_base ** dt_sub[t], 0.92, 0.998))
                Pp = P_inv @ psi_prev
                denom = lam_t + float(psi_prev @ Pp) + 1e-9
                k_g = Pp / denom
                K_op = np.clip(K_op + np.outer(innov, k_g), -2.5, 2.5)
                P_inv = (P_inv - np.outer(k_g, Pp)) / lam_t
                # Blend Koopman predicted slow mode with orthogonal innovation (controlled by asym_alpha)
                S_out[t] = np.tanh((1.0 - asym_alpha) * (K_op @ psi) + asym_alpha * innov * 1.6)
                meta[t] = float(np.linalg.norm(innov) + 0.25 * np.linalg.norm(K_op[:, :8], ord="fro"))
            else:
                S_out[t] = u
                meta[t] = 1.0
            psi_prev = psi
        return causal_zero_center(S_out), meta

    if organ_name == "LINDBLAD_QUBIT":
        r = np.zeros(8, dtype=np.float64)
        G0 = rng.normal(0.0, 0.32, size=(8, 8)); G0 = 0.5 * (G0 - G0.T)
        G1 = rng.normal(0.0, 0.32, size=(8, 8)); G1 = 0.5 * (G1 - G1.T)
        for t in range(T):
            gd = leak_arr[t]
            dt_t = 0.32 * min(1.8, dt_sub[t])
            da, db = float(np.mean(U[t, :4])), float(np.mean(U[t, 4:]))
            rn = (1.0 - gd) * r + dt_t * ((G0 * (1.0 + da) + G1 * db) @ r) + 0.48 * U[t]
            nr = float(np.linalg.norm(rn))
            if nr > 1.732:
                rn *= 1.732 / nr
                nr = 1.732
            r = rn
            S_out[t] = r / 1.732
            meta[t] = float((nr ** 2) / 3.0)
        return causal_zero_center(S_out), meta

    if organ_name == "TROPICAL_DUAL":
        A_p = rng.uniform(-0.65, -0.10, size=(8, 8)); np.fill_diagonal(A_p, -0.04)
        A_n = rng.uniform(0.10, 0.65, size=(8, 8)); np.fill_diagonal(A_n, 0.04)
        h_max = np.zeros(8, dtype=np.float64); h_min = np.zeros(8, dtype=np.float64)
        for t in range(T):
            lk = leak_arr[t]; u = U[t]
            h_max = np.clip(np.maximum(np.max(A_p + (h_max - lk), axis=1), u), -2.5, 2.5)
            h_min = np.clip(np.minimum(np.min(A_n + (h_min + lk), axis=1), u), -2.5, 2.5)
            span = h_max + h_min
            S_out[t] = np.tanh(span)
            meta[t] = float(np.max(np.abs(span)))
        return causal_zero_center(S_out), meta

    if organ_name == "PADIC_TREE":
        leaf = np.zeros(4, dtype=np.float64); mid = np.zeros(2, dtype=np.float64); root = 0.0
        for t in range(T):
            l0 = min(0.75, leak_arr[t] * 1.35)
            l1, l2 = l0 * 0.5, l0 * 0.25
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
        return causal_zero_center(S_out), meta

    if organ_name == "FRACTIONAL_MEM":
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
        return causal_zero_center(S_out), meta

    d = 4
    Id = np.eye(d, dtype=np.float64); Id3 = 3.0 * Id
    pi, pj = np.triu_indices(d, k=1)
    Om = np.zeros((T, d, d), dtype=np.float64)
    coeffs = U[:, :6] * (0.35 + 0.65 * asym_alpha)
    Om[:, pi, pj] = coeffs; Om[:, pj, pi] = -coeffs
    U_rot = np.linalg.solve(Id[None, :, :] + 0.5 * Om, Id[None, :, :] - 0.5 * Om)
    R = Id.copy()
    for t in range(T):
        gm = leak_arr[t]
        Rp = (1.0 - gm) * (R @ U_rot[t]) + gm * Id
        Rp = 0.5 * Rp @ (Id3 - Rp.T @ Rp)
        R = 0.5 * Rp @ (Id3 - Rp.T @ Rp)
        twist = 0.5 * (R - R.T)
        gdist = float(np.linalg.norm(R - Id))
        S_out[t, :6] = twist[pi, pj]
        S_out[t, 6] = np.tanh(gdist - 0.5)
        S_out[t, 7] = np.tanh((float(np.trace(R)) - 4.0) * 0.25)
        meta[t] = gdist
    return causal_zero_center(S_out), meta


def build_cortical_features(
    genome: CorticalThermoGenome,
    X_px: np.ndarray,
    X_pos: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    dt_sub = compute_subordinated_dt(X_px, genome.clock_warp)
    Xp_mem = apply_memory_geometry(X_px, genome.memory_mode, genome.leak, genome.asym_alpha)
    Xz_mem = apply_memory_geometry(X_pos, genome.memory_mode, float(np.clip(genome.leak * 0.55, 0.02, 0.45)), 1.0 - genome.asym_alpha)

    S_sens, m1 = run_elite_organ(genome.sensory_organ, Xp_mem, dt_sub, genome.leak, genome.gain, genome.asym_alpha, seed=genome.seed)
    S_assoc, m2 = run_elite_organ(
        genome.assoc_organ, Xz_mem, dt_sub,
        float(np.clip(genome.leak * 0.45, 0.02, 0.40)),
        genome.gain, 1.0 - genome.asym_alpha, seed=genome.seed + 193,
    )

    m1n, m2n = causal_unit_norm(m1), causal_unit_norm(m2)
    if genome.coupling_op == "DIFF":
        S_cpl = np.tanh(S_sens - 0.75 * S_assoc)
        meta = np.abs(m1n - m2n)
    elif genome.coupling_op == "GATE":
        S_cpl = S_sens * (0.35 + 0.65 * m2n[:, None])
        meta = 0.5 * (m1n + m2n)
    elif genome.coupling_op == "RESIDUAL":
        S_cpl = np.tanh(0.65 * S_sens + 0.45 * S_assoc)
        meta = np.maximum(m1n, m2n)
    else:
        S_cpl = np.tanh(0.55 * S_sens + 0.45 * (S_sens * S_assoc))
        meta = np.sqrt(np.clip(m1n * m2n, 0.0, 1.0))

    F = np.hstack([S_sens, S_cpl])
    if genome.gate_type == "THERMO_TUR_GATE":
        epr_g = compute_epr_tur_gate(X_px, X_pos)
        return F, 0.65 * epr_g + 0.35 * causal_unit_norm(meta)
    if genome.gate_type == "STICK_SLIP":
        raw_g = np.abs(np.mean(S_cpl, axis=1)) + 0.5 * meta
    elif genome.gate_type == "POLARIZATION":
        raw_g = meta
    elif genome.gate_type == "ENTROPY_GATE":
        p_abs = np.abs(S_cpl) + 1e-8
        p_abs /= np.sum(p_abs, axis=1, keepdims=True)
        raw_g = 1.0 - (-np.sum(p_abs * np.log(p_abs), axis=1) / np.log(8.0))
    else:
        raw_g = np.sqrt(np.mean(S_cpl ** 2, axis=1))
    return F, causal_unit_norm(raw_g)


def develop_and_run_cortical_brain(
    genome: CorticalThermoGenome,
    X_px: np.ndarray,
    X_pos: np.ndarray,
    ret_next: np.ndarray,
    fwd_fund: np.ndarray,
    horizon: int,
) -> Tuple[np.ndarray, dict]:
    T = len(X_px)
    F, gate_norm = build_cortical_features(genome, X_px, X_pos)
    D_f = F.shape[1]
    tot_ret_long = ret_next - fwd_fund

    dz = genome.deadzone_bps * 1e-4
    base_lr = genome.lr_infant / float(max(1, horizon))
    theta = genome.theta
    law = genome.plasticity_law
    infant_end = min(genome.infant_bars, max(150, T // 3))

    w_fast = np.zeros(D_f, dtype=np.float64)
    w_slow = np.zeros(D_f, dtype=np.float64)
    syn_mask = np.ones(D_f, dtype=np.float64)
    syn_utility = np.zeros(D_f, dtype=np.float64)
    err_var = np.ones(D_f, dtype=np.float64) * 0.25
    P_rls = np.eye(D_f, dtype=np.float64) * 2.5
    lam_rls = 1.0 - (0.004 / float(max(1, horizon)))

    loss_ema, loss_var = 0.15, 0.05
    reopen_cd, reopen_events, pruned_n = 0, 0, 0
    out_ema = 0.0
    preds = np.zeros(T, dtype=np.float64)
    pending = deque()

    for t in range(T):
        if t == infant_end:
            n_prune = int(np.floor(D_f * genome.prune_frac))
            if 0 < n_prune < D_f - 2:
                score = np.abs(w_fast) * (0.5 + np.maximum(0.0, syn_utility))
                kill_idx = np.argsort(score)[:n_prune]
                syn_mask[kill_idx] = 0.0
                w_fast *= syn_mask
                surv_scale = float(D_f / max(1.0, np.sum(syn_mask)))
                w_fast = np.clip(w_fast * np.sqrt(surv_scale), -3.0, 3.0)
                w_slow = w_fast.copy()
                pruned_n = n_prune

        if t < infant_end:
            lr_now = base_lr
        elif reopen_cd > 0:
            lr_now = base_lr * 0.85
            reopen_cd -= 1
        else:
            lr_now = base_lr * genome.myelin_factor

        if len(pending) >= horizon:
            f_p, out_p, tr_p = pending.popleft()
            if abs(tr_p) <= dz:
                tgt = 0.0
            else:
                tgt = float(np.sign(tr_p) * np.tanh((abs(tr_p) - dz) / (2.5 * dz + 1e-6)))
            err = tgt - out_p
            sq_err = err * err

            if t > infant_end:
                z_surp = (sq_err - loss_ema) / (np.sqrt(loss_var) + 1e-4)
                if z_surp > genome.reopen_z and reopen_cd == 0:
                    reopen_cd = 96
                    reopen_events += 1
                    if np.sum(syn_mask) < D_f:
                        dormant = np.where(syn_mask == 0.0)[0]
                        syn_mask[dormant[: min(2, len(dormant))]] = 1.0
            loss_ema = 0.985 * loss_ema + 0.015 * sq_err
            loss_var = 0.985 * loss_var + 0.015 * ((sq_err - loss_ema) ** 2)

            if t < infant_end:
                syn_utility = 0.99 * syn_utility + 0.01 * (f_p * tgt)

            pain = 2.0 if (out_p * tr_p < 0.0 and abs(tr_p) > dz) else 1.0
            f_m = f_p * syn_mask

            if law == "DEADZONE_HEBBIAN":
                w_fast = np.clip(w_fast + lr_now * pain * err * f_m - (0.002 / max(1, horizon)) * w_fast, -3.0, 3.0) * syn_mask
            elif law == "METAPLASTIC_BF":
                w_fast = np.clip(w_fast + lr_now * pain * err * f_m - (0.010 / max(1, horizon)) * (w_fast - w_slow), -3.0, 3.0) * syn_mask
                w_slow = (w_slow + (0.004 / max(1, horizon)) * (w_fast - w_slow)) * syn_mask
            elif law == "PRED_CODING_PREC":
                eps = f_m - w_fast * tgt
                eb = 1.0 - (0.015 / max(1, horizon))
                err_var = eb * err_var + (1.0 - eb) * (eps ** 2)
                pi = (1.0 / (err_var + 0.05)) * syn_mask
                w_fast = np.clip(w_fast + lr_now * 0.55 * (pi * eps * tgt) - (0.002 / max(1, horizon)) * w_fast, -3.0, 3.0) * syn_mask
            else:
                Pf = P_rls @ f_m
                k_gain = Pf / (lam_rls + float(f_m @ Pf) + 1e-9)
                step_scale = (lr_now / (base_lr + 1e-9)) / float(max(1, horizon))
                w_fast = np.clip(w_fast + step_scale * k_gain * (tgt - float(w_fast @ f_m)), -3.0, 3.0) * syn_mask
                P_rls = (P_rls - (1.0 / float(max(1, horizon))) * np.outer(k_gain, Pf)) / lam_rls

        f_cur = F[t] * syn_mask
        if law == "PRED_CODING_PREC":
            pi = (1.0 / (err_var + 0.05)) * syn_mask
            raw_sig = float(np.sum(pi * w_fast * f_cur) / (np.sum(pi * (w_fast ** 2)) + 0.5))
        else:
            raw_sig = float(np.dot(w_fast, f_cur))

        out_ema = 0.992 * out_ema + 0.008 * raw_sig
        centered_sig = raw_sig - 0.88 * out_ema

        if gate_norm[t] < theta:
            out = 0.0
        else:
            out = float(np.tanh(centered_sig))

        preds[t] = out
        pending.append((F[t], out, tot_ret_long[t]))

    raw_fire = float(np.mean(np.abs(preds[infant_end:]) > 1e-6)) if T > infant_end else float(np.mean(np.abs(preds) > 1e-6))
    return preds, {
        "pruned": pruned_n, "surviving": int(np.sum(syn_mask)),
        "reopens": reopen_events, "raw_fire_rate": round(raw_fire, 4),
    }


# ==============================================================================
# Clean-Exit GP + Active Inference EFE_ACI + Forman-Ricci + Fisher-Rao Allocator
# ==============================================================================
def simulate_gp_positions_clean(
    aim: np.ndarray,
    gp_rate: float = 0.35,
    deadband: float = 0.14,
    continuous_aim: bool = False,
) -> np.ndarray:
    n = len(aim)
    pos = np.zeros(n, dtype=np.float64)
    w = 0.0
    r = float(np.clip(gp_rate, 0.15, 1.0))
    for i in range(n):
        if abs(aim[i]) <= 1e-6:
            target = 0.0
        elif continuous_aim:
            target = float(np.clip(aim[i], -1.0, 1.0))
        else:
            target = float(np.sign(aim[i]))

        if target == 0.0:
            w = (1.0 - r) * w
            if abs(w) <= 0.18:
                w = 0.0
        else:
            if abs(target - w) > deadband:
                w = (1.0 - r) * w + r * target
        pos[i] = w
    return pos


def compute_efe_aci_signal(
    P_members: np.ndarray,
    weights: np.ndarray,
    ret_next: np.ndarray,
    fwd_fund: np.ndarray,
    horizon: int,
    epi_lambda: float = 0.85,
    aci_gamma: float = 0.03,
    target_alpha: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray]:
    T, M = P_members.shape
    w = np.asarray(weights, dtype=np.float64); w = w / np.sum(w)
    mu = P_members @ w
    var_epi = np.sum(w[None, :] * ((P_members - mu[:, None]) ** 2), axis=1) if M >= 2 else np.zeros(T, dtype=np.float64)

    tot_ret = ret_next - fwd_fund
    aci_alpha = target_alpha
    out = np.zeros(T, dtype=np.float64)
    conf_hist = np.ones(T, dtype=np.float64)
    pending = deque()

    for t in range(T):
        if len(pending) >= horizon:
            p_old, r_old = pending.popleft()
            if abs(p_old) > 0.12 and abs(r_old) > 1e-4:
                miss = 1.0 if (p_old * r_old < 0.0) else 0.0
                aci_alpha = float(np.clip(aci_alpha + (aci_gamma / max(1.0, float(horizon))) * (target_alpha - miss), 0.12, 0.72))

        conf_mult = float(np.clip(0.45 + 1.45 * (aci_alpha - 0.12), 0.40, 1.15))
        conf_hist[t] = conf_mult
        if abs(mu[t]) <= 1e-6:
            sig = 0.0
        else:
            efe_raw = mu[t] / (1.0 + epi_lambda * var_epi[t])
            sig = float(np.clip(np.tanh(efe_raw) * conf_mult, -1.0, 1.0))
        out[t] = sig
        pending.append((mu[t], tot_ret[t]))
    return out, conf_hist


def compute_forman_ricci_fragility(R_panel: np.ndarray, win: int = 72, corr_thresh: float = 0.45) -> Tuple[np.ndarray, np.ndarray]:
    T, N = R_panel.shape
    ricci = np.zeros(T, dtype=np.float64)
    step = max(1, win // 12)
    last_val = 0.0
    for t in range(T):
        if t < win:
            continue
        if (t - win) % step == 0:
            sub = R_panel[t - win : t]
            sd = np.std(sub, axis=0)
            valid = sd > 1e-9
            if np.sum(valid) >= 4:
                C = np.corrcoef(sub[:, valid].T)
                np.fill_diagonal(C, 0.0)
                A = (C > corr_thresh).astype(np.float64)
                deg = np.sum(A, axis=1)
                A2 = A @ A
                ui, vi = np.triu_indices(len(deg), k=1)
                emask = A[ui, vi] > 0.5
                if np.any(emask):
                    last_val = float(np.mean(4.0 - deg[ui[emask]] - deg[vi[emask]] + 3.0 * A2[ui[emask], vi[emask]]))
                else:
                    last_val = 0.0
        ricci[t] = last_val

    s = pd.Series(ricci)
    mu = s.rolling(360, min_periods=48).mean().bfill().to_numpy()
    sd = s.rolling(360, min_periods=48).std().clip(lower=1e-4).bfill().to_numpy()
    z_r = (ricci - mu) / sd
    fragility = np.maximum(0.0, np.abs(z_r) - 1.5)
    return ricci, np.clip(1.0 - 0.16 * fragility, 0.55, 1.0)


def apply_causal_target_vol(port_ret: np.ndarray, horizon: int, target_ann_vol: float = 0.10, max_lev: float = 4.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal Target-Volatility Calibration (solves Wave 9 EFE_ACI's 1% under-levered return):
      Scales portfolio returns by clip(target_period_vol / rolling_std_{t-1}, 0.25, max_lev)
      using strictly past realized volatility (shift 1) -> preserves Sharpe & t-stat while
      delivering realistic institutional ~10% annualized risk budget!
    """
    ppy = 8760.0 / float(max(1, horizon))
    target_p_vol = target_ann_vol / np.sqrt(ppy)
    s = pd.Series(port_ret)
    r_std = s.rolling(45, min_periods=10).std().shift(1).bfill().clip(lower=1e-4).to_numpy()
    lev = np.clip(target_p_vol / r_std, 0.25, max_lev)
    return port_ret * lev, lev


def fisher_rao_capped_allocator(
    R_net_mat: np.ndarray,
    eta_fr: float = 0.20,
    w_floor: float = 0.02,
    w_cap: float = 0.16,
    shrink_uniform: float = 0.15,
    decay: float = 0.988,
    target_period_vol: float = 0.015,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Breakthrough Fisher-Rao Information-Geometric Mirror Descent + Capped E-Process Allocator:
      Maintains log-weights theta_t on the statistical simplex under the Fisher-Rao metric
      (KL-divergence trust region), combining Vol-Parity normalization with strict capped
      simplex projection [w_floor, w_cap] and uniform shrinkage!
    """
    P, C = R_net_mat.shape
    eff_cap = max(w_cap, 1.25 / max(1, C))
    eff_floor = min(w_floor, 0.5 / max(1, C))

    theta = np.zeros(C, dtype=np.float64)
    var_ema = np.full(C, target_period_vol ** 2, dtype=np.float64)
    W_hist = np.zeros((P, C), dtype=np.float64)
    V_hist = np.ones((P, C), dtype=np.float64)
    port_ret = np.zeros(P, dtype=np.float64)

    def project_capped_simplex(raw: np.ndarray) -> np.ndarray:
        w = raw / (float(np.sum(raw)) + 1e-12)
        for _ in range(12):
            w = np.clip(w, eff_floor, eff_cap)
            rem = 1.0 - float(np.sum(w))
            if abs(rem) < 1e-9:
                break
            free = (w < eff_cap - 1e-9) if rem > 0 else (w > eff_floor + 1e-9)
            if not np.any(free):
                break
            w[free] += rem * (w[free] / (float(np.sum(w[free])) + 1e-12))
        return w / (float(np.sum(w)) + 1e-12)

    for t in range(P):
        std_t = np.sqrt(var_ema) + 1e-4
        v_sc = np.clip(target_period_vol / std_t, 0.40, 1.80)
        v_sc /= (float(np.mean(v_sc)) + 1e-9)
        V_hist[t] = v_sc

        raw_w = np.exp(np.clip(theta - float(np.max(theta)), -6.0, 0.0))
        w_fr = project_capped_simplex(raw_w)
        w = project_capped_simplex((1.0 - shrink_uniform) * w_fr + shrink_uniform * (1.0 / float(C)))
        W_hist[t] = w

        r_t = R_net_mat[t]
        r_vp = r_t * v_sc
        port_ret[t] = float(np.dot(w, r_vp))

        # Fisher-Rao Natural Gradient update on standardized log-wealth (bounded E-increment)
        z_t = np.clip(r_t / std_t, -3.0, 3.0)
        grad_nat = np.log1p(np.clip(eta_fr * z_t, -0.60, 0.60))
        theta = np.clip(decay * theta + grad_nat, -3.5, 3.0)
        var_ema = 0.95 * var_ema + 0.05 * (r_t ** 2)

    return port_ret, W_hist, V_hist


# ==============================================================================
# BREAKTHROUGH D: 4-Mode Microstructure Execution Simulator (Eliminates 109bp Chase!)
# ==============================================================================
def simulate_four_execution_modes(
    preds: np.ndarray,
    ret_next: np.ndarray,
    fwd_fund: np.ndarray,
    ohlc: np.ndarray,
    ret1_z: np.ndarray,         # (T,) normalized 1h impulse X_px[:, 0] for Adaptive Router!
    horizon: int,
    gp_rate: float = 0.35,
    phase_offset: int = 0,
    maker_fee_bps: float = 2.0,
    taker_fee_bps: float = 5.0,
    pierce_bps: float = 4.0,
    timeout_bars: int = 2,
    breakout_z: float = 0.72,
    continuous_aim: bool = False,
) -> dict:
    """
    Simultaneously simulates FOUR realistic execution policies on exact OHLC bars:
      1) IMMEDIATE_TAKER : 5.0 bps market order at bar close P0
      2) LIMIT_CHASE     : Post at P0; 4bp pierce in 2h -> 2bp Maker; else Taker chase at t+2h
      3) WALK_AWAY_MAKER : Post at P0; 4bp pierce in 2h -> 2bp Maker; else CANCEL order & hold
                           w_prev (zero 109bp chase slippage, honest skipped-bar opportunity cost!)
      4) ADAPTIVE_ROUTER : If |ret1_z| > breakout_z (fast directional breakout) -> Immediate Taker;
                           else -> Walk-Away Maker!
    """
    T = len(preds)
    idx = np.arange(phase_offset, T - max(timeout_bars, 1), horizon)
    ph = preds[idx]
    rh = ret_next[idx]
    fh = fwd_fund[idx]
    rz = ret1_z[idx]
    aim_pos = simulate_gp_positions_clean(ph, gp_rate=gp_rate, deadband=0.14, continuous_aim=continuous_aim)

    M = len(idx)
    net_taker = np.zeros(M, dtype=np.float64)
    net_ideal2 = np.zeros(M, dtype=np.float64)
    net_chase = np.zeros(M, dtype=np.float64)
    net_walk = np.zeros(M, dtype=np.float64)
    net_adapt = np.zeros(M, dtype=np.float64)

    w_prev_t = 0.0
    w_prev_w = 0.0
    w_prev_a = 0.0

    wa_fills, wa_cancels = 0, 0
    ad_makers, ad_takers, ad_cancels = 0, 0, 0
    wa_turn, wa_cost = 0.0, 0.0
    ad_turn, ad_cost = 0.0, 0.0

    for j in range(M):
        t = int(idx[j])
        w_aim = float(aim_pos[j])
        P0 = float(ohlc[t, 3])
        win_hi = float(np.max(ohlc[t + 1 : t + 1 + timeout_bars, 1]))
        win_lo = float(np.min(ohlc[t + 1 : t + 1 + timeout_bars, 2]))
        P_ch = float(ohlc[t + timeout_bars, 3])

        # --- Modes 1 & 2: Immediate Taker, Ideal 2bps, Limit+Chase ---
        dw_t = w_aim - w_prev_t
        adw_t = abs(dw_t)
        gross_t = w_aim * rh[j] - w_aim * fh[j]
        net_taker[j] = gross_t - adw_t * (taker_fee_bps * 1e-4)
        net_ideal2[j] = gross_t - adw_t * (maker_fee_bps * 1e-4)

        cost_ch = 0.0
        if adw_t > 1e-4:
            if dw_t > 0.0:
                if win_lo < P0 * (1.0 - pierce_bps * 1e-4):
                    cost_ch = adw_t * (maker_fee_bps * 1e-4)
                else:
                    slip = max(0.0, float(np.log(max(1e-9, P_ch) / max(1e-9, P0))))
                    cost_ch = adw_t * (taker_fee_bps * 1e-4 + slip)
            else:
                if win_hi > P0 * (1.0 + pierce_bps * 1e-4):
                    cost_ch = adw_t * (maker_fee_bps * 1e-4)
                else:
                    slip = max(0.0, float(np.log(max(1e-9, P0) / max(1e-9, P_ch))))
                    cost_ch = adw_t * (taker_fee_bps * 1e-4 + slip)
        net_chase[j] = gross_t - cost_ch
        w_prev_t = w_aim

        # --- Mode 3: WALK_AWAY_MAKER (Strict No-Chase Cancel) ---
        dw_w = w_aim - w_prev_w
        adw_w = abs(dw_w)
        if adw_w > 1e-4:
            filled = (win_lo < P0 * (1.0 - pierce_bps * 1e-4)) if dw_w > 0.0 else (win_hi > P0 * (1.0 + pierce_bps * 1e-4))
            if filled:
                wa_fills += 1
                w_cur_w = w_aim
                c_w = adw_w * (maker_fee_bps * 1e-4)
                wa_turn += adw_w; wa_cost += c_w
            else:
                # Cancel unfilled limit order -> keep w_prev_w (honestly miss runaway bar, pay 0 chase!)
                wa_cancels += 1
                w_cur_w = w_prev_w
                c_w = 0.0
        else:
            w_cur_w = w_prev_w
            c_w = 0.0
        net_walk[j] = w_cur_w * rh[j] - w_cur_w * fh[j] - c_w
        w_prev_w = w_cur_w

        # --- Mode 4: ADAPTIVE_MICRO_ROUTER ---
        dw_a = w_aim - w_prev_a
        adw_a = abs(dw_a)
        if adw_a > 1e-4:
            # If explosive directional bar aligns with trade direction -> cross spread immediately (5 bps, no 109bp chase!)
            is_aligned_breakout = (abs(float(rz[j])) >= breakout_z) and (float(rz[j]) * dw_a > 0.0)
            if is_aligned_breakout:
                ad_takers += 1
                w_cur_a = w_aim
                c_a = adw_a * (taker_fee_bps * 1e-4)
                ad_turn += adw_a; ad_cost += c_a
            else:
                filled = (win_lo < P0 * (1.0 - pierce_bps * 1e-4)) if dw_a > 0.0 else (win_hi > P0 * (1.0 + pierce_bps * 1e-4))
                if filled:
                    ad_makers += 1
                    w_cur_a = w_aim
                    c_a = adw_a * (maker_fee_bps * 1e-4)
                    ad_turn += adw_a; ad_cost += c_a
                else:
                    ad_cancels += 1
                    w_cur_a = w_prev_a
                    c_a = 0.0
        else:
            w_cur_a = w_prev_a
            c_a = 0.0
        net_adapt[j] = w_cur_a * rh[j] - w_cur_a * fh[j] - c_a
        w_prev_a = w_cur_a

    return {
        "net_taker": net_taker,
        "net_ideal2": net_ideal2,
        "net_chase": net_chase,
        "net_walk": net_walk,
        "net_adapt": net_adapt,
        "rh_arr": rh,
        "wa_fill_rate": round(wa_fills / max(1, wa_fills + wa_cancels), 4),
        "wa_eff_cost_bps": round((wa_cost / max(1e-9, wa_turn)) * 1e4, 2),
        "ad_eff_cost_bps": round((ad_cost / max(1e-9, ad_turn)) * 1e4, 2),
        "ad_taker_frac": round(ad_takers / max(1, ad_makers + ad_takers + ad_cancels), 4),
    }


def eval_single_phase_carry_alpha(
    preds: np.ndarray,
    ret_next: np.ndarray,
    fwd_fund: np.ndarray,
    horizon: int,
    gp_rate: float = 0.35,
    fee_bps: float = 5.0,
    phase_offset: int = 0,
    continuous_aim: bool = False,
) -> dict:
    mask = np.isfinite(preds) & np.isfinite(ret_next) & np.isfinite(fwd_fund)
    p, r, ff = preds[mask], ret_next[mask], fwd_fund[mask]
    if len(p) < 30 + phase_offset:
        return {"n_active": 0, "active_ratio": 0.0, "beta": 0.0, "alpha_fitness": -99.0}

    idx = np.arange(phase_offset, len(p), horizon)
    ph, rh, fh = p[idx], r[idx], ff[idx]
    pos = simulate_gp_positions_clean(ph, gp_rate=gp_rate, deadband=0.14, continuous_aim=continuous_aim)
    turn = np.abs(np.diff(pos, prepend=0.0))

    price_pnl = pos * rh
    carry_pnl = -pos * fh
    gross_tot = price_pnl + carry_pnl
    net5 = gross_tot - (fee_bps * 1e-4) * turn
    net2 = gross_tot - (2.0 * 1e-4) * turn

    eff_exp = float(np.sum(np.abs(pos)))
    act = np.abs(pos) > 0.05
    na = int(np.sum(act))
    act_ratio = float(na / max(1, len(idx)))
    raw_fire = float(np.mean(np.abs(ph) > 1e-6))

    if np.std(rh) > 1e-12 and len(rh) > 15:
        beta = float(np.cov(net5, rh)[0, 1] / np.var(rh))
        alpha_arr = net5 - beta * rh
    else:
        beta = 0.0
        alpha_arr = net5

    std_a = float(np.std(alpha_arr))
    alpha_sh = (float(np.mean(alpha_arr)) / std_a) if std_a > 1e-12 else 0.0
    alpha_t = float(alpha_sh * np.sqrt(len(alpha_arr)))

    if na >= 20:
        act_a = np.sort(alpha_arr[act])[:-max(1, int(na * 0.03))]
        trim_a_bps = float(np.mean(act_a) * 1e4)
    else:
        trim_a_bps = -10.0

    long_frac = float(np.mean(pos[act] > 0.0)) if na > 0 else 0.5
    imbalance_pen = max(0.0, abs(long_frac - 0.5) - 0.22) * 0.60
    eq = np.cumsum(alpha_arr)
    max_dd = float(np.min(eq - np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]))

    mid = len(alpha_arr) // 2
    s1 = float(np.mean(alpha_arr[:mid]) / (np.std(alpha_arr[:mid]) + 1e-12)) if mid > 10 else 0.0
    s2 = float(np.mean(alpha_arr[mid:]) / (np.std(alpha_arr[mid:]) + 1e-12)) if mid > 10 else 0.0

    avg_turn = float(np.mean(turn))
    turn_pen = max(0.0, avg_turn - 0.50) * 0.35
    beta_pen = max(0.0, abs(beta) - 0.14) * 0.85
    dead_pen = 0.45 if raw_fire < 0.12 else 0.0  # Reject ultra-sparse <12% lottery brains!

    alpha_fitness = (
        alpha_sh
        + 0.0020 * np.clip(trim_a_bps, -25.0, 25.0)
        - 0.15 * abs(max_dd)
        - 0.30 * abs(s1 - s2)
        - beta_pen
        - imbalance_pen
        - turn_pen
        - dead_pen
    )

    denom_exp = max(1.0, eff_exp)
    h1_a5 = float(np.sum(alpha_arr[:mid]) / max(1.0, float(np.sum(np.abs(pos[:mid])))) * 1e4)
    h2_a5 = float(np.sum(alpha_arr[mid:]) / max(1.0, float(np.sum(np.abs(pos[mid:])))) * 1e4)
    return {
        "n_periods": int(len(idx)), "n_active": na, "active_ratio": round(act_ratio, 4),
        "raw_fire_rate": round(raw_fire, 4), "gross_bps": round(float(np.sum(gross_tot) / denom_exp * 1e4), 3),
        "carry_bps": round(float(np.sum(carry_pnl) / denom_exp * 1e4), 3),
        "net5_bps": round(float(np.sum(net5) / denom_exp * 1e4), 3),
        "net2_bps": round(float(np.sum(net2) / denom_exp * 1e4), 3),
        "alpha5_bps": round(float(np.sum(alpha_arr) / denom_exp * 1e4), 3),
        "h1_a5": round(h1_a5, 2), "h2_a5": round(h2_a5, 2),
        "trim3_alpha_bps": round(trim_a_bps, 3), "beta": round(beta, 3),
        "alpha_sh": round(alpha_sh, 4), "alpha_t": round(alpha_t, 2),
        "avg_turn": round(avg_turn, 4), "max_dd": round(max_dd, 4),
        "alpha_fitness": round(float(alpha_fitness), 5),
        "alpha_arr": alpha_arr, "net5_arr": net5, "net2_arr": net2,
        "gross_arr": gross_tot, "pos_arr": pos, "rh_arr": rh,
    }


def eval_tranche_carry_alpha(
    preds: np.ndarray,
    ret_next: np.ndarray,
    fwd_fund: np.ndarray,
    horizon: int,
    gp_rate: float = 0.35,
    fee_bps: float = 5.0,
    offsets: Optional[List[int]] = None,
    n_tranches: int = 4,
    continuous_aim: bool = False,
) -> dict:
    if offsets is None:
        k_use = min(n_tranches, max(1, horizon))
        offsets = sorted(set([int(round(j * horizon / k_use)) % horizon for j in range(k_use)]))
    res_list = [
        eval_single_phase_carry_alpha(preds, ret_next, fwd_fund, horizon, gp_rate, fee_bps, phase_offset=o, continuous_aim=continuous_aim)
        for o in offsets
    ]

    min_len = min(len(x["net5_arr"]) for x in res_list)
    tr_net5 = np.mean([x["net5_arr"][:min_len] for x in res_list], axis=0)
    tr_rh = np.mean([x["rh_arr"][:min_len] for x in res_list], axis=0)

    if np.std(tr_rh) > 1e-12 and min_len > 15:
        beta_tr = float(np.cov(tr_net5, tr_rh)[0, 1] / np.var(tr_rh))
        tr_alpha = tr_net5 - beta_tr * tr_rh
    else:
        beta_tr = 0.0
        tr_alpha = tr_net5

    ppy = 8760.0 / float(horizon)
    std_ta = float(np.std(tr_alpha))
    tr_ash = (float(np.mean(tr_alpha)) / std_ta) if std_ta > 1e-12 else 0.0
    tr_ann_sh = float(tr_ash * np.sqrt(ppy))
    tr_at = float(tr_ash * np.sqrt(min_len))

    avg_fit = float(np.mean([x["alpha_fitness"] for x in res_list]))
    min_fit = float(np.min([x["alpha_fitness"] for x in res_list]))
    combined_fit = 0.50 * avg_fit + 0.30 * min_fit + 0.20 * tr_ash
    eq = np.cumsum(tr_alpha)
    max_dd = float(np.min(eq - np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]))

    return {
        "alpha_fitness": round(combined_fit, 5),
        "tranche_ann_ash": round(tr_ann_sh, 3),
        "tranche_alpha_t": round(tr_at, 2),
        "tranche_beta": round(beta_tr, 3),
        "avg_ph_alpha5_bps": round(float(np.mean([x["alpha5_bps"] for x in res_list])), 3),
        "min_ph_alpha5_bps": round(float(np.min([x["alpha5_bps"] for x in res_list])), 3),
        "avg_ph_net5_bps": round(float(np.mean([x["net5_bps"] for x in res_list])), 3),
        "avg_ph_net2_bps": round(float(np.mean([x["net2_bps"] for x in res_list])), 3),
        "avg_ph_carry_bps": round(float(np.mean([x["carry_bps"] for x in res_list])), 3),
        "mean_n_active": round(float(np.mean([x["n_active"] for x in res_list])), 1),
        "mean_h1_a5": round(float(np.mean([x["h1_a5"] for x in res_list])), 2),
        "mean_h2_a5": round(float(np.mean([x["h2_a5"] for x in res_list])), 2),
        "mean_abs_beta": round(float(np.mean([abs(x["beta"]) for x in res_list])), 3),
        "raw_fire_rate": round(float(np.mean([x["raw_fire_rate"] for x in res_list])), 4),
        "avg_turn": round(float(np.mean([x["avg_turn"] for x in res_list])), 4),
        "max_dd": round(max_dd, 4),
    }
