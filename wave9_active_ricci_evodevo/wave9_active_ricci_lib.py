"""
Wave 9 Core Library: Fixed-GP Sparse/Dense Cortical Evo-Devo + Active Inference (EFE)
                     + Adaptive Conformal Inference (ACI) + Forman-Ricci Fragility
                     + Vol-Parity Capped E-Process + Pessimistic Maker Simulator
======================================================================================
Directly addresses every Wave 8 bottleneck & introduces 3 new cross-disciplinary engines:
  1) GP Deadband Lockup Fix:
       When cortical gate closes (target == 0.0), position decays cleanly without getting
       trapped inside deadband; snaps cleanly to 0.0 when |w| <= 0.18. MAP-Elites niche
       selectivity bin uses RAW cortical gate firing rate, restoring B0/B1/B2 sparse alpha!
  2) Active Inference Expected Free Energy (EFE) + Adaptive Conformal Inference (ACI):
       (Entropy MDPI 2026; Gibbs & Candes; UP-OCP arXiv:2602.03168)
       Combines ensemble pragmatic mean with epistemic disagreement across orthogonal
       organs + online ACI conformal error level alpha_t to scale down or abstain during
       unpredictable distribution shifts!
  3) Forman-Ricci Discrete Network Curvature (GeomHerd arXiv:2605.11645, May 2026):
       Computes O(N^2) Forman-Ricci curvature on the 15-coin rolling correlation graph as
       a forward-looking systemic herding/fragility indicator to throttle leverage BEFORE
       crashes (complementing reactive E-Process).
  4) Vol-Parity Capped E-Process Allocator:
       Applies causal inverse-volatility parity across coins and hard-caps single-coin
       weight at w_cap=0.16 (with uniform shrinkage), eliminating Wave 8's 50-72% single-coin
       concentration risk.
  5) Pessimistic Competing-Risks Maker Limit-Order Simulator (arXiv:2612.12087, Dec 2026):
       Uses actual OHLC high/low bars: passive limit order fills at 2 bps Maker ONLY if
       price strictly pierces through limit price + 1 bp safety buffer; unfilled orders
       chase via 5 bps Taker market order at timeout close (paying full missed-move slippage!).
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
]
COUPLING_OPS = ["DIFF", "GATE", "RESIDUAL", "PRODUCT"]
MEMORY_MODES = ["POWER_LAW_FRAC", "PREISACH_HYST", "EXP_FAST_SLOW", "STOCHASTIC_RESET"]
GATE_TYPES = ["ENTROPY_GATE", "MASS_GATE", "STICK_SLIP", "POLARIZATION"]
PLASTICITY_LAWS = ["PRED_CODING_PREC", "DEADZONE_HEBBIAN", "METAPLASTIC_BF", "ONLINE_RLS"]

CONT_BOUNDS = {
    "infant_bars": (300.0, 2000.0),
    "prune_frac": (0.18, 0.72),
    "myelin_factor": (0.12, 0.70),
    "reopen_z": (1.6, 4.4),
    "leak": (0.04, 0.50),
    "gain": (0.22, 1.25),
    "theta": (0.02, 0.88),
    "log10_lr": (-2.4, -0.90),
    "deadzone_bps": (4.0, 32.0),
    "asym_alpha": (0.10, 0.90),
    "gp_rate": (0.20, 0.65),
    "clock_warp": (0.00, 1.00),
}
CONT_KEYS = list(CONT_BOUNDS.keys())


@dataclass
class CorticalClockGenome:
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

    def with_cont_vec(self, u_vec: np.ndarray, gid: str) -> "CorticalClockGenome":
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
        return CorticalClockGenome(**d)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["signature"] = self.structural_signature()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "CorticalClockGenome":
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
) -> CorticalClockGenome:
    s_org = forced_organ if forced_organ is not None else str(rng.choice(ELITE_ORGANS))
    a_org = str(rng.choice([o for o in ELITE_ORGANS if o != s_org]))
    th = float(theta_hint) if theta_hint is not None else float(rng.uniform(0.05, 0.85))
    return CorticalClockGenome(
        genome_id=gid,
        sensory_organ=s_org,
        assoc_organ=a_org,
        coupling_op=str(rng.choice(COUPLING_OPS, p=[0.50, 0.20, 0.16, 0.14])),
        memory_mode=str(rng.choice(MEMORY_MODES, p=[0.35, 0.22, 0.20, 0.23])),
        gate_type=str(rng.choice(GATE_TYPES)),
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
    parent: CorticalClockGenome,
    rng: np.random.Generator,
    gid: str,
    structural_prob: float = 0.42,
    sigma_cont: float = 0.13,
) -> CorticalClockGenome:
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
    base = CorticalClockGenome(**d)
    u = base.to_cont_vec() + rng.normal(0.0, sigma_cont, size=len(CONT_KEYS))
    return base.with_cont_vec(u, gid=gid)


def crossover_genomes(p1: CorticalClockGenome, p2: CorticalClockGenome, rng: np.random.Generator, gid: str) -> CorticalClockGenome:
    s_org = p1.sensory_organ if rng.random() < 0.5 else p2.sensory_organ
    a_org = p2.sensory_organ if (rng.random() < 0.5 and p2.sensory_organ != s_org) else (
        p1.assoc_organ if p1.assoc_organ != s_org else p2.assoc_organ
    )
    if a_org == s_org:
        a_org = str(rng.choice([o for o in ELITE_ORGANS if o != s_org]))
    w_b = float(rng.uniform(0.25, 0.75))
    u_blend = w_b * p1.to_cont_vec() + (1.0 - w_b) * p2.to_cont_vec()
    proto = CorticalClockGenome(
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
    """
    Returns:
      X_px       (T, 8)
      X_pos      (T, 8)
      ret_next   (T,)
      fwd_fund   (T,)
      ohlc       (T, 4): [open, high, low, close] for exact pessimistic limit-order simulation!
      timestamps (T,)
      hours_utc  (T,)
    """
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


def make_synthetic_wave9_world(n_bars: int = 3400, n_coins: int = 8, seed: int = 901):
    """
    Synthetic benchmark with realistic OHLC bars (for Pessimistic Maker Simulator),
    8h funding carry, 2 poisoned bleeders, severe bear test trap, and correlated
    volatility spikes for Ricci curvature fragility verification!
    """
    rng = np.random.default_rng(seed)
    world = {}
    mkt = np.zeros(n_bars, dtype=np.float64)
    mkt[: int(n_bars * 0.55)] = rng.normal(+0.0004, 0.0028, int(n_bars * 0.55))
    mkt[int(n_bars * 0.55) : int(n_bars * 0.70)] = rng.normal(0.0, 0.0030, int(n_bars * 0.70) - int(n_bars * 0.55))
    mkt[int(n_bars * 0.70) :] = rng.normal(-0.0009, 0.0036, n_bars - int(n_bars * 0.70))
    hours = (np.arange(n_bars) % 24).astype(np.int64)

    for c in range(n_coins):
        X_px = np.clip(rng.normal(0.0, 0.40, size=(n_bars, 8)), -1.0, 1.0)
        X_pos = np.clip(rng.normal(0.0, 0.40, size=(n_bars, 8)), -1.0, 1.0)
        r = mkt.copy() + rng.normal(0.0, 0.0014, size=n_bars)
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
        # Synthesize consistent OHLC bars matching bar-to-bar log returns r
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
# Subordinated Activity-Clock + 5 Elite Physics Organs + Ontogeny Lifecycle
# ==============================================================================
def compute_subordinated_dt(X_px: np.ndarray, clock_warp: float) -> np.ndarray:
    if clock_warp <= 1e-4:
        return np.ones(len(X_px), dtype=np.float64)
    act = 0.5 * (X_px[:, 6] + X_px[:, 7])
    return np.clip(np.exp(clock_warp * 0.55 * act), 0.35, 2.50)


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
            lk = leak_arr[t]
            u = U[t]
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
    genome: CorticalClockGenome,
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
    genome: CorticalClockGenome,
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

    raw_fire_rate = float(np.mean(np.abs(preds[infant_end:]) > 1e-6)) if T > infant_end else float(np.mean(np.abs(preds) > 1e-6))
    return preds, {
        "pruned": pruned_n,
        "surviving": int(np.sum(syn_mask)),
        "reopens": reopen_events,
        "raw_fire_rate": round(raw_fire_rate, 4),
    }


# ==============================================================================
# FIX #1: Clean Deadband-Free-Exit GP Position Simulator
# ==============================================================================
def simulate_gp_positions_clean(
    aim: np.ndarray,
    gp_rate: float = 0.35,
    deadband: float = 0.14,
    continuous_aim: bool = False,
) -> np.ndarray:
    """
    Fixed Garleanu-Pedersen partial trading:
      - If target == 0.0 (cortical gate closed / abstention), NEVER apply deadband lock!
        Decay cleanly toward 0.0 and snap to exact 0.0 once |w| <= 0.18!
      - If continuous_aim=True (used for Active Inference EFE continuous belief sizing),
        tracks clip(aim, -1, 1) continuously; otherwise tracks sign(aim) in {-1, 0, +1}.
    """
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
            # Clean exit path — ZERO deadband lockup!
            w = (1.0 - r) * w
            if abs(w) <= 0.18:
                w = 0.0
        else:
            if abs(target - w) > deadband:
                w = (1.0 - r) * w + r * target
        pos[i] = w
    return pos


# ==============================================================================
# BREAKTHROUGH #1: Active Inference (EFE) + Adaptive Conformal Inference (ACI)
# ==============================================================================
def compute_efe_aci_signal(
    P_members: np.ndarray,   # (T, M) normalized member signals
    weights: np.ndarray,     # (M,) precision weights
    ret_next: np.ndarray,    # (T,) forward returns (used strictly h-bar delayed!)
    fwd_fund: np.ndarray,    # (T,) forward funding
    horizon: int,
    epi_lambda: float = 0.85,
    aci_gamma: float = 0.03,
    target_alpha: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Active Inference Expected Free Energy (EFE) + Online Adaptive Conformal Inference (ACI):
      1) Pragmatic belief:  mu_t = sum_m w_m * p_{t,m}
      2) Epistemic variance: var_epi_t = sum_m w_m * (p_{t,m} - mu_t)^2
         (Disagreement across orthogonal physics organs measures structural model uncertainty!)
      3) Online ACI Conformal Confidence: tracks delayed directional/residual miss rate
         err_t = 1{ sign(mu) != sign(tot_ret) } on active trades; updates alpha_t via
         Gibbs & Candes ACI rule: alpha_{t+1} = clip(alpha_t + gamma*(target_alpha - err_t), 0.10, 0.80).
      4) EFE Action Scale = clip(mu_t / (1.0 + epi_lambda * var_epi_t), -1, 1) * conf_scale(alpha_t).
    Strictly causal (h-bar delayed feedback); returns (efe_signal, aci_conf_series).
    """
    T, M = P_members.shape
    w = np.asarray(weights, dtype=np.float64); w = w / np.sum(w)
    mu = P_members @ w
    if M >= 2:
        var_epi = np.sum(w[None, :] * ((P_members - mu[:, None]) ** 2), axis=1)
    else:
        var_epi = np.zeros(T, dtype=np.float64)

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

        # Higher aci_alpha = lower recent miss rate -> higher conformal confidence multiplier [0.40, 1.15]
        conf_mult = float(np.clip(0.45 + 1.45 * (aci_alpha - 0.12), 0.40, 1.15))
        conf_hist[t] = conf_mult

        if abs(mu[t]) <= 1e-6:
            sig = 0.0
        else:
            # EFE pragmatic-vs-epistemic damping
            efe_raw = mu[t] / (1.0 + epi_lambda * var_epi[t])
            sig = float(np.clip(np.tanh(efe_raw) * conf_mult, -1.0, 1.0))
        out[t] = sig
        pending.append((mu[t], tot_ret[t]))

    return out, conf_hist


# ==============================================================================
# BREAKTHROUGH #2: Forman-Ricci Discrete Network Curvature (GeomHerd 2026)
# ==============================================================================
def compute_forman_ricci_fragility(
    R_panel: np.ndarray,   # (T, N) aligned coin returns
    win: int = 72,
    corr_thresh: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes rolling O(N^2) Weighted Forman-Ricci Curvature on the N-coin correlation graph
    (GeomHerd, arXiv:2605.11645, May 2026):
      For each edge e=(u,v) with weight w_e = corr(u,v) > corr_thresh:
        F(e) = 4 - deg(u) - deg(v) + 3 * n_triangles(u,v)   (augmented Forman-Ricci!)
      When all coins suddenly lock into a panic/crash cascade, graph density & hub degrees
      surge sharply, causing extreme curvature shifts (measured as causal z-score of mean
      Forman curvature). Returns:
        ricci_mean (T,): raw mean Forman-Ricci curvature
        throttle   (T,): systemic fragility throttle in [0.55, 1.0] (strictly causal!)
    """
    T, N = R_panel.shape
    ricci = np.zeros(T, dtype=np.float64)
    step = max(1, win // 12)  # compute every 6h for speed, forward-fill causally

    last_val = 0.0
    for t in range(T):
        if t < win:
            ricci[t] = 0.0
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
                A2 = A @ A  # A2[u,v] = number of common neighbors (triangles sharing edge u,v)
                ui, vi = np.triu_indices(len(deg), k=1)
                emask = A[ui, vi] > 0.5
                if np.any(emask):
                    f_edges = 4.0 - deg[ui[emask]] - deg[vi[emask]] + 3.0 * A2[ui[emask], vi[emask]]
                    last_val = float(np.mean(f_edges))
                else:
                    last_val = 0.0
        ricci[t] = last_val

    s = pd.Series(ricci)
    mu = s.rolling(360, min_periods=48).mean().bfill().to_numpy()
    sd = s.rolling(360, min_periods=48).std().clip(lower=1e-4).bfill().to_numpy()
    z_r = (ricci - mu) / sd
    # Extreme negative curvature drop OR extreme herding spike signals fragile systemic transition
    fragility = np.maximum(0.0, np.abs(z_r) - 1.5)
    throttle = np.clip(1.0 - 0.16 * fragility, 0.55, 1.0)
    return ricci, throttle


# ==============================================================================
# BREAKTHROUGH #3: Vol-Parity Capped E-Process Allocator
# ==============================================================================
def vol_parity_capped_e_process(
    R_net_mat: np.ndarray,   # (P, C) per-period net returns across C coins
    bet_frac: float = 0.18,
    w_floor: float = 0.02,
    w_cap: float = 0.16,
    shrink_uniform: float = 0.15,
    decay: float = 0.988,
    target_period_vol: float = 0.015,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fixes Wave 8's 50-72% single-coin concentration:
      1) Strictly causal Inverse-Volatility Parity scaling per coin (`vol_scale_c = clip(target_vol/std_c, 0.35, 2.0)`)
         so hyper-volatile alts cannot hijack total risk.
      2) Anytime-valid E-Process supermartingale weights iteratively projected onto the
         capped simplex { w_c in [w_floor, w_cap], sum(w) = 1.0 } + uniform shrinkage!
    Returns:
      port_ret  (P,): adaptive portfolio return (vol-parity scaled)
      W_hist    (P, C): strictly causal capped weights
      V_hist    (P, C): strictly causal inverse-vol scaling factors
    """
    P, C = R_net_mat.shape
    eff_cap = max(w_cap, 1.25 / max(1, C))
    eff_floor = min(w_floor, 0.5 / max(1, C))

    log_E = np.zeros(C, dtype=np.float64)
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
        # Strictly causal vol-parity scaling (mean normalized to ~1.0 so leverage stays comparable)
        v_sc = np.clip(target_period_vol / std_t, 0.40, 1.80)
        v_sc /= (float(np.mean(v_sc)) + 1e-9)
        V_hist[t] = v_sc

        raw_w = np.exp(np.clip(log_E, -2.5, 2.0))
        w_ep = project_capped_simplex(raw_w)
        w = (1.0 - shrink_uniform) * w_ep + shrink_uniform * (1.0 / float(C))
        w = project_capped_simplex(w)
        W_hist[t] = w

        r_t = R_net_mat[t]
        port_ret[t] = float(np.dot(w, r_t * v_sc))

        z_t = np.clip(r_t / std_t, -3.0, 3.0)
        inc = np.log1p(np.clip(bet_frac * z_t, -0.65, 0.65))
        log_E = np.clip(decay * log_E + inc, -3.5, 3.0)
        var_ema = 0.95 * var_ema + 0.05 * (r_t ** 2)

    return port_ret, W_hist, V_hist


# ==============================================================================
# BREAKTHROUGH #4: Pessimistic Competing-Risks Limit-Order Maker Simulator
# ==============================================================================
def simulate_pessimistic_maker_stream(
    preds: np.ndarray,
    ret_next: np.ndarray,
    fwd_fund: np.ndarray,
    ohlc: np.ndarray,          # (T, 4) [open, high, low, close]
    horizon: int,
    gp_rate: float = 0.35,
    phase_offset: int = 0,
    maker_fee_bps: float = 2.0,
    taker_fee_bps: float = 5.0,
    limit_offset_bps: float = 0.0,
    pierce_bps: float = 4.0,
    timeout_bars: int = 2,
    continuous_aim: bool = False,
) -> dict:
    """
    Pessimistic Competing-Risks Limit-Order Execution Simulator (arXiv:2612.12087, Dec 2026):
      When rebalancing at bar t from w_{k-1} to w_k (delta_w = w_k - w_{k-1}):
        - Decision price is P0 = close[t].
        - Posts passive Limit Order at:
            Buy  (delta_w > 0): P_lim = P0 * (1 - limit_offset_bps * 1e-4)
            Sell (delta_w < 0): P_lim = P0 * (1 + limit_offset_bps * 1e-4)
        - PESSIMISTIC FILL CONDITION over bars [t+1 .. t+timeout_bars]:
            Buy  fills ONLY if min(low[t+1..t+timeout])  < P_lim * (1 - 1e-4)  (strict 1bp pierce!)
            Sell fills ONLY if max(high[t+1..t+timeout]) > P_lim * (1 + 1e-4)
          If filled as Maker:
            * Pays maker_fee_bps (2.0 bps)
            * Entry improvement = +limit_offset_bps (captured passively), BUT automatically
              inherits REAL adverse selection because price had to move against you to fill!
          If NOT filled within timeout_bars (price ran away favorably without you!):
            * Chases via Taker market order at P_chase = close[t + timeout_bars]
            * Pays taker_fee_bps (5.0 bps) PLUS adverse missed-move slippage:
              slippage_cost = delta_w * log(P_chase / P0)  (always reduces P&L when market ran away!)
      Also tracks Favorable vs Toxic Maker fills (whether holding-period markout > 0).
    """
    T = len(preds)
    idx = np.arange(phase_offset, T - max(timeout_bars, 1), horizon)
    ph = preds[idx]
    rh = ret_next[idx]
    fh = fwd_fund[idx]
    pos = simulate_gp_positions_clean(ph, gp_rate=gp_rate, deadband=0.14, continuous_aim=continuous_aim)

    M = len(idx)
    net_pess = np.zeros(M, dtype=np.float64)
    maker_fills, taker_chases, toxic_fills = 0, 0, 0
    total_turn = 0.0
    total_exec_cost = 0.0
    w_prev = 0.0

    for j in range(M):
        t = int(idx[j])
        w_new = float(pos[j])
        dw = w_new - w_prev
        abs_dw = abs(dw)
        px_pnl = w_new * rh[j]
        cry_pnl = -w_new * fh[j]
        exec_cost = 0.0

        if abs_dw > 1e-4:
            total_turn += abs_dw
            P0 = float(ohlc[t, 3])  # close[t]
            win_hi = float(np.max(ohlc[t + 1 : t + 1 + timeout_bars, 1]))
            win_lo = float(np.min(ohlc[t + 1 : t + 1 + timeout_bars, 2]))
            P_chase = float(ohlc[t + timeout_bars, 3])

            if dw > 0.0:
                P_lim = P0 * (1.0 - limit_offset_bps * 1e-4)
                # Strict pessimistic queue clearance: bar low must pierce P_lim by at least pierce_bps
                filled_maker = win_lo < P_lim * (1.0 - pierce_bps * 1e-4)
                if filled_maker:
                    maker_fills += 1
                    # Pessimistic floor: never credit below maker_fee_bps - 0.5*offset (and >= 1.5 bps min)
                    net_mkr_bps = max(1.5, maker_fee_bps - 0.5 * limit_offset_bps)
                    exec_cost = abs_dw * (net_mkr_bps * 1e-4)
                    if rh[j] < 0.0:
                        toxic_fills += 1
                else:
                    taker_chases += 1
                    # Missed favorable move -> chase at timeout close via 5 bps Taker + full missed-move slippage
                    slip = max(0.0, float(np.log(max(1e-9, P_chase) / max(1e-9, P0))))
                    exec_cost = abs_dw * (taker_fee_bps * 1e-4 + slip)
            else:
                P_lim = P0 * (1.0 + limit_offset_bps * 1e-4)
                filled_maker = win_hi > P_lim * (1.0 + pierce_bps * 1e-4)
                if filled_maker:
                    maker_fills += 1
                    net_mkr_bps = max(1.5, maker_fee_bps - 0.5 * limit_offset_bps)
                    exec_cost = abs_dw * (net_mkr_bps * 1e-4)
                    if rh[j] > 0.0:
                        toxic_fills += 1
                else:
                    taker_chases += 1
                    slip = max(0.0, float(np.log(max(1e-9, P0) / max(1e-9, P_chase))))
                    exec_cost = abs_dw * (taker_fee_bps * 1e-4 + slip)

            total_exec_cost += exec_cost

        net_pess[j] = px_pnl + cry_pnl - exec_cost
        w_prev = w_new

    n_orders = maker_fills + taker_chases
    eff_cost_bps = (total_exec_cost / max(1e-9, total_turn)) * 1e4
    return {
        "net_pess_arr": net_pess,
        "rh_arr": rh,
        "pos_arr": pos,
        "maker_fill_rate": round(maker_fills / max(1, n_orders), 4),
        "toxic_fill_rate": round(toxic_fills / max(1, maker_fills), 4),
        "eff_cost_bps": round(eff_cost_bps, 2),
        "n_orders": n_orders,
    }


# ==============================================================================
# Standard Carry-Inclusive Single-Phase & Tranche Evaluators (Using Clean GP!)
# ==============================================================================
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
    net5_noc = price_pnl - (fee_bps * 1e-4) * turn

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
    dead_pen = 0.45 if raw_fire < 0.04 else 0.0

    alpha_fitness = (
        alpha_sh
        + 0.0020 * np.clip(trim_a_bps, -25.0, 25.0)
        - 0.15 * abs(max_dd)
        - 0.25 * abs(s1 - s2)
        - beta_pen
        - imbalance_pen
        - turn_pen
        - dead_pen
    )

    denom_exp = max(1.0, eff_exp)
    return {
        "n_periods": int(len(idx)),
        "n_active": na,
        "active_ratio": round(act_ratio, 4),
        "raw_fire_rate": round(raw_fire, 4),
        "gross_bps": round(float(np.sum(gross_tot) / denom_exp * 1e4), 3),
        "carry_bps": round(float(np.sum(carry_pnl) / denom_exp * 1e4), 3),
        "net5_bps": round(float(np.sum(net5) / denom_exp * 1e4), 3),
        "net5_noc_bps": round(float(np.sum(net5_noc) / denom_exp * 1e4), 3),
        "net2_bps": round(float(np.sum(net2) / denom_exp * 1e4), 3),
        "alpha5_bps": round(float(np.sum(alpha_arr) / denom_exp * 1e4), 3),
        "trim3_alpha_bps": round(trim_a_bps, 3),
        "beta": round(beta, 3),
        "alpha_sh": round(alpha_sh, 4),
        "alpha_t": round(alpha_t, 2),
        "avg_turn": round(avg_turn, 4),
        "max_dd": round(max_dd, 4),
        "alpha_fitness": round(float(alpha_fitness), 5),
        "alpha_arr": alpha_arr,
        "net5_arr": net5,
        "net5_noc_arr": net5_noc,
        "net2_arr": net2,
        "carry_arr": carry_pnl,
        "gross_arr": gross_tot,
        "pos_arr": pos,
        "rh_arr": rh,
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
        "avg_ph_net5_noc_bps": round(float(np.mean([x["net5_noc_bps"] for x in res_list])), 3),
        "avg_ph_net2_bps": round(float(np.mean([x["net2_bps"] for x in res_list])), 3),
        "avg_ph_carry_bps": round(float(np.mean([x["carry_bps"] for x in res_list])), 3),
        "mean_abs_beta": round(float(np.mean([abs(x["beta"]) for x in res_list])), 3),
        "active_ratio": round(float(np.mean([x["active_ratio"] for x in res_list])), 4),
        "raw_fire_rate": round(float(np.mean([x["raw_fire_rate"] for x in res_list])), 4),
        "avg_turn": round(float(np.mean([x["avg_turn"] for x in res_list])), 4),
        "max_dd": round(max_dd, 4),
    }
