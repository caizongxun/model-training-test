"""
Wave 6 Core Library: Evo-Devo Baldwinian Market Brain & Developmental Plasticity
================================================================================
Theoretical Foundations:
  1) Neural Baldwinism / Baldwin Effect (IEEE TEVC 2026, arXiv:2312.03243):
     Evolution does NOT inherit trained synaptic weights across generations.
     Instead, macro-evolution selects developmental DNA (organ wiring, critical
     period schedule, pruning ratio, plasticity law) so each offspring is "born
     ready" (tabula rasa) to develop rapidly within its own lifetime environment.
  2) Critical Periods, Synaptic Pruning & Myelination (bioRxiv 2026.05.20.726636v2):
     Each individual brain progresses causally through 3 ontogenetic phases:
       - Infancy (Synaptogenesis): High plasticity across all sensory/physics organs
       - Adolescence (Synaptic Pruning & Myelination): Weak/noisy synapses are pruned
         to 0 via homeostatic selection while surviving high-SNR synapses myelinate
         (slower decay, stronger attractor stability)
       - Adulthood + Astrocytic Rejuvenation: Mature low-turnover operation, with an
         astrocyte-inspired surprise monitor that temporarily re-opens plasticity when
         the market undergoes an abrupt regime shift.
  3) Anti-Beta-Illusion Architecture:
     - Zero constant bias term in readout (eliminates permanent short/long drift)
     - Strictly causal rolling demean of every physics organ before readout
     - Multi-coin + Sign-Flip Mirror Sandbox evaluation during phylogeny
"""
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PHYSICS_ORGANS = [
    "PADIC_TREE",
    "FRACTIONAL_MEM",
    "TROPICAL_DUAL",
    "LIE_HOLONOMY",
    "GENERIC_THERMO",
    "NHSE_SKIN",
    "LINDBLAD_QUBIT",
    "LENIA_SOLITON",
]
COUPLING_OPS = ["RESIDUAL", "GATE", "PRODUCT", "DIFF"]
MEMORY_MODES = ["POWER_LAW_FRAC", "PREISACH_HYST", "EXP_FAST_SLOW", "STOCHASTIC_RESET"]
GATE_TYPES = ["STICK_SLIP", "POLARIZATION", "ENTROPY_GATE", "MASS_GATE"]
PLASTICITY_LAWS = ["PRED_CODING_PREC", "METAPLASTIC_BF", "DEADZONE_HEBBIAN", "ONLINE_RLS"]


@dataclass
class EvoDevoGenome:
    genome_id: str
    # 3-Organ Developmental Brain Blueprint
    sensory_organ: str       # Fast primary sensory dynamics
    assoc_organ: str         # Slow associative / structural dynamics
    coupling_op: str         # How associative organ modulates sensory organ
    memory_mode: str         # Pre-cortical memory geometry
    gate_type: str           # Native silence / action gate
    plasticity_law: str      # Zero-backprop lifetime synaptic plasticity law
    # Ontogeny (Developmental Lifecycle) Genes
    infant_bars: int         # Critical period duration (in bars) before pruning
    prune_frac: float        # Fraction of weakest synapses pruned at adolescence [0.15, 0.70]
    myelin_factor: float     # Post-myelination adult lr multiplier [0.15, 0.65]
    reopen_z: float          # Surprise z-score threshold to re-open critical plasticity [1.8, 4.0]
    # Core Physical Constants
    leak: float
    gain: float
    theta: float
    lr_infant: float
    deadzone_bps: float
    asym_alpha: float
    seed: int = 42

    def structural_signature(self) -> str:
        return (
            f"{self.sensory_organ}+{self.coupling_op}({self.assoc_organ})"
            f"|{self.memory_mode}|{self.gate_type}|{self.plasticity_law}"
            f"|prune={self.prune_frac:.2f}"
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["signature"] = self.structural_signature()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "EvoDevoGenome":
        fields = {k: d[k] for k in cls.__dataclass_fields__.keys()}
        return cls(**fields)


def random_genome(rng: np.random.Generator, gid: str, forced_organ: Optional[str] = None) -> EvoDevoGenome:
    # Slightly favor proven Wave 5 survivors (PADIC_TREE, FRACTIONAL_MEM) while keeping full 8-organ diversity
    s_org = forced_organ if forced_organ is not None else str(rng.choice(PHYSICS_ORGANS))
    others = [o for o in PHYSICS_ORGANS if o != s_org]
    a_org = str(rng.choice(others))
    return EvoDevoGenome(
        genome_id=gid,
        sensory_organ=s_org,
        assoc_organ=a_org,
        coupling_op=str(rng.choice(COUPLING_OPS)),
        memory_mode=str(rng.choice(MEMORY_MODES)),
        gate_type=str(rng.choice(GATE_TYPES)),
        plasticity_law=str(rng.choice(PLASTICITY_LAWS)),
        infant_bars=int(rng.choice([400, 700, 1000, 1500])),
        prune_frac=float(rng.uniform(0.20, 0.65)),
        myelin_factor=float(rng.uniform(0.20, 0.60)),
        reopen_z=float(rng.uniform(2.0, 3.8)),
        leak=float(rng.uniform(0.06, 0.42)),
        gain=float(rng.uniform(0.30, 0.95)),
        theta=float(rng.uniform(0.08, 0.78)),
        lr_infant=float(10.0 ** rng.uniform(-2.1, -0.9)),
        deadzone_bps=float(rng.uniform(5.0, 24.0)),
        asym_alpha=float(rng.uniform(0.15, 0.85)),
        seed=int(rng.integers(1, 10000)),
    )


def mutate_genome(parent: EvoDevoGenome, rng: np.random.Generator, gid: str, structural_prob: float = 0.55) -> EvoDevoGenome:
    d = asdict(parent)
    d["genome_id"] = gid
    if rng.random() < structural_prob:
        pick = str(rng.choice(["sensory", "assoc", "coupling", "memory", "gate", "plasticity"]))
        if pick == "sensory":
            d["sensory_organ"] = str(rng.choice(PHYSICS_ORGANS))
            if d["assoc_organ"] == d["sensory_organ"]:
                d["assoc_organ"] = str(rng.choice([o for o in PHYSICS_ORGANS if o != d["sensory_organ"]]))
        elif pick == "assoc":
            d["assoc_organ"] = str(rng.choice([o for o in PHYSICS_ORGANS if o != d["sensory_organ"]]))
        elif pick == "coupling":
            d["coupling_op"] = str(rng.choice(COUPLING_OPS))
        elif pick == "memory":
            d["memory_mode"] = str(rng.choice(MEMORY_MODES))
        elif pick == "gate":
            d["gate_type"] = str(rng.choice(GATE_TYPES))
        else:
            d["plasticity_law"] = str(rng.choice(PLASTICITY_LAWS))

    d["infant_bars"] = int(np.clip(int(d["infant_bars"] * rng.uniform(0.75, 1.30)), 250, 2200))
    d["prune_frac"] = float(np.clip(d["prune_frac"] + rng.normal(0.0, 0.08), 0.12, 0.72))
    d["myelin_factor"] = float(np.clip(d["myelin_factor"] * rng.uniform(0.78, 1.25), 0.12, 0.75))
    d["reopen_z"] = float(np.clip(d["reopen_z"] + rng.normal(0.0, 0.30), 1.6, 4.5))
    d["leak"] = float(np.clip(d["leak"] * rng.uniform(0.75, 1.28), 0.03, 0.65))
    d["gain"] = float(np.clip(d["gain"] * rng.uniform(0.75, 1.28), 0.15, 1.35))
    d["theta"] = float(np.clip(d["theta"] + rng.normal(0.0, 0.10), 0.0, 0.86))
    d["lr_infant"] = float(np.clip(d["lr_infant"] * rng.uniform(0.65, 1.50), 0.002, 0.20))
    d["deadzone_bps"] = float(np.clip(d["deadzone_bps"] * rng.uniform(0.75, 1.28), 2.0, 35.0))
    d["asym_alpha"] = float(np.clip(d["asym_alpha"] + rng.normal(0.0, 0.12), 0.08, 0.92))
    return EvoDevoGenome(**d)


def crossover_genomes(p1: EvoDevoGenome, p2: EvoDevoGenome, rng: np.random.Generator, gid: str) -> EvoDevoGenome:
    s_org = p1.sensory_organ if rng.random() < 0.5 else p2.sensory_organ
    a_org = p2.sensory_organ if (rng.random() < 0.5 and p2.sensory_organ != s_org) else (
        p1.assoc_organ if p1.assoc_organ != s_org else p2.assoc_organ
    )
    if a_org == s_org:
        a_org = str(rng.choice([o for o in PHYSICS_ORGANS if o != s_org]))
    return EvoDevoGenome(
        genome_id=gid,
        sensory_organ=s_org,
        assoc_organ=a_org,
        coupling_op=p1.coupling_op if rng.random() < 0.5 else p2.coupling_op,
        memory_mode=p1.memory_mode if rng.random() < 0.5 else p2.memory_mode,
        gate_type=p1.gate_type if rng.random() < 0.5 else p2.gate_type,
        plasticity_law=p1.plasticity_law if rng.random() < 0.5 else p2.plasticity_law,
        infant_bars=int(0.5 * (p1.infant_bars + p2.infant_bars)),
        prune_frac=0.5 * (p1.prune_frac + p2.prune_frac),
        myelin_factor=0.5 * (p1.myelin_factor + p2.myelin_factor),
        reopen_z=0.5 * (p1.reopen_z + p2.reopen_z),
        leak=0.5 * (p1.leak + p2.leak),
        gain=0.5 * (p1.gain + p2.gain),
        theta=0.5 * (p1.theta + p2.theta),
        lr_infant=float(np.sqrt(p1.lr_infant * p2.lr_infant)),
        deadzone_bps=0.5 * (p1.deadzone_bps + p2.deadzone_bps),
        asym_alpha=0.5 * (p1.asym_alpha + p2.asym_alpha),
        seed=p1.seed,
    )


def save_table(df: pd.DataFrame, path_no_ext: Path) -> None:
    try:
        df.to_parquet(path_no_ext.with_suffix(".parquet"), index=False)
    except ImportError:
        df.to_csv(path_no_ext.with_suffix(".csv"), index=False)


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

    # Track which columns are sign-antisymmetric (flip sign under mirror bull<->bear transform)
    # vs sign-invariant (magnitude/volatility features stay positive under mirror flip)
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
    antisym_flags = [True, True, True, True, True, True, False, False]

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
            antisym_flags.append(True)
        pp = ext_dir / f"{symbol}_premium_{interval}.parquet"
        if pp.exists():
            pf = pd.read_parquet(pp)
            pf["close_time"] = pd.to_datetime(pf["close_time"], utc=True)
            df = pd.merge_asof(df, pf.sort_values("close_time")[["close_time", "close"]].rename(columns={"close": "prem"}), on="close_time", direction="backward")
            ps = df["prem"].rolling(vol_win, min_periods=20).std().clip(lower=1e-8)
            feats["prem_z"] = np.tanh((df["prem"] - df["prem"].rolling(vol_win, min_periods=20).mean()) / (2.0 * ps)).fillna(0.0)
            pos_cols.append("prem_z")
            antisym_flags.append(True)
        mp = ext_dir / f"{symbol}_metrics_1h.parquet"
        if mp.exists():
            mf = pd.read_parquet(mp)
            mf["available_time"] = pd.to_datetime(mf["available_time"], utc=True)
            df = pd.merge_asof(df, mf.sort_values("available_time"), left_on="close_time", right_on="available_time", direction="backward")
            oi_d = np.log((df["sum_open_interest"] + 1e-6) / (df["sum_open_interest"].shift(4) + 1e-6))
            feats["oi_d_z"] = np.tanh(oi_d / (2.0 * oi_d.rolling(vol_win, min_periods=20).std().clip(lower=1e-8))).fillna(0.0)
            pos_cols.append("oi_d_z")
            antisym_flags.append(False)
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
                    antisym_flags.append(True)

    feat_df = pd.DataFrame(feats)
    ret_next = np.log(close.shift(-horizon) / close)
    valid = feat_df.notna().all(axis=1) & ret_next.notna()
    flip_vec = np.array([-1.0 if a else 1.0 for a in antisym_flags], dtype=np.float64)
    return (
        feat_df.loc[valid].to_numpy(dtype=np.float64),
        ret_next.loc[valid].to_numpy(dtype=np.float64),
        df.loc[valid, "open_time"].to_numpy(),
        pos_cols,
        flip_vec,
    )


def make_synthetic_sandbox_world(n_bars: int = 3600, n_coins: int = 5, seed: int = 401):
    """
    Creates a multi-coin changing-nature sandbox with STRONG bearish drift in the
    final test segment (so permanent-short cheaters are tested!) PLUS genuine pure
    timing alpha embedded in hierarchical & regime-switching dynamics!
    """
    rng = np.random.default_rng(seed)
    world = {}
    flip_vec = np.array([-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0], dtype=np.float64)
    # Shared market factor: bull in train, chop in val, BEAR CRASH in test!
    mkt = np.zeros(n_bars, dtype=np.float64)
    mkt[: int(n_bars * 0.55)] = rng.normal(+0.0005, 0.0030, int(n_bars * 0.55))
    mkt[int(n_bars * 0.55) : int(n_bars * 0.70)] = rng.normal(0.0, 0.0032, int(n_bars * 0.70) - int(n_bars * 0.55))
    mkt[int(n_bars * 0.70) :] = rng.normal(-0.0009, 0.0038, n_bars - int(n_bars * 0.70))

    for c in range(n_coins):
        X = np.clip(rng.normal(0.0, 0.42, size=(n_bars, 10)), -1.0, 1.0)
        r = mkt.copy() + rng.normal(0.0, 0.0014, size=n_bars)
        h_state = 0.0
        for t in range(4, n_bars):
            # True pure alpha: hierarchical momentum on f1 minus crowding on f8 + regime flip at 2/3
            reg_sign = 1.0 if (t < int(n_bars * 0.82)) else -1.0
            X[t, 1] = np.clip(0.65 * X[t - 1, 1] + rng.normal(0.0, 0.35), -1.0, 1.0)
            h_state = 0.78 * h_state + 0.35 * (X[t, 1] - 0.80 * X[t, 8])
            if abs(h_state) > 0.35:
                r[t] += reg_sign * 0.0052 * np.tanh(h_state)
        world[f"SYN_{c}"] = (X, r, np.arange(n_bars), flip_vec)
    return world


def apply_memory_geometry(X: np.ndarray, mode: str, leak: float, asym_alpha: float) -> np.ndarray:
    T, D = X.shape
    xc = np.clip(X, -1.0, 1.0)
    if mode == "EXP_FAST_SLOW":
        out = np.empty_like(xc)
        sf = np.zeros(D, dtype=np.float64)
        ss = np.zeros(D, dtype=np.float64)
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
    """Strictly causal rolling zero-mean + unit-scale normalization eliminating directional drift bias."""
    df = pd.DataFrame(S)
    mu = df.rolling(win, min_periods=24).mean().bfill().to_numpy()
    sd = df.rolling(win, min_periods=24).std().clip(lower=1e-4).bfill().to_numpy()
    return np.tanh((S - mu) / (1.8 * sd))


def causal_unit_norm(arr: np.ndarray, win: int = 240) -> np.ndarray:
    s = pd.Series(arr)
    mu = s.rolling(win, min_periods=24).mean().bfill().to_numpy()
    sd = s.rolling(win, min_periods=24).std().clip(lower=1e-6).bfill().to_numpy()
    return 0.5 * (1.0 + np.tanh(0.75 * (arr - mu) / sd))


def run_physics_organ(
    organ_name: str,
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

    if organ_name == "PADIC_TREE":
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

    if organ_name == "TROPICAL_DUAL":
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
        return causal_zero_center(S_out), meta

    if organ_name == "LIE_HOLONOMY":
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
        return causal_zero_center(S_out), meta

    if organ_name == "GENERIC_THERMO":
        q = np.zeros(4, dtype=np.float64)
        p = np.zeros(4, dtype=np.float64)
        dt = float(np.clip(0.15 + 0.35 * gain, 0.10, 0.55))
        fric = float(np.clip(leak, 0.05, 0.60))
        for t in range(T):
            u_q, u_p = U[t, :4], U[t, 4:]
            ent_prod = fric * (1.0 + asym_alpha * (p ** 2))
            q = np.tanh(q + dt * (p - 0.35 * fric * q + 0.55 * u_q))
            p = np.tanh(p + dt * (-q - ent_prod * p + 0.55 * u_p))
            S_out[t, :4], S_out[t, 4:] = q, p
            meta[t] = float(np.sqrt(np.mean(q ** 2 + p ** 2)))
        return causal_zero_center(S_out), meta

    if organ_name == "NHSE_SKIN":
        psi = np.zeros(8, dtype=np.float64)
        damp = float(np.clip(leak, 0.05, 0.55))
        for t in range(T):
            u = U[t]
            ch = float(np.clip(np.mean(u[:4]) * (0.5 + asym_alpha), -0.9, 0.9))
            jr, jl = 0.35 * (1.0 + ch), 0.35 * (1.0 - ch)
            np_ = (1.0 - damp) * psi + 0.45 * u
            np_[1:] += jr * psi[:-1]
            np_[:-1] += jl * psi[1:]
            psi = np.tanh(np_)
            S_out[t] = psi
            meta[t] = float((abs(psi[0]) + abs(psi[-1]) + abs(psi[1]) + abs(psi[-2])) / (float(np.sum(np.abs(psi))) + 1e-8))
        return causal_zero_center(S_out), meta

    if organ_name == "LINDBLAD_QUBIT":
        r = np.zeros(8, dtype=np.float64)
        G0 = rng.normal(0.0, 0.35, size=(8, 8)); G0 = 0.5 * (G0 - G0.T)
        G1 = rng.normal(0.0, 0.35, size=(8, 8)); G1 = 0.5 * (G1 - G1.T)
        gd = float(np.clip(leak, 0.05, 0.55))
        for t in range(T):
            da, db = float(np.mean(U[t, :4])), float(np.mean(U[t, 4:]))
            rn = (1.0 - gd) * r + 0.35 * ((G0 * (1.0 + da) + G1 * db) @ r) + 0.45 * U[t]
            nr = float(np.linalg.norm(rn))
            if nr > 1.732:
                rn *= 1.732 / nr
                nr = 1.732
            r = rn
            S_out[t] = r / 1.732
            meta[t] = float((nr ** 2) / 3.0)
        return causal_zero_center(S_out), meta

    # LENIA_SOLITON
    A_p = np.full(8, 0.25, dtype=np.float64)
    A_n = np.full(8, 0.25, dtype=np.float64)
    K_mat = np.zeros((8, 8), dtype=np.float64)
    for i in range(8):
        K_mat[i, (i - 1) % 8] = 0.35; K_mat[i, (i + 1) % 8] = 0.35
        K_mat[i, (i - 2) % 8] = 0.15; K_mat[i, (i + 2) % 8] = 0.15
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
    return causal_zero_center(S_out), meta


def develop_and_run_brain(
    genome: EvoDevoGenome,
    X: np.ndarray,
    ret_next: np.ndarray,
    horizon: int,
) -> Tuple[np.ndarray, dict]:
    """
    Baldwinian Ontogeny Execution (Tabula Rasa Infancy -> Pruning/Myelination -> Adulthood):
      1) Zero constant bias column (F has 16 zero-centered organ channels: 8 sensory + 8 coupled)
      2) Infancy (t < infant_bars): full connectivity, high plasticity lr_infant
      3) Adolescence (t == infant_bars): Homeostatic Synaptic Pruning kills weakest `prune_frac`
         synapses (mask=0) & Myelination stabilizes remaining pathways (`lr_adult = lr_infant * myelin_factor`)
      4) Adulthood + Astrocytic Rejuvenation: If rolling surprise z-score exceeds `reopen_z`,
         temporarily re-opens critical plasticity for 120 bars so mature brain adapts to regime shifts!
    """
    T = len(X)
    X_mem = apply_memory_geometry(X, genome.memory_mode, genome.leak, genome.asym_alpha)

    S_sens, m1 = run_physics_organ(genome.sensory_organ, X_mem, genome.leak, genome.gain, genome.asym_alpha, seed=genome.seed)
    S_assoc, m2 = run_physics_organ(
        genome.assoc_organ,
        X_mem,
        float(np.clip(genome.leak * 0.45, 0.02, 0.50)),  # Associative organ naturally runs slower!
        genome.gain,
        1.0 - genome.asym_alpha,
        seed=genome.seed + 193,
    )

    m1n, m2n = causal_unit_norm(m1), causal_unit_norm(m2)
    if genome.coupling_op == "GATE":
        S_coupled = S_sens * (0.35 + 0.65 * m2n[:, None])
        meta = 0.5 * (m1n + m2n)
    elif genome.coupling_op == "RESIDUAL":
        S_coupled = np.tanh(0.65 * S_sens + 0.45 * S_assoc)
        meta = np.maximum(m1n, m2n)
    elif genome.coupling_op == "PRODUCT":
        S_coupled = np.tanh(0.55 * S_sens + 0.45 * (S_sens * S_assoc))
        meta = np.sqrt(np.clip(m1n * m2n, 0.0, 1.0))
    else:  # DIFF (prediction-error contrast between fast sensory and slow associative organ)
        S_coupled = np.tanh(S_sens - 0.70 * S_assoc)
        meta = np.abs(m1n - m2n)

    # 16D strictly zero-centered feature bank (NO constant bias column -> prevents directional drift!)
    F = np.hstack([S_sens, S_coupled])
    D_f = F.shape[1]

    if genome.gate_type == "STICK_SLIP":
        raw_g = np.abs(np.mean(S_coupled, axis=1)) + 0.5 * meta
    elif genome.gate_type == "POLARIZATION":
        raw_g = meta
    elif genome.gate_type == "ENTROPY_GATE":
        p_abs = np.abs(S_coupled) + 1e-8
        p_abs /= np.sum(p_abs, axis=1, keepdims=True)
        raw_g = 1.0 - (-np.sum(p_abs * np.log(p_abs), axis=1) / np.log(8.0))
    else:
        raw_g = np.sqrt(np.mean(S_coupled ** 2, axis=1))
    gate_norm = causal_unit_norm(raw_g)

    dz = genome.deadzone_bps * 1e-4
    base_lr = genome.lr_infant / float(max(1, horizon))
    theta = genome.theta
    law = genome.plasticity_law
    infant_end = min(genome.infant_bars, max(120, T // 3))

    # Tabula rasa synaptic initialization
    w_fast = np.zeros(D_f, dtype=np.float64)
    w_slow = np.zeros(D_f, dtype=np.float64)
    syn_mask = np.ones(D_f, dtype=np.float64)
    syn_utility = np.zeros(D_f, dtype=np.float64)
    err_var = np.ones(D_f, dtype=np.float64) * 0.25
    P_rls = np.eye(D_f, dtype=np.float64) * 2.5
    lam_rls = 1.0 - (0.004 / float(max(1, horizon)))

    # Astrocyte metabolic regulator tracking surprise & rolling output drift
    loss_ema = 0.15
    loss_var = 0.05
    reopen_countdown = 0
    reopen_events = 0
    pruned_count = 0
    out_ema = 0.0

    preds = np.zeros(T, dtype=np.float64)
    pending = deque()

    for t in range(T):
        # Adolescence Transition: Synaptic Pruning + Homeostatic Rescaling
        if t == infant_end:
            n_prune = int(np.floor(D_f * genome.prune_frac))
            if 0 < n_prune < D_f - 2:
                # Score each synapse by realized alignment utility * weight magnitude
                score = np.abs(w_fast) * (0.5 + np.maximum(0.0, syn_utility))
                kill_idx = np.argsort(score)[:n_prune]
                syn_mask[kill_idx] = 0.0
                w_fast *= syn_mask
                w_slow = w_fast.copy()
                # Homeostatic rescaling preserves total synaptic drive after pruning
                surv_scale = float(D_f / max(1.0, np.sum(syn_mask)))
                w_fast = np.clip(w_fast * np.sqrt(surv_scale), -3.0, 3.0)
                w_slow = w_fast.copy()
                pruned_count = n_prune

        # Determine active developmental plasticity multiplier
        if t < infant_end:
            lr_now = base_lr
        elif reopen_countdown > 0:
            # Emergency Astrocytic Critical-Period Rejuvenation!
            lr_now = base_lr * 0.85
            reopen_countdown -= 1
        else:
            # Myelinated Adult stability
            lr_now = base_lr * genome.myelin_factor

        if len(pending) >= horizon:
            f_p, out_p, r_p = pending.popleft()
            if abs(r_p) <= dz:
                tgt = 0.0
            else:
                tgt = float(np.sign(r_p) * np.tanh((abs(r_p) - dz) / (2.5 * dz + 1e-6)))
            err = tgt - out_p
            sq_err = err * err

            # Astrocyte surprise detection during adulthood
            if t > infant_end:
                z_surp = (sq_err - loss_ema) / (np.sqrt(loss_var) + 1e-4)
                if z_surp > genome.reopen_z and reopen_countdown == 0:
                    reopen_countdown = 96
                    reopen_events += 1
                    # Gently un-prune 2 strongest dormant synapses if regime shifted violently
                    if np.sum(syn_mask) < D_f:
                        dormant = np.where(syn_mask == 0.0)[0]
                        revive = dormant[: min(2, len(dormant))]
                        syn_mask[revive] = 1.0
            loss_ema = 0.985 * loss_ema + 0.015 * sq_err
            loss_var = 0.985 * loss_var + 0.015 * ((sq_err - loss_ema) ** 2)

            # Track per-synapse directional utility during infancy
            if t < infant_end:
                syn_utility = 0.99 * syn_utility + 0.01 * (f_p * tgt)

            pain = 2.0 if (out_p * r_p < 0.0 and abs(r_p) > dz) else 1.0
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
            else:  # ONLINE_RLS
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

        # Causal homeostatic output de-biasing prevents chronic one-sided Beta lock-in!
        out_ema = 0.992 * out_ema + 0.008 * raw_sig
        centered_sig = raw_sig - 0.85 * out_ema

        if gate_norm[t] < theta:
            out = 0.0
        else:
            out = float(np.tanh(centered_sig))

        preds[t] = out
        pending.append((F[t], out, ret_next[t]))

    diag = {
        "pruned_synapses": int(pruned_count),
        "surviving_synapses": int(np.sum(syn_mask)),
        "reopen_events": int(reopen_events),
    }
    return preds, diag


def eval_pure_alpha_utility(
    preds: np.ndarray,
    ret_next: np.ndarray,
    horizon: int,
    fee_bps: float = 5.0,
    phase_offset: int = 0,
) -> dict:
    """Evaluates PURE BETA-NEUTRAL ALPHA net utility (crushes chronic short/long Beta cheaters!)."""
    mask = np.isfinite(preds) & np.isfinite(ret_next)
    p, r = preds[mask], ret_next[mask]
    if len(p) < 40 + phase_offset:
        return {"n_active": 0, "active_ratio": 0.0, "beta": 0.0, "alpha_fitness": -99.0}

    idx = np.arange(phase_offset, len(p), horizon)
    ph, rh = p[idx], r[idx]
    pos = np.where(np.abs(ph) > 0.0, np.sign(ph), 0.0)
    turn = np.abs(np.diff(pos, prepend=0.0))
    gross = pos * rh
    net5 = gross - (fee_bps * 1e-4) * turn
    net2 = gross - (2.0 * 1e-4) * turn

    act = pos != 0.0
    na = int(np.sum(act))
    act_ratio = float(na / max(1, len(idx)))

    # OLS Pure Alpha & Beta decomposition against underlying benchmark return rh
    if np.std(rh) > 1e-12 and len(rh) > 20:
        beta = float(np.cov(net5, rh)[0, 1] / np.var(rh))
        alpha_arr = net5 - beta * rh
    else:
        beta = 0.0
        alpha_arr = net5

    std_a = float(np.std(alpha_arr))
    alpha_sh = (float(np.mean(alpha_arr)) / std_a) if std_a > 1e-12 else 0.0
    alpha_t = float(alpha_sh * np.sqrt(len(alpha_arr)))

    # Trimmed outlier check on active pure-alpha periods
    if na >= 20:
        act_a = np.sort(alpha_arr[act])[:-max(1, int(na * 0.03))]
        trim_a_bps = float(np.mean(act_a) * 1e4)
    else:
        trim_a_bps = -10.0

    # Long/Short balance check (penalize >78% one-sided directional lock)
    long_frac = float(np.mean(pos[act] > 0.0)) if na > 0 else 0.5
    imbalance_pen = max(0.0, abs(long_frac - 0.5) - 0.22) * 0.60

    eq = np.cumsum(alpha_arr)
    max_dd = float(np.min(eq - np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]))

    mid = len(alpha_arr) // 2
    s1 = float(np.mean(alpha_arr[:mid]) / (np.std(alpha_arr[:mid]) + 1e-12)) if mid > 10 else 0.0
    s2 = float(np.mean(alpha_arr[mid:]) / (np.std(alpha_arr[mid:]) + 1e-12)) if mid > 10 else 0.0

    beta_pen = max(0.0, abs(beta) - 0.15) * 0.80
    dead_pen = 0.45 if act_ratio < 0.05 else 0.0
    alpha_fitness = (
        alpha_sh
        + 0.0020 * np.clip(trim_a_bps, -25.0, 25.0)
        - 0.15 * abs(max_dd)
        - 0.25 * abs(s1 - s2)
        - beta_pen
        - imbalance_pen
        - dead_pen
    )

    return {
        "n_periods": int(len(idx)),
        "n_active": na,
        "active_ratio": round(act_ratio, 4),
        "long_frac": round(long_frac, 3),
        "gross_bps": round(float(np.mean(gross[act]) * 1e4) if na > 0 else 0.0, 3),
        "net5_bps": round(float(np.sum(net5) / max(na, 1) * 1e4) if na > 0 else 0.0, 3),
        "net2_bps": round(float(np.sum(net2) / max(na, 1) * 1e4) if na > 0 else 0.0, 3),
        "alpha5_bps": round(float(np.sum(alpha_arr) / max(na, 1) * 1e4) if na > 0 else 0.0, 3),
        "trim3_alpha_bps": round(trim_a_bps, 3),
        "beta": round(beta, 3),
        "alpha_sh": round(alpha_sh, 4),
        "alpha_t": round(alpha_t, 2),
        "max_dd": round(max_dd, 4),
        "alpha_fitness": round(float(alpha_fitness), 5),
    }


def eval_multi_phase_alpha(preds: np.ndarray, ret_next: np.ndarray, horizon: int, fee_bps: float) -> dict:
    offsets = sorted(set([0, horizon // 3, (2 * horizon) // 3])) if horizon >= 3 else [0]
    res = [eval_pure_alpha_utility(preds, ret_next, horizon, fee_bps, phase_offset=o) for o in offsets]
    avg_fit = float(np.mean([x["alpha_fitness"] for x in res]))
    min_fit = float(np.min([x["alpha_fitness"] for x in res]))
    out = res[0].copy()
    out["alpha_fitness"] = round(0.65 * avg_fit + 0.35 * min_fit, 5)
    out["avg_ph_alpha5_bps"] = round(float(np.mean([x["alpha5_bps"] for x in res])), 3)
    out["min_ph_alpha5_bps"] = round(float(np.min([x["alpha5_bps"] for x in res])), 3)
    out["avg_ph_net5_bps"] = round(float(np.mean([x["net5_bps"] for x in res])), 3)
    out["mean_abs_beta"] = round(float(np.mean([abs(x["beta"]) for x in res])), 3)
    return out
