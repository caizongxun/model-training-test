from typing import Tuple

import numpy as np
import pandas as pd


class PreisachLeakyBank:
    """Dual-threshold hysteretic memory bank with heterogeneous leaky decay."""

    def __init__(
        self,
        n_features: int,
        n_thresholds: int = 8,
        fast_leak: float = 0.25,
        slow_leak: float = 0.04,
    ) -> None:
        self.n_features = n_features
        alphas = np.linspace(-0.85, 0.35, n_thresholds)
        betas = np.linspace(-0.35, 0.85, n_thresholds)
        pairs = [(a, b) for a in alphas for b in betas if a < b]
        self.alpha = np.array([p[0] for p in pairs], dtype=np.float64)[None, :]  # (1, M)
        self.beta = np.array([p[1] for p in pairs], dtype=np.float64)[None, :]   # (1, M)
        self.n_hyst = len(pairs)

        self.fast_leak = fast_leak
        self.slow_leak = slow_leak
        self.state_fast = np.zeros((n_features, self.n_hyst), dtype=np.float64)
        self.state_slow = np.zeros((n_features, self.n_hyst), dtype=np.float64)

    def reset(self) -> None:
        self.state_fast.fill(0.0)
        self.state_slow.fill(0.0)

    def step(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        xv = np.clip(x, -1.0, 1.0)[:, None]  # (D, 1)

        # Leaky decay before threshold flip
        self.state_fast *= 1.0 - self.fast_leak
        self.state_slow *= 1.0 - self.slow_leak

        up_mask = xv >= self.beta
        dn_mask = xv <= self.alpha

        self.state_fast[up_mask] = 1.0
        self.state_fast[dn_mask] = -1.0
        self.state_slow[up_mask] = 1.0
        self.state_slow[dn_mask] = -1.0

        fast_readout = np.mean(self.state_fast, axis=1)
        slow_readout = np.mean(self.state_slow, axis=1)
        return fast_readout, slow_readout


class HystereticCoupledFlowNetwork:
    """
    Non-backpropagation resistor flow network trained by local Coupled Learning
    (Stern, Hexner, Rocks & Liu, 2021) plus Physarum-style metabolic decay.
    Uses differential inputs (+z, -z) and bipolar reference rails (+1, -1)
    so non-negative conductances can express both momentum and mean reversion.
    """

    def __init__(
        self,
        n_raw_features: int,
        n_hidden: int = 16,
        use_hysterons: bool = True,
        eta: float = 0.08,
        lr: float = 0.06,
        decay: float = 0.002,
        g_init: float = 1.0,
        g_min: float = 1e-4,
        g_max: float = 20.0,
        seed: int = 42,
    ) -> None:
        self.n_raw = n_raw_features
        self.use_hysterons = use_hysterons
        self.hyst = PreisachLeakyBank(n_raw_features) if use_hysterons else None

        self.z_dim = n_raw_features * 3 if use_hysterons else n_raw_features
        # Node layout:
        # 0: +1 rail, 1: -1 rail
        # 2 .. 2+2*z_dim-1: differential input nodes (+z, -z)
        # next n_hidden: hidden nodes
        # last 1: output node
        self.n_diff_in = 2 * self.z_dim
        self.pos_rail = 0
        self.neg_rail = 1
        self.in_start = 2
        self.in_end = 2 + self.n_diff_in
        self.hid_start = self.in_end
        self.hid_end = self.hid_start + n_hidden
        self.out_node = self.hid_end
        self.n_nodes = self.out_node + 1

        self.pinned_free = np.arange(0, self.in_end, dtype=np.int64)
        self.free_free = np.arange(self.hid_start, self.n_nodes, dtype=np.int64)

        self.pinned_clamped = np.concatenate([self.pinned_free, np.array([self.out_node], dtype=np.int64)])
        self.free_clamped = np.arange(self.hid_start, self.hid_end, dtype=np.int64)

        self.eta = eta
        self.lr = lr
        self.decay = decay
        self.g_init = g_init
        self.g_min = g_min
        self.g_max = g_max

        rng = np.random.default_rng(seed)
        edges = []
        # Connect rails and differential inputs to every hidden node
        for src in range(0, self.in_end):
            for h in range(self.hid_start, self.hid_end):
                edges.append((src, h))
        # Sparse hidden-to-hidden ring + cross chords for flow redistribution
        for i in range(n_hidden):
            u = self.hid_start + i
            v_next = self.hid_start + ((i + 1) % n_hidden)
            v_chord = self.hid_start + ((i + 3) % n_hidden)
            edges.append((u, v_next))
            if u < v_chord:
                edges.append((u, v_chord))
        # Connect rails and hidden nodes to output node
        edges.append((self.pos_rail, self.out_node))
        edges.append((self.neg_rail, self.out_node))
        for h in range(self.hid_start, self.hid_end):
            edges.append((h, self.out_node))

        edges = sorted(set((min(u, v), max(u, v)) for u, v in edges if u != v))
        self.edges = np.array(edges, dtype=np.int64)
        self.n_edges = len(edges)

        # Build incidence matrix B (E, N)
        self.B = np.zeros((self.n_edges, self.n_nodes), dtype=np.float64)
        idx = np.arange(self.n_edges)
        self.B[idx, self.edges[:, 0]] = 1.0
        self.B[idx, self.edges[:, 1]] = -1.0

        self.G = np.clip(
            g_init * (1.0 + rng.uniform(-0.15, 0.15, size=self.n_edges)),
            g_min,
            g_max,
        )

    def _expand_features(self, x_raw: np.ndarray) -> np.ndarray:
        x_clip = np.clip(x_raw, -1.0, 1.0)
        if not self.use_hysterons or self.hyst is None:
            return x_clip
        f_fast, f_slow = self.hyst.step(x_clip)
        return np.concatenate([x_clip, f_fast, f_slow])

    def _laplacian(self) -> np.ndarray:
        return (self.B.T * self.G[None, :]) @ self.B

    def _solve_free(self, L: np.ndarray, z_vec: np.ndarray) -> np.ndarray:
        v = np.zeros(self.n_nodes, dtype=np.float64)
        v[self.pos_rail] = 1.0
        v[self.neg_rail] = -1.0
        v[self.in_start : self.in_end] = np.concatenate([z_vec, -z_vec])

        L_uu = L[np.ix_(self.free_free, self.free_free)]
        L_up = L[np.ix_(self.free_free, self.pinned_free)]
        rhs = -L_up @ v[self.pinned_free]
        v[self.free_free] = np.linalg.solve(L_uu, rhs)
        return v

    def _solve_clamped(self, L: np.ndarray, v_free: np.ndarray, y_target: float) -> np.ndarray:
        v_c = v_free.copy()
        y_f = v_free[self.out_node]
        v_c[self.out_node] = y_f + self.eta * (np.clip(y_target, -1.0, 1.0) - y_f)

        L_uu = L[np.ix_(self.free_clamped, self.free_clamped)]
        L_up = L[np.ix_(self.free_clamped, self.pinned_clamped)]
        rhs = -L_up @ v_c[self.pinned_clamped]
        v_c[self.free_clamped] = np.linalg.solve(L_uu, rhs)
        return v_c

    def predict_and_cache(self, x_raw: np.ndarray) -> Tuple[float, np.ndarray]:
        """Advances hysteron memory strictly at bar t and outputs prediction."""
        z_vec = self._expand_features(x_raw)
        L = self._laplacian()
        v_f = self._solve_free(L, z_vec)
        return float(v_f[self.out_node]), z_vec

    def update_local(self, z_vec_past: np.ndarray, y_true_scaled: float) -> None:
        """Performs local contrastive conductance update using realized past sample."""
        L = self._laplacian()
        v_f = self._solve_free(L, z_vec_past)
        v_c = self._solve_clamped(L, v_f, y_true_scaled)

        dv_f = self.B @ v_f
        dv_c = self.B @ v_c
        # Exact descent step on contrastive power surrogate (P_C - P_F) / eta
        delta_g = (self.lr / (2.0 * self.eta)) * (dv_f ** 2 - dv_c ** 2)
        # Physarum-style metabolic decay preventing stale edge saturation
        delta_g -= self.decay * (self.G - self.g_min)

        self.G = np.clip(self.G + delta_g, self.g_min, self.g_max)


class HystereticCoupledFlowNetworkV2(HystereticCoupledFlowNetwork):
    """
    Upgraded non-backprop engine for ultra-low-SNR market data:
    - Removes direct rail-to-output fast bias edges
    - Decays conductances toward neutral g_init instead of g_min
    - Accumulates local contrastive forces via EMA/momentum (pseudo mini-batch)
      so single noisy bar realizations do not flip conductance phase
    """

    def __init__(
        self,
        n_raw_features: int,
        n_hidden: int = 16,
        use_hysterons: bool = True,
        eta: float = 0.08,
        lr: float = 0.004,
        decay: float = 0.0005,
        g_init: float = 1.0,
        g_min: float = 0.05,
        g_max: float = 5.0,
        ema_beta: float = 0.96,
        seed: int = 42,
    ) -> None:
        super().__init__(
            n_raw_features=n_raw_features,
            n_hidden=n_hidden,
            use_hysterons=use_hysterons,
            eta=eta,
            lr=lr,
            decay=decay,
            g_init=g_init,
            g_min=g_min,
            g_max=g_max,
            seed=seed,
        )
        # Neutralize direct rail->output edges to stop fast return-chasing bias
        direct_rail_out = (
            ((self.edges[:, 0] == self.pos_rail) & (self.edges[:, 1] == self.out_node))
            | ((self.edges[:, 0] == self.neg_rail) & (self.edges[:, 1] == self.out_node))
        )
        keep_mask = ~direct_rail_out
        self.edges = self.edges[keep_mask]
        self.B = self.B[keep_mask]
        self.G = self.G[keep_mask]
        self.n_edges = int(len(self.edges))

        self.ema_beta = ema_beta
        self.force_ema = np.zeros(self.n_edges, dtype=np.float64)

    def update_local(self, z_vec_past: np.ndarray, y_true_scaled: float) -> None:
        L = self._laplacian()
        v_f = self._solve_free(L, z_vec_past)
        v_c = self._solve_clamped(L, v_f, y_true_scaled)

        dv_f = self.B @ v_f
        dv_c = self.B @ v_c
        raw_force = (dv_f ** 2 - dv_c ** 2) / (2.0 * self.eta)

        # Clip extreme outlier shocks and smooth across many bars
        raw_force = np.clip(raw_force, -0.5, 0.5)
        self.force_ema = self.ema_beta * self.force_ema + (1.0 - self.ema_beta) * raw_force

        # Apply small stabilized update + neutral-centered metabolic regularization
        delta_g = self.lr * self.force_ema - self.decay * (self.G - self.g_init)
        self.G = np.clip(self.G + delta_g, self.g_min, self.g_max)


def build_causal_features(df: pd.DataFrame, horizon: int = 4, vol_win: int = 96) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Constructs strictly causal features observable at bar close t.
    Returns (X, y_scaled, ret_next, timestamps).
    """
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

    # Past-only rolling moments
    ret_std = log_ret.rolling(vol_win, min_periods=20).std().clip(lower=1e-8)
    qv_mean = log_qv.rolling(vol_win, min_periods=20).mean()
    qv_std = log_qv.rolling(vol_win, min_periods=20).std().clip(lower=1e-8)

    f_ret1 = np.tanh(log_ret / (2.0 * ret_std))
    f_ret4 = np.tanh(log_ret.rolling(4).sum() / (4.0 * ret_std))
    f_ret16 = np.tanh(log_ret.rolling(16).sum() / (8.0 * ret_std))
    f_body = body_ratio.clip(-1.0, 1.0)
    f_imb = taker_imb.clip(-1.0, 1.0)
    f_imb_ma = taker_imb.rolling(8).mean().clip(-1.0, 1.0)
    f_vol_z = np.tanh((log_qv - qv_mean) / (2.0 * qv_std))
    f_rng_z = np.tanh(
        (bar_range / close - (bar_range / close).rolling(vol_win, min_periods=20).mean())
        / (2.0 * (bar_range / close).rolling(vol_win, min_periods=20).std().clip(lower=1e-8))
    )

    feat_df = pd.DataFrame(
        {
            "ret1": f_ret1,
            "ret4": f_ret4,
            "ret16": f_ret16,
            "body": f_body,
            "imb": f_imb,
            "imb_ma": f_imb_ma,
            "vol_z": f_vol_z,
            "rng_z": f_rng_z,
        }
    )

    # Forward return target over horizon bars (only revealed h bars later)
    ret_next = np.log(close.shift(-horizon) / close)
    scale_denom = (ret_std * np.sqrt(horizon)).clip(lower=1e-8)
    y_scaled = np.tanh(ret_next / (1.5 * scale_denom))

    valid = feat_df.notna().all(axis=1) & ret_next.notna() & y_scaled.notna()
    X = feat_df.loc[valid].to_numpy(dtype=np.float64)
    y_s = y_scaled.loc[valid].to_numpy(dtype=np.float64)
    r_n = ret_next.loc[valid].to_numpy(dtype=np.float64)
    ts = df.loc[valid, "open_time"].to_numpy()
    return X, y_s, r_n, ts


def make_synthetic_hysteretic_data(n_bars: int = 8000, noise_std: float = 0.20, seed: int = 7) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Controlled sanity-check sandbox with known path-dependent hysteretic reversal dynamics.
    If an engine cannot recover signal here, it should not be trusted on noisy markets.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 0.65, size=(n_bars, 6))
    X = np.clip(X, -1.0, 1.0)

    # Hidden hysteretic driver driven by feature 0 and lagged feature 1
    zg = np.zeros(n_bars, dtype=np.float64)
    state = 1.0
    for t in range(1, n_bars):
        if X[t, 0] > 0.45:
            state = -1.0
        elif X[t, 0] < -0.45:
            state = 1.0
        zg[t] = 0.78 * zg[t - 1] + 0.22 * state + 0.30 * X[t, 1] - 0.20 * X[t, 2]

    raw_next = np.clip(0.55 * zg + rng.normal(0.0, noise_std, size=n_bars), -1.0, 1.0)
    ret_next = 0.005 * raw_next
    y_scaled = np.tanh(raw_next * 1.5)
    return X, y_scaled, ret_next
