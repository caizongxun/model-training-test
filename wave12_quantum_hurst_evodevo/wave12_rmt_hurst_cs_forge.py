"""
Wave 12 Step 2 (Engine B): RMT-Denoised + Generalized Hurst Roughness Polarity Router
                           + Greedy Decorrelation + Kalman-OU Precision + Fixed Levy Area
=========================================================================================
Replaces falsified Forman-Ricci with Generalized Hurst Roughness H(t) + Kuramoto Sync!
"""
import argparse, json, time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np, pandas as pd

from wave12_quantum_hurst_lib import (
    COUPLING_OPS, ELITE_ORGANS, MEMORY_MODES, CorticalThermoGenome, build_cortical_features,
    compute_cscv_pbo, compute_four_factor_crash_shield, compute_hurst_roughness,
    compute_kalman_ou_precision, compute_levy_area_lead_lag, compute_rmt_dynamic_eigenmodes,
    greedy_decorrelated_basket, load_modality_split_full, make_synthetic_wave12_world,
    project_eigenmode_neutral, save_table,
)

ALL_15_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT", "DOTUSDT", "UNIUSDT", "NEARUSDT", "ARBUSDT", "OPUSDT"]

@dataclass
class RMTHurstCSGenome:
    genome_id: str; sensory_organ: str; assoc_organ: str; coupling_op: str; memory_mode: str
    cs_polarity: int; entry_k: int; gp_rate: float; leak: float; gain: float
    asym_alpha: float; lr_cs: float; clock_warp: float; carry_tilt: float; levy_tilt: float; seed: int = 42
    def sig(self) -> str:
        return f"CS_{'MOM(+1)' if self.cs_polarity > 0 else 'REV(-1)'}|{self.sensory_organ}+{self.coupling_op}({self.assoc_organ})|k={self.entry_k}|gp={self.gp_rate:.2f}|ct={self.carry_tilt:+.2f}|lv={self.levy_tilt:+.2f}"
    def to_dict(self) -> dict: d = asdict(self); d["signature"] = self.sig(); return d
    @classmethod
    def from_dict(cls, d: dict) -> "RMTHurstCSGenome": return cls(**{k: d[k] for k in cls.__dataclass_fields__.keys()})

def random_cs_genome(rng: np.random.Generator, gid: str, forced_pol: int = 0) -> RMTHurstCSGenome:
    s_org = str(rng.choice(ELITE_ORGANS)); a_org = str(rng.choice([o for o in ELITE_ORGANS if o != s_org]))
    return RMTHurstCSGenome(gid, s_org, a_org, str(rng.choice(COUPLING_OPS, p=[0.45, 0.25, 0.15, 0.15])), str(rng.choice(MEMORY_MODES, p=[0.35, 0.25, 0.20, 0.20])), forced_pol if forced_pol in (-1, 1) else int(rng.choice([-1, 1])), int(rng.choice([3, 4])), float(rng.uniform(0.18, 0.52)), float(rng.uniform(0.05, 0.38)), float(rng.uniform(0.30, 0.95)), float(rng.uniform(0.15, 0.85)), float(10.0 ** rng.uniform(-2.6, -1.2)), float(rng.uniform(0.0, 0.85)), float(rng.uniform(-0.05, 0.45)), float(rng.uniform(-0.30, 0.30)), int(rng.integers(1, 10000)))

def mutate_cs_genome(parent: RMTHurstCSGenome, rng: np.random.Generator, gid: str, struct_p: float = 0.45) -> RMTHurstCSGenome:
    d = asdict(parent); d["genome_id"] = gid
    if rng.random() < struct_p:
        pick = str(rng.choice(["sensory", "assoc", "coupling", "memory", "polarity"]))
        if pick == "sensory":
            d["sensory_organ"] = str(rng.choice(ELITE_ORGANS))
            if d["assoc_organ"] == d["sensory_organ"]: d["assoc_organ"] = str(rng.choice([o for o in ELITE_ORGANS if o != d["sensory_organ"]]))
        elif pick == "assoc": d["assoc_organ"] = str(rng.choice([o for o in ELITE_ORGANS if o != d["sensory_organ"]]))
        elif pick == "coupling": d["coupling_op"] = str(rng.choice(COUPLING_OPS))
        elif pick == "memory": d["memory_mode"] = str(rng.choice(MEMORY_MODES))
        else: d["cs_polarity"] = -int(d["cs_polarity"])
    d["gp_rate"] = float(np.clip(d["gp_rate"] + rng.normal(0.0, 0.08), 0.15, 0.55)); d["leak"] = float(np.clip(d["leak"] * rng.uniform(0.75, 1.28), 0.04, 0.50))
    d["gain"] = float(np.clip(d["gain"] * rng.uniform(0.75, 1.28), 0.22, 1.25)); d["asym_alpha"] = float(np.clip(d["asym_alpha"] + rng.normal(0.0, 0.12), 0.10, 0.90))
    d["lr_cs"] = float(np.clip(d["lr_cs"] * rng.uniform(0.65, 1.50), 0.001, 0.10)); d["clock_warp"] = float(np.clip(d["clock_warp"] + rng.normal(0.0, 0.15), 0.0, 1.0))
    d["carry_tilt"] = float(np.clip(d["carry_tilt"] + rng.normal(0.0, 0.10), -0.30, 0.65)); d["levy_tilt"] = float(np.clip(d["levy_tilt"] + rng.normal(0.0, 0.10), -0.45, 0.45))
    return RMTHurstCSGenome(**d)

def compute_kuramoto_sync(X_px_p: np.ndarray) -> np.ndarray:
    theta = np.arctan2(X_px_p[:, :, 1], X_px_p[:, :, 2] + 1e-6)
    return pd.Series(np.sqrt(np.mean(np.cos(theta), axis=1) ** 2 + np.mean(np.sin(theta), axis=1) ** 2)).rolling(24, min_periods=4).mean().bfill().to_numpy()

def run_cs_genome_panel(g: RMTHurstCSGenome, X_px_p: np.ndarray, X_pos_p: np.ndarray, R_p: np.ndarray, F_p: np.ndarray, levy_p: np.ndarray, horizon: int) -> np.ndarray:
    T, N, _ = X_px_p.shape
    proto = CorticalThermoGenome(g.genome_id, g.sensory_organ, g.assoc_organ, g.coupling_op, g.memory_mode, "MASS_GATE", "DEADZONE_HEBBIAN", 400, 0.3, 0.5, 3.0, g.leak, g.gain, 0.0, g.lr_cs, 10.0, g.asym_alpha, g.gp_rate, g.clock_warp, g.seed)
    F_feat = np.empty((T, N, 16))
    for c in range(N): F_feat[:, c, :] = build_cortical_features(proto, X_px_p[:, c, :], X_pos_p[:, c, :])[0]
    F_feat -= np.mean(F_feat, axis=1, keepdims=True); carry_sig = -(X_pos_p[:, :, 0] - np.mean(X_pos_p[:, :, 0], axis=1, keepdims=True))
    tot_R = R_p - F_p; w_cs = np.ones(16) / 4.0; lr_step = g.lr_cs / float(max(1, horizon)); scores = np.zeros((T, N))
    for t in range(T):
        if t >= horizon:
            rp = tot_R[t - horizon]; r_rel = rp - float(np.mean(rp))
            w_cs = np.clip(w_cs * (1.0 - 0.003 / max(1, horizon)) + lr_step * ((F_feat[t - horizon].T @ np.tanh(r_rel / (1.5 * (float(np.std(r_rel)) + 1e-6)))) / float(N)), -2.5, 2.5)
        raw_s = (F_feat[t] @ w_cs) * float(g.cs_polarity)
        scores[t] = (raw_s / (float(np.std(raw_s)) + 1e-6)) + g.carry_tilt * carry_sig[t] + g.levy_tilt * levy_p[t]
    return scores

def eval_rmt_decorr_cs_portfolio(scores: np.ndarray, R_p: np.ndarray, F_p: np.ndarray, r1_p: np.ndarray, V_list: List[np.ndarray], prec_p: np.ndarray, horizon: int, entry_k: int, gp_rate: float, fee_bps: float = 5.0, shield: np.ndarray = None) -> dict:
    T, N = scores.shape; k_use = min(entry_k, N // 2)
    offsets = sorted(set([int(round(j * horizon / min(4, horizon))) % horizon for j in range(min(4, horizon))])); ppy = 8760.0 / float(horizon)
    tr_n5_l, tr_n2_l, tr_ew_l, ph_gr, ph_n5, ph_turn = [], [], [], [], [], []
    for off in offsets:
        idx = np.arange(off, T, horizon); Sh, Rh, Fh = scores[idx], R_p[idx], F_p[idx]; Mp = len(idx); W = np.zeros((Mp, N)); w_prev = np.zeros(N); corr_c = np.eye(N)
        for j in range(Mp):
            tb = int(idx[j])
            if tb >= 72 and j % 2 == 0:
                sub = r1_p[tb - 72 : tb]
                if np.all(np.std(sub, axis=0) > 1e-9):
                    cm = np.corrcoef(sub.T)
                    if np.all(np.isfinite(cm)): corr_c = cm
            longs, shorts = greedy_decorrelated_basket(Sh[j], corr_c, k_use=k_use, lam_corr=0.45)
            w_aim = np.zeros(N); pr_t = prec_p[tb]
            lp = np.array([pr_t[c] for c in longs]); lp /= (float(np.sum(lp)) + 1e-9)
            sp = np.array([pr_t[c] for c in shorts]); sp /= (float(np.sum(sp)) + 1e-9)
            for c, wc in zip(longs, lp): w_aim[c] = +0.5 * wc
            for c, wc in zip(shorts, sp): w_aim[c] = -0.5 * wc
            w_cur = project_eigenmode_neutral((1.0 - gp_rate) * w_prev + gp_rate * w_aim, V_list[tb])
            if shield is not None: w_cur *= float(shield[tb])
            W[j] = w_cur; w_prev = w_cur
        turn = np.sum(np.abs(np.diff(W, axis=0, prepend=0.0)), axis=1); gross = np.sum(W * (Rh - Fh), axis=1)
        net5 = gross - (fee_bps * 1e-4) * turn; net2 = gross - 2e-4 * turn
        ph_gr.append(float(np.mean(gross) * 1e4)); ph_n5.append(float(np.mean(net5) * 1e4)); ph_turn.append(float(np.mean(turn)))
        tr_n5_l.append(net5); tr_n2_l.append(net2); tr_ew_l.append(np.mean(Rh, axis=1))
    ml = min(len(x) for x in tr_n5_l); tr_n5 = np.mean([x[:ml] for x in tr_n5_l], axis=0); tr_n2 = np.mean([x[:ml] for x in tr_n2_l], axis=0); tr_ew = np.mean([x[:ml] for x in tr_ew_l], axis=0)
    sh5 = float(np.mean(tr_n5) / (np.std(tr_n5) + 1e-12) * np.sqrt(ppy)); sh2 = float(np.mean(tr_n2) / (np.std(tr_n2) + 1e-12) * np.sqrt(ppy))
    beta = float(np.cov(tr_n5, tr_ew)[0, 1] / (np.var(tr_ew) + 1e-12)) if len(tr_n5) > 15 else 0.0
    eq = np.cumsum(tr_n5); dd = float(np.min(eq - np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:])) if len(eq) > 0 else 0.0
    mid = len(tr_n5) // 2; s1 = float(np.mean(tr_n5[:mid]) / (np.std(tr_n5[:mid]) + 1e-12)) if mid > 10 else 0.0; s2 = float(np.mean(tr_n5[mid:]) / (np.std(tr_n5[mid:]) + 1e-12)) if mid > 10 else 0.0
    return {"cs_fitness": round(sh5 / np.sqrt(ppy) - 0.15 * abs(dd) - 0.25 * abs(s1 - s2), 5), "gross_bps": round(float(np.mean(ph_gr)), 3), "net5_bps": round(float(np.mean(ph_n5)), 3), "avg_turn": round(float(np.mean(ph_turn)), 3), "sh5": round(sh5, 3), "sh2": round(sh2, 3), "beta": round(beta, 3), "max_dd": round(dd, 4), "tr_n5": tr_n5, "tr_n2": tr_n2, "tr_ew": tr_ew}

def efe_consensus_panel(score_list: List[np.ndarray], epi_lambda: float = 0.65) -> np.ndarray:
    if len(score_list) == 1: return score_list[0]
    stack = np.stack(score_list, axis=0); return np.mean(stack, axis=0) / (1.0 + epi_lambda * np.var(stack, axis=0))

def kuramoto_hurst_dynamic_blend(sc_mom: np.ndarray, sc_rev: np.ndarray, R_p: np.ndarray, F_p: np.ndarray, r_sync: np.ndarray, hurst_h: np.ndarray, horizon: int) -> np.ndarray:
    """Wave 12 Breakthrough Router: blends MOM(+1) & REV(-1) via Rolling IC + Kuramoto Sync + Generalized Hurst Roughness H(t)!"""
    T, N = sc_mom.shape; tot_R = R_p - F_p; sc_blend = np.zeros((T, N)); ic_m_ema, ic_r_ema = 0.0, 0.0
    sync_med = pd.Series(r_sync).rolling(240, min_periods=24).median().bfill().to_numpy()
    a_ema = 1.0 / float(max(24, 14 * 24))
    for t in range(T):
        if t >= horizon:
            rp = tot_R[t - horizon]; rc = rp - float(np.mean(rp)); rn = float(np.linalg.norm(rc)) + 1e-8
            sm = sc_mom[t - horizon] - float(np.mean(sc_mom[t - horizon])); sr = sc_rev[t - horizon] - float(np.mean(sc_rev[t - horizon]))
            ic_m_ema = (1.0 - a_ema) * ic_m_ema + a_ema * float(np.dot(sm, rc) / ((float(np.linalg.norm(sm)) + 1e-8) * rn))
            ic_r_ema = (1.0 - a_ema) * ic_r_ema + a_ema * float(np.dot(sr, rc) / ((float(np.linalg.norm(sr)) + 1e-8) * rn))
        # H(t) > 0.50 (persistent) boosts MOM; H(t) < 0.50 (rough) boosts REV!
        hurst_tilt = 4.0 * (float(hurst_h[t]) - 0.50)
        w_mom = float(np.clip(1.0 / (1.0 + np.exp(-np.clip(8.0 * (ic_m_ema - ic_r_ema) - 1.5 * float(r_sync[t] - sync_med[t]) + hurst_tilt, -5.0, 5.0))), 0.15, 0.85))
        sc_blend[t] = w_mom * (sc_mom[t] / (float(np.std(sc_mom[t])) + 1e-6)) + (1.0 - w_mom) * (sc_rev[t] / (float(np.std(sc_rev[t])) + 1e-6))
    return sc_blend

def load_aligned_panel_full(data_dir: Path, ext_dir: Path, interval: str, horizon: int, max_bars: int, use_pos: bool, mode: str):
    if mode == "synthetic":
        syn = make_synthetic_wave12_world(n_bars=3400, n_coins=8, seed=1201); syms = list(syn.keys())
        return syms, np.stack([syn[s][0] for s in syms], axis=1), np.stack([syn[s][1] for s in syms], axis=1), np.stack([syn[s][2] for s in syms], axis=1), np.stack([syn[s][3] for s in syms], axis=1), np.stack([syn[s][4] for s in syms], axis=1), syn[syms[0]][5]
    dfs_px, dfs_pos, dfs_r, dfs_f, dfs_ohlc, syms = {}, {}, {}, {}, {}, []
    for sym in ALL_15_SYMBOLS:
        if not (data_dir / f"{sym}_{interval}.parquet").exists(): continue
        Xp, Xz, r, ff, ohlc, ts, _, _ = load_modality_split_full(data_dir, ext_dir, sym, interval, horizon, use_pos); idx = pd.to_datetime(ts, utc=True)
        dfs_px[sym] = pd.DataFrame(Xp, index=idx); dfs_pos[sym] = pd.DataFrame(Xz, index=idx); dfs_r[sym] = pd.Series(r, index=idx); dfs_f[sym] = pd.Series(ff, index=idx); dfs_ohlc[sym] = pd.DataFrame(ohlc, index=idx); syms.append(sym)
    cidx = dfs_r[syms[0]].index
    for s in syms[1:]: cidx = cidx.intersection(dfs_r[s].index)
    cidx = cidx.sort_values()[-max_bars:] if max_bars > 0 else cidx.sort_values()
    return syms, np.stack([dfs_px[s].loc[cidx].to_numpy() for s in syms], axis=1), np.stack([dfs_pos[s].loc[cidx].to_numpy() for s in syms], axis=1), np.stack([dfs_r[s].loc[cidx].to_numpy() for s in syms], axis=1), np.stack([dfs_f[s].loc[cidx].to_numpy() for s in syms], axis=1), np.stack([dfs_ohlc[s].loc[cidx].to_numpy() for s in syms], axis=1), cidx.to_numpy()

def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 12 Engine B: RMT-Denoised + Hurst Roughness Spectral CS Forge")
    parser.add_argument("--mode", choices=["synthetic", "market"], default="market"); parser.add_argument("--interval", type=str, default="1h"); parser.add_argument("--horizon", type=int, default=48)
    parser.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_um")
    parser.add_argument("--ext-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/data/parquet/futures_ext")
    parser.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/模型訓練/model-training-test/outputs/wave12_quantum_hurst/engine_b_rmt_hurst")
    parser.add_argument("--max-bars", type=int, default=26000); parser.add_argument("--train-frac", type=float, default=0.55); parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--n-init", type=int, default=12); parser.add_argument("--n-evo-steps", type=int, default=28); parser.add_argument("--min-val-sh5", type=float, default=0.25)
    parser.add_argument("--top-m-per-pol", type=int, default=3); parser.add_argument("--use-positioning", action="store_true"); parser.add_argument("--fee-bps", type=float, default=5.0); parser.add_argument("--seed", type=int, default=1208)
    args = parser.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(args.seed); horizon = 1 if args.mode == "synthetic" else args.horizon
    syms, Xp, Xz, R, F, OHLC, ts = load_aligned_panel_full(Path(args.data_dir), Path(args.ext_dir), args.interval, horizon, args.max_bars, args.use_positioning, args.mode)
    T, N = R.shape; tr_end = int(T * args.train_frac); val_end = int(T * (args.train_frac + args.val_frac)); tag = f"wave12_rmth_{'synthetic' if args.mode=='synthetic' else f'{N}c_pos_{args.interval}_h{horizon}'}"
    r_sync = compute_kuramoto_sync(Xp); r1_p = np.diff(np.log(np.clip(OHLC[:, :, 3], 1e-8, None)), axis=0, prepend=np.log(np.clip(OHLC[0:1, :, 3], 1e-8, None)))
    shield, sh_diag = compute_four_factor_crash_shield(r1_p, Xp[:, :, 4])
    hurst_h = compute_hurst_roughness(r1_p, win=168)
    V_list, k_hist = compute_rmt_dynamic_eigenmodes(r1_p, win=168, min_modes=1, max_modes=3)
    prec_p = compute_kalman_ou_precision(r1_p); levy_p = compute_levy_area_lead_lag(r1_p, btc_idx=0, win=24)
    print(f"[W12-ENG-B] tag={tag} coins={N} T={T} mean_RMT_modes={np.mean(k_hist):.2f} mean_Hurst={np.mean(hurst_h):.3f} {sh_diag}")

    archive: Dict[Tuple[int, str], dict] = {}; t0 = time.time(); warm = min(300, (tr_end - horizon) // 5)
    def eval_tr(g: RMTHurstCSGenome) -> None:
        sc = run_cs_genome_panel(g, Xp[: tr_end - horizon], Xz[: tr_end - horizon], R[: tr_end - horizon], F[: tr_end - horizon], levy_p[: tr_end - horizon], horizon)
        m = eval_rmt_decorr_cs_portfolio(sc[warm:], R[warm : tr_end - horizon], F[warm : tr_end - horizon], r1_p[warm : tr_end - horizon], V_list[warm : tr_end - horizon], prec_p[warm : tr_end - horizon], horizon, g.entry_k, g.gp_rate, args.fee_bps)
        niche = (g.cs_polarity, g.sensory_organ)
        if niche not in archive or m["cs_fitness"] > archive[niche]["train"]["cs_fitness"]:
            archive[niche] = {"niche": f"pol{g.cs_polarity:+d}_{g.sensory_organ}", "genome": g.to_dict(), "train": {k: v for k, v in m.items() if not isinstance(v, np.ndarray)}}

    for i in range(args.n_init): eval_tr(random_cs_genome(rng, f"rmth_init_{i}", forced_pol=(1 if i % 2 == 0 else -1)))
    for step in range(args.n_evo_steps):
        elites = list(archive.values()); p_idx = max(rng.choice(len(elites), size=min(3, len(elites)), replace=False), key=lambda i: elites[i]["train"]["cs_fitness"])
        eval_tr(mutate_cs_genome(RMTHurstCSGenome.from_dict(elites[p_idx]["genome"]), rng, f"rmth_evo_{step}"))
        if (step + 1) % max(1, args.n_evo_steps // 3) == 0: print(f"  [RMT-Hurst {step+1:2d}/{args.n_evo_steps}] niches={len(archive):2d}/12 | best_fit={max(v['train']['cs_fitness'] for v in archive.values()):+.4f} | {time.time()-t0:.1f}s")

    val_rows, cscv_cols = [], []
    for item in archive.values():
        g = RMTHurstCSGenome.from_dict(item["genome"]); sc_tv = run_cs_genome_panel(g, Xp[:val_end], Xz[:val_end], R[:val_end], F[:val_end], levy_p[:val_end], horizon)
        vm = eval_rmt_decorr_cs_portfolio(sc_tv[tr_end : val_end - horizon], R[tr_end : val_end - horizon], F[tr_end : val_end - horizon], r1_p[tr_end : val_end - horizon], V_list[tr_end : val_end - horizon], prec_p[tr_end : val_end - horizon], horizon, g.entry_k, g.gp_rate, args.fee_bps)
        cscv_cols.append(vm["tr_n5"]); val_rows.append({"niche": item["niche"], "genome": g, "val": {k: v for k, v in vm.items() if not isinstance(v, np.ndarray)}})
    pbo_cs = compute_cscv_pbo(np.column_stack([c[:min(len(x) for x in cscv_cols)] for c in cscv_cols]), n_blocks=10)
    val_rows.sort(key=lambda x: x["val"]["sh5"], reverse=True)
    mom_pos = [x for x in val_rows if x["genome"].cs_polarity > 0 and x["val"]["sh5"] >= args.min_val_sh5][: args.top_m_per_pol]
    rev_pos = [x for x in val_rows if x["genome"].cs_polarity < 0 and x["val"]["sh5"] >= args.min_val_sh5][: args.top_m_per_pol]
    print(f"=== STRICT-GATED RMT-HURST CS POOLS (CSCV PBO={pbo_cs:.3f}, MOM_PASS={len(mom_pos)}, REV_PASS={len(rev_pos)}) ===")

    if mom_pos and rev_pos:
        sc_final = kuramoto_hurst_dynamic_blend(efe_consensus_panel([run_cs_genome_panel(x["genome"], Xp, Xz, R, F, levy_p, horizon) for x in mom_pos]), efe_consensus_panel([run_cs_genome_panel(x["genome"], Xp, Xz, R, F, levy_p, horizon) for x in rev_pos]), R, F, r_sync, hurst_h, horizon)
        gp_use = 0.5 * (mom_pos[0]["genome"].gp_rate + rev_pos[0]["genome"].gp_rate); ek_use = mom_pos[0]["genome"].entry_k; mode_lbl = "RMT_HURST_ROUTER"
    elif rev_pos or mom_pos:
        wp = rev_pos if len(rev_pos) >= len(mom_pos) else mom_pos
        sc_final = efe_consensus_panel([run_cs_genome_panel(x["genome"], Xp, Xz, R, F, levy_p, horizon) for x in wp])
        gp_use = wp[0]["genome"].gp_rate; ek_use = wp[0]["genome"].entry_k; mode_lbl = "RMT_PURE_REV_EFE" if rev_pos else "RMT_PURE_MOM_EFE"
    else:
        wp = val_rows[:1]; sc_final = run_cs_genome_panel(wp[0]["genome"], Xp, Xz, R, F, levy_p, horizon); gp_use = wp[0]["genome"].gp_rate; ek_use = wp[0]["genome"].entry_k; mode_lbl = "FALLBACK_SINGLETON"

    tm = eval_rmt_decorr_cs_portfolio(sc_final[val_end:], R[val_end:], F[val_end:], r1_p[val_end:], V_list[val_end:], prec_p[val_end:], horizon, ek_use, gp_use, args.fee_bps, shield=shield[val_end:])
    tr_n5 = tm.pop("tr_n5"); tr_n2 = tm.pop("tr_n2"); tr_ew = tm.pop("tr_ew"); rng_b = np.random.default_rng(42); nb = int(np.ceil(len(tr_n5) / 8))
    bp5 = float(np.mean([float(np.mean(tr_n5[np.concatenate([(np.arange(s, s + 8) % len(tr_n5)) for s in rng_b.integers(0, len(tr_n5), size=nb)])[: len(tr_n5)]])) <= 0.0 for _ in range(600)]))
    print(f"=== LOCKED TEST ENGINE B ({mode_lbl}, h={horizon}, PBO={pbo_cs:.3f}) | gr={tm['gross_bps']:+5.2f} n5={tm['net5_bps']:+5.2f} b={tm['beta']:+.3f} @5bps sh={tm['sh5']:+.3f} p={bp5:.4f} @2bps sh={tm['sh2']:+.3f} ===")
    ts_sub = ts[val_end : val_end + len(tr_n5) * horizon : horizon][: len(tr_n5)]
    save_table(pd.DataFrame({"timestamp": ts_sub, "engB_net5": tr_n5, "engB_net2": tr_n2, "ew_bench": tr_ew}), out_dir / f"{tag}_engine_b_returns")
    (out_dir / f"{tag}_engine_b_report.json").write_text(json.dumps({"tag": tag, "mode": mode_lbl, "pbo": pbo_cs, "boot_p5": round(bp5, 4), **tm}, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
