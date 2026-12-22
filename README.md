# model-training-test

HLCFN (Hysteretic Leaky Coupled Flow Network) market experiment — model training test.

This repository holds the three Python modules provided for the experiment, plus a ready-to-open Google Colab notebook. The same files are also stored in Google Drive under `MyDrive/模型訓練/model-training-test`.

## Files

- `fetch_market_data.py` — Downloads historical klines from Binance Vision static archives (`data.binance.vision`, spot and USDT perpetual futures `futures/um`) to avoid REST rate limits, with automatic epoch-unit detection (microseconds / milliseconds / seconds), CSV header detection, resumable zip cache, and optional yfinance daily/hourly macro and index data. Writes Parquet files and `fetch_manifest.json` under the chosen output directory.
- `hlcfn_engine.py` — Pure NumPy HLCFN core: dual-threshold hysteretic memory bank with heterogeneous leaky decay, coupled-learning conductance updates without backpropagation or autograd, Physarum-style metabolic decay, strictly causal feature construction, and a synthetic hysteretic sandbox dataset. Also contains `HystereticCoupledFlowNetworkV2` (see below).
- `run_experiment.py` — Leakage-safe walk-forward evaluation against online Ridge and optional XGBoost baselines. Supports `--mode synthetic` first, then `--mode market` on a Parquet file from Drive. Writes summary JSON (including threshold sweep), predictions Parquet, conductance arrays, and a report plot.

## Engine v2 (default since 2026-12-22)

`--engine v2` is the default; `--engine v1` keeps the original engine for A/B comparison.

- EMA force accumulation: local contrastive forces are clipped to ±0.5 and smoothed with `ema_beta=0.96` (pseudo mini-batch), so single noisy bars do not flip conductance phase.
- No direct rail-to-output edges: the fast return-chasing bias path is removed.
- Neutral-centered decay: conductances decay toward `g_init=1.0` instead of `g_min`; defaults `lr=0.004`, `decay=0.0005`, `g_min=0.05`, `g_max=5.0`.
- Non-overlapping updates: with horizon `h`, `update_local` runs only when `t % h == 0`, so each realized h-bar move trains once instead of h times.
- Confidence-threshold sweep: every run also reports q=0.0 / 0.6 / 0.8 / 0.9 (trade only the strongest |prediction| quantiles; q=0.8 ≈ top 20%, q=0.9 ≈ top 10%) plus prediction mean/std/q80/q90 statistics, in both console output and the summary JSON.
- `hlcfn_colab.ipynb` — Colab notebook with the four setup/execution cells below, already pointed at this repo and the Drive folder above.

## Colab

Open the notebook in Colab:

https://colab.research.google.com/github/caizongxun/model-training-test/blob/main/hlcfn_colab.ipynb

Run the cells in order:

1. Mount Google Drive; data goes to `MyDrive/模型訓練/model-training-test/data`, outputs to `.../outputs`.
2. Clone or update this repo in Colab and install `pyarrow`, `yfinance`, `xgboost`, `scipy`.
3. Fetch BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT, XRPUSDT at 5m / 15m / 1h from 2020-01 (futures/um, with yfinance). The zip cache makes this resumable.
4. Run the synthetic sandbox check first, then the BTCUSDT 15m market experiment (horizon 4 bars = 1 hour, 5 bps one-way fee, XGBoost control, v2 engine at `lr=0.003`, `ema_beta=0.96`).

## Reading the results

- Synthetic first: `hlcfn_hysteretic` should clearly beat `ridge_online` on out-of-sample `pearson_ic` / `spearman_ic` and direction accuracy where a true hysteretic signal exists. Divergence or IC near zero usually means the `--lr` / `--decay` ratio needs adjustment.
- Real market: 5 bps one-way (10 bps round trip) is close to taker-fee level, so a high-turnover model can show positive IC but negative net return after fees. Use the q=0.8 / q=0.9 threshold-sweep lines to judge whether trading only high-confidence predictions improves turnover and gross return enough.
- Next tests if 15m direction stays weak: BTCUSDT 1h with horizon 4 / 8 / 24 to lower the fee share, or switch the target to realized-volatility expansion / high-volatility regime, where path-dependent hysteretic memory should matter more than for return sign.
- CPU speed: with `--n-hidden 16` the node count is only a few dozen, so 30,000 bars should run in tens of seconds on a normal Colab CPU; no high-end GPU is needed at this scale.

## Status

Set up on 2026-12-22: files uploaded to Drive and GitHub, Colab notebook prepared and opened.

v2 validation run locally on 2026-12-22 (same code as the notebook commands):

- Synthetic (8,000 bars, v2 defaults): `hlcfn_hysteretic` pearson_ic 0.44762, spearman_ic 0.43973, dir_acc 0.65286, clearly above `ridge_online` (0.34143 / 0.32583 / 0.60814). The v2 engine still recovers the known hysteretic signal.
- BTCUSDT 15m futures/um, horizon 4, most recent 30,000 feature rows (2026-02-11 to 2026-12-20 UTC), warmup 1,000, v2 `lr=0.003`, `ema_beta=0.96`: spearman_ic turned positive for both HLCFN variants — `hlcfn_raw` 0.02914 (ridge_online 0.02799), `hlcfn_hysteretic` 0.01066 — versus the negative v1 values that motivated v2. `hlcfn_raw` gross cumulative log return was +0.61187 before fees; `hlcfn_hysteretic` gross was -0.31987 and its pearson_ic was still -0.01071. After 5 bps one-way fees all variants were net negative; q=0.9 thresholding cut turnover roughly 6x and shrank the loss (raw net -0.31558, hysteretic net -0.62308) but did not cross into profit. Direction accuracy: raw 0.51500, hysteretic 0.50907, ridge 0.51083.
