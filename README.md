# model-training-test

HLCFN (Hysteretic Leaky Coupled Flow Network) market experiment — model training test.

This repository holds the three Python modules provided for the experiment, plus a ready-to-open Google Colab notebook. The same files are also stored in Google Drive under `MyDrive/模型訓練/model-training-test`.

## Files

- `fetch_market_data.py` — Downloads historical klines from Binance Vision static archives (`data.binance.vision`, spot and USDT perpetual futures `futures/um`) to avoid REST rate limits, with automatic epoch-unit detection (microseconds / milliseconds / seconds), CSV header detection, resumable zip cache, and optional yfinance daily/hourly macro and index data. Writes Parquet files and `fetch_manifest.json` under the chosen output directory.
- `hlcfn_engine.py` — Pure NumPy HLCFN core: dual-threshold hysteretic memory bank with heterogeneous leaky decay, coupled-learning conductance updates without backpropagation or autograd, Physarum-style metabolic decay, strictly causal feature construction, and a synthetic hysteretic sandbox dataset.
- `run_experiment.py` — Leakage-safe walk-forward evaluation against online Ridge and optional XGBoost baselines. Supports `--mode synthetic` first, then `--mode market` on a Parquet file from Drive. Writes summary JSON, predictions Parquet, conductance arrays, and a report plot.
- `hlcfn_colab.ipynb` — Colab notebook with the four setup/execution cells below, already pointed at this repo and the Drive folder above.

## Colab

Open the notebook in Colab:

https://colab.research.google.com/github/caizongxun/model-training-test/blob/main/hlcfn_colab.ipynb

Run the cells in order:

1. Mount Google Drive; data goes to `MyDrive/模型訓練/model-training-test/data`, outputs to `.../outputs`.
2. Clone or update this repo in Colab and install `pyarrow`, `yfinance`, `xgboost`, `scipy`.
3. Fetch BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT, XRPUSDT at 5m / 15m / 1h from 2020-01 (futures/um, with yfinance). The zip cache makes this resumable.
4. Run the synthetic sandbox check first, then the BTCUSDT 15m market experiment (horizon 4 bars = 1 hour, 5 bps one-way fee, XGBoost control).

## Reading the results

- Synthetic first: `hlcfn_hysteretic` should clearly beat `ridge_online` on out-of-sample `pearson_ic` / `spearman_ic` and direction accuracy where a true hysteretic signal exists. Divergence or IC near zero usually means the `--lr` / `--decay` ratio needs adjustment.
- Real market: 5 bps one-way (10 bps round trip) is close to taker-fee level, so a high-turnover model can show positive IC but negative net return after fees. A prediction-confidence threshold (`thresh > 0`) is the suggested next step.
- CPU speed: with `--n-hidden 16` the node count is only a few dozen, so 30,000 bars should run in tens of seconds on a normal Colab CPU; no high-end GPU is needed at this scale.

## Status

Set up on 2026-12-22: files uploaded to Drive and GitHub, Colab notebook prepared and opened. Data download and training runs have not been started yet.
