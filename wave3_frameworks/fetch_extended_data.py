"""
Wave 3 Data Layer: Extended Binance Vision Futures Archive Fetcher
Expands the research universe beyond 5-coin OHLCV to:
  1) 15 liquid USDT perpetual klines (1h) from data.binance.vision/data/futures/um
  2) Monthly fundingRate archives (calc_time, funding_interval_hours, last_funding_rate)
  3) Monthly premiumIndexKlines (1h) measuring perp-vs-index basis directly
  4) Daily metrics archives (5m OI, top-trader L/S, global L/S, taker L/S) aggregated
     causally to completed hourly bars

All downloads use local resumable ZIP caching and automatic timestamp unit detection
(us / ms / s) to handle Binance archive format transitions cleanly.
"""
import argparse
import concurrent.futures
import io
import json
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

BASE = "https://data.binance.vision/data/futures/um"
DEFAULT_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT",
    "DOTUSDT", "UNIUSDT", "NEARUSDT", "ARBUSDT", "OPUSDT",
]
KLINE_COLS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades",
    "taker_buy_base", "taker_buy_quote", "ignore",
]


def iter_months(start_ym: str, end_ym: str) -> List[str]:
    sy, sm = map(int, start_ym.split("-"))
    ey, em = map(int, end_ym.split("-"))
    out, y, m = [], sy, sm
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def iter_dates(start_dt: datetime, end_dt: datetime) -> List[str]:
    out, cur = [], start_dt
    while cur <= end_dt:
        out.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)
    return out


def detect_epoch_unit(series: pd.Series) -> str:
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if vals.empty:
        return "ms"
    mx = float(vals.max())
    if mx >= 1e14:
        return "us"
    if mx >= 1e11:
        return "ms"
    return "s"


def download_zip(url: str, cache_path: Path, timeout: int = 25, force_refresh: bool = False) -> Tuple[Optional[bytes], str]:
    if not force_refresh and cache_path.exists() and cache_path.stat().st_size > 80:
        return cache_path.read_bytes(), "cached"
    try:
        r = requests.get(url, timeout=timeout)
        if r.status_code == 404:
            return None, "404"
        r.raise_for_status()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(r.content)
        return r.content, "downloaded"
    except Exception as exc:
        return None, f"err:{exc}"


def read_first_csv_from_zip(content: bytes, expected_cols: Optional[List[str]] = None) -> pd.DataFrame:
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            names = [n for n in zf.namelist() if n.endswith(".csv")]
            if not names:
                return pd.DataFrame()
            raw = zf.read(names[0])
    except zipfile.BadZipFile:
        return pd.DataFrame()
    first = raw.split(b"\n", 1)[0].decode("utf-8", errors="ignore").strip()
    if not first:
        return pd.DataFrame()
    tok0 = first.split(",", 1)[0].strip().strip('"')
    # Header exists if first token is neither pure digits nor a YYYY-MM-DD timestamp
    is_data = tok0.isdigit() or (len(tok0) >= 10 and tok0[:4].isdigit() and tok0[4] == "-")
    has_header = not is_data
    df = pd.read_csv(
        io.BytesIO(raw),
        header=0 if has_header else None,
        names=None if has_header else expected_cols,
        dtype=str,
    )
    return df


def parse_klines_zip(content: bytes, is_premium: bool = False) -> pd.DataFrame:
    df = read_first_csv_from_zip(content, expected_cols=KLINE_COLS)
    if df.empty or df.shape[1] < 7:
        return pd.DataFrame()
    cols = KLINE_COLS[: min(len(KLINE_COLS), df.shape[1])]
    df = df.iloc[:, : len(cols)].copy()
    df.columns = cols
    for c in ["open_time", "close_time"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open_time", "close_time"]).copy()
    if df.empty:
        return pd.DataFrame()
    u0 = detect_epoch_unit(df["open_time"])
    u1 = detect_epoch_unit(df["close_time"])
    df["open_time"] = pd.to_datetime(df["open_time"].astype("int64"), unit=u0, utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"].astype("int64"), unit=u1, utc=True)
    num_cols = ["open", "high", "low", "close"]
    if not is_premium:
        for c in ["volume", "quote_volume", "taker_buy_base", "taker_buy_quote"]:
            if c in df.columns:
                num_cols.append(c)
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    if "trades" in df.columns and not is_premium:
        df["trades"] = pd.to_numeric(df["trades"], errors="coerce").fillna(0).astype("int64")
    keep = ["open_time", "close_time"] + num_cols + (["trades"] if ("trades" in df.columns and not is_premium) else [])
    return df[keep].dropna(subset=["close"])


def parse_funding_zip(content: bytes) -> pd.DataFrame:
    df = read_first_csv_from_zip(content, expected_cols=["calc_time", "funding_interval_hours", "last_funding_rate"])
    if df.empty:
        return pd.DataFrame()
    cols_low = [c.strip().lower() for c in df.columns]
    df.columns = cols_low
    t_col = "calc_time" if "calc_time" in df.columns else df.columns[0]
    r_col = "last_funding_rate" if "last_funding_rate" in df.columns else (
        "funding_rate" if "funding_rate" in df.columns else df.columns[-1]
    )
    i_col = "funding_interval_hours" if "funding_interval_hours" in df.columns else None
    ts_num = pd.to_numeric(df[t_col], errors="coerce")
    valid = ts_num.notna()
    df = df.loc[valid].copy()
    if df.empty:
        return pd.DataFrame()
    unit = detect_epoch_unit(ts_num.loc[valid])
    out = pd.DataFrame({
        "funding_time": pd.to_datetime(ts_num.loc[valid].astype("int64"), unit=unit, utc=True),
        "funding_rate": pd.to_numeric(df[r_col], errors="coerce").astype("float64"),
        "funding_interval_hours": (
            pd.to_numeric(df[i_col], errors="coerce").fillna(8.0).astype("float64")
            if i_col else 8.0
        ),
    })
    return out.dropna(subset=["funding_time", "funding_rate"])


def parse_metrics_zip(content: bytes) -> pd.DataFrame:
    expected = [
        "create_time", "symbol", "sum_open_interest", "sum_open_interest_value",
        "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio",
        "count_long_short_ratio", "sum_taker_long_short_vol_ratio",
    ]
    df = read_first_csv_from_zip(content, expected_cols=expected)
    if df.empty:
        return pd.DataFrame()
    df.columns = [c.strip().lower() for c in df.columns]
    if "create_time" not in df.columns:
        return pd.DataFrame()
    out = pd.DataFrame()
    out["create_time"] = pd.to_datetime(df["create_time"], utc=True, errors="coerce")
    val_cols = [
        "sum_open_interest", "sum_open_interest_value",
        "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio",
        "count_long_short_ratio", "sum_taker_long_short_vol_ratio",
    ]
    for c in val_cols:
        out[c] = pd.to_numeric(df[c], errors="coerce").astype("float64") if c in df.columns else np.nan
    return out.dropna(subset=["create_time"])


def fetch_tasks(tasks: List[Tuple[str, Path]], workers: int, force_refresh: bool = False) -> Tuple[List[bytes], Dict[str, int]]:
    blobs, stats = [], {"downloaded": 0, "cached": 0, "404": 0, "err": 0}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(download_zip, u, p, 25, force_refresh) for u, p in tasks]
        for fut in concurrent.futures.as_completed(futs):
            b, st = fut.result()
            if st in stats:
                stats[st] += 1
            else:
                stats["err"] += 1
            if b is not None:
                blobs.append(b)
    return blobs, stats


def build_symbol_bundle(
    symbol: str,
    out_dir: Path,
    interval: str,
    start_ym: str,
    metrics_start: str,
    workers: int,
    skip_klines: bool,
    skip_metrics: bool,
    refresh_recent_days: int,
) -> Dict:
    now_utc = datetime.now(timezone.utc)
    last_month = (now_utc.replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
    months = iter_months(start_ym, last_month)
    month_start = now_utc.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    yesterday = (now_utc - timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    cache_root = out_dir / "raw_zip_cache" / "futures_um" / symbol
    pq_um = out_dir / "parquet" / "futures_um"
    pq_ext = out_dir / "parquet" / "futures_ext"
    pq_um.mkdir(parents=True, exist_ok=True)
    pq_ext.mkdir(parents=True, exist_ok=True)

    report: Dict = {"symbol": symbol}

    # 1) Standard 1h klines (skip if file exists and skip_klines=True)
    kp = pq_um / f"{symbol}_{interval}.parquet"
    if not (skip_klines and kp.exists()):
        tasks = [
            (f"{BASE}/monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{ym}.zip",
             cache_root / f"klines_{interval}" / "monthly" / f"{symbol}-{interval}-{ym}.zip")
            for ym in months
        ]
        if yesterday >= month_start:
            for ds in iter_dates(month_start, yesterday):
                tasks.append((
                    f"{BASE}/daily/klines/{symbol}/{interval}/{symbol}-{interval}-{ds}.zip",
                    cache_root / f"klines_{interval}" / "daily" / f"{symbol}-{interval}-{ds}.zip",
                ))
        blobs, st = fetch_tasks(tasks, workers)
        frames = [parse_klines_zip(b, is_premium=False) for b in blobs]
        frames = [f for f in frames if not f.empty]
        if frames:
            df = pd.concat(frames, ignore_index=True).drop_duplicates("open_time").sort_values("open_time")
            df = df[df["close_time"] < now_utc].reset_index(drop=True)
            df.to_parquet(kp, index=False)
            report["klines_rows"] = int(len(df))
        report["klines_stats"] = st
    else:
        report["klines_rows"] = "existing"

    # 2) Monthly fundingRate
    fp = pq_ext / f"{symbol}_funding.parquet"
    tasks_f = [
        (f"{BASE}/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{ym}.zip",
         cache_root / "fundingRate" / f"{symbol}-fundingRate-{ym}.zip")
        for ym in months
    ]
    blobs_f, st_f = fetch_tasks(tasks_f, workers)
    frames_f = [parse_funding_zip(b) for b in blobs_f]
    frames_f = [f for f in frames_f if not f.empty]
    if frames_f:
        df_f = pd.concat(frames_f, ignore_index=True).drop_duplicates("funding_time").sort_values("funding_time").reset_index(drop=True)
        df_f.to_parquet(fp, index=False)
        report["funding_rows"] = int(len(df_f))
    report["funding_stats"] = st_f

    # 3) Monthly premiumIndexKlines (perp - index proxy)
    pp = pq_ext / f"{symbol}_premium_{interval}.parquet"
    tasks_p = [
        (f"{BASE}/monthly/premiumIndexKlines/{symbol}/{interval}/{symbol}-{interval}-{ym}.zip",
         cache_root / f"premium_{interval}" / f"{symbol}-{interval}-{ym}.zip")
        for ym in months
    ]
    if yesterday >= month_start:
        for ds in iter_dates(month_start, yesterday):
            tasks_p.append((
                f"{BASE}/daily/premiumIndexKlines/{symbol}/{interval}/{symbol}-{interval}-{ds}.zip",
                cache_root / f"premium_{interval}" / f"{symbol}-{interval}-{ds}.zip",
            ))
    blobs_p, st_p = fetch_tasks(tasks_p, workers)
    frames_p = [parse_klines_zip(b, is_premium=True) for b in blobs_p]
    frames_p = [f for f in frames_p if not f.empty]
    if frames_p:
        df_p = pd.concat(frames_p, ignore_index=True).drop_duplicates("open_time").sort_values("open_time")
        df_p = df_p[df_p["close_time"] < now_utc].reset_index(drop=True)
        df_p.to_parquet(pp, index=False)
        report["premium_rows"] = int(len(df_p))
    report["premium_stats"] = st_p

    # 4) Daily metrics (5-min OI & L/S ratios), causally aggregated to completed 1h bars
    if not skip_metrics:
        mp = pq_ext / f"{symbol}_metrics_1h.parquet"
        m_start = datetime.strptime(metrics_start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        dates = iter_dates(m_start, yesterday)
        old_dates = dates[:-refresh_recent_days] if refresh_recent_days > 0 and len(dates) > refresh_recent_days else dates
        rec_dates = dates[-refresh_recent_days:] if refresh_recent_days > 0 else []

        tasks_old = [
            (f"{BASE}/daily/metrics/{symbol}/{symbol}-metrics-{ds}.zip",
             cache_root / "metrics" / f"{symbol}-metrics-{ds}.zip")
            for ds in old_dates
        ]
        tasks_rec = [
            (f"{BASE}/daily/metrics/{symbol}/{symbol}-metrics-{ds}.zip",
             cache_root / "metrics" / f"{symbol}-metrics-{ds}.zip")
            for ds in rec_dates
        ]
        blobs_m1, st_m1 = fetch_tasks(tasks_old, workers, force_refresh=False)
        blobs_m2, st_m2 = fetch_tasks(tasks_rec, workers, force_refresh=True) if tasks_rec else ([], {"downloaded": 0, "cached": 0, "404": 0, "err": 0})
        frames_m = [parse_metrics_zip(b) for b in (blobs_m1 + blobs_m2)]
        frames_m = [f for f in frames_m if not f.empty]
        if frames_m:
            raw_m = pd.concat(frames_m, ignore_index=True).drop_duplicates("create_time").sort_values("create_time")
            # Causal hourly aggregation: bucket [HH:00, HH:59:59] is sealed at close_time ~ HH:59:59.999
            raw_m = raw_m.set_index("create_time")
            agg = raw_m.resample("1h", label="right", closed="left").agg({
                "sum_open_interest": "last",
                "sum_open_interest_value": "last",
                "count_toptrader_long_short_ratio": "last",
                "sum_toptrader_long_short_ratio": "last",
                "count_long_short_ratio": "last",
                "sum_taker_long_short_vol_ratio": "mean",
            }).dropna(how="all").reset_index().rename(columns={"create_time": "available_time"})
            agg.to_parquet(mp, index=False)
            report["metrics_1h_rows"] = int(len(agg))
        report["metrics_stats"] = {k: st_m1.get(k, 0) + st_m2.get(k, 0) for k in ["downloaded", "cached", "404", "err"]}

    print(f"[DONE] {symbol}: {report}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 3 extended Binance futures data fetcher.")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    parser.add_argument("--interval", type=str, default="1h")
    parser.add_argument("--start-ym", type=str, default="2022-01")
    parser.add_argument("--metrics-start", type=str, default="2024-01-01")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--skip-existing-klines", action="store_true")
    parser.add_argument("--skip-metrics", action="store_true")
    parser.add_argument("--refresh-recent-days", type=int, default=7)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    manifest = {"updated_at_utc": datetime.now(timezone.utc).isoformat(), "symbols": []}
    for sym in args.symbols:
        manifest["symbols"].append(
            build_symbol_bundle(
                symbol=sym,
                out_dir=out_dir,
                interval=args.interval,
                start_ym=args.start_ym,
                metrics_start=args.metrics_start,
                workers=args.workers,
                skip_klines=args.skip_existing_klines,
                skip_metrics=args.skip_metrics,
                refresh_recent_days=args.refresh_recent_days,
            )
        )
    mf = out_dir / "extended_manifest.json"
    mf.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[ALL DONE] Manifest saved to {mf}")


if __name__ == "__main__":
    main()
