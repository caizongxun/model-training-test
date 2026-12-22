import argparse
import concurrent.futures
import io
import json
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
import requests

BINANCE_BASE = "https://data.binance.vision/data"
BINANCE_COLS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades",
    "taker_buy_base",
    "taker_buy_quote",
    "ignore",
]


def iter_months(start_ym: str, end_ym: str) -> List[str]:
    sy, sm = map(int, start_ym.split("-"))
    ey, em = map(int, end_ym.split("-"))
    out = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def iter_dates(start_dt: datetime, end_dt: datetime) -> List[str]:
    out = []
    cur = start_dt
    while cur <= end_dt:
        out.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)
    return out


def detect_epoch_unit(series: pd.Series) -> str:
    val = float(series.dropna().max())
    if val >= 1e14:
        return "us"
    if val >= 1e11:
        return "ms"
    return "s"


def parse_binance_zip(content: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        if not csv_names:
            return pd.DataFrame(columns=BINANCE_COLS)
        raw_bytes = zf.read(csv_names[0])

    first_line = raw_bytes.split(b"\n", 1)[0].decode("utf-8", errors="ignore").strip()
    if not first_line:
        return pd.DataFrame(columns=BINANCE_COLS)
    first_token = first_line.split(",", 1)[0].strip().strip('"')
    has_header = not first_token.isdigit()

    df = pd.read_csv(
        io.BytesIO(raw_bytes),
        header=0 if has_header else None,
        names=BINANCE_COLS if not has_header else None,
        dtype=str,
    )
    if df.shape[1] < 11:
        return pd.DataFrame(columns=BINANCE_COLS)
    if has_header:
        df = df.iloc[:, :12].copy()
        df.columns = BINANCE_COLS[: df.shape[1]]
    for col in BINANCE_COLS:
        if col not in df.columns:
            df[col] = "0"

    df = df[BINANCE_COLS].copy()
    for c in ["open_time", "close_time", "trades"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open_time", "close_time"]).copy()
    if df.empty:
        return pd.DataFrame(columns=BINANCE_COLS)

    unit = detect_epoch_unit(df["open_time"])
    df["open_time"] = pd.to_datetime(df["open_time"].astype("int64"), unit=unit, utc=True)
    c_unit = detect_epoch_unit(df["close_time"])
    df["close_time"] = pd.to_datetime(df["close_time"].astype("int64"), unit=c_unit, utc=True)

    float_cols = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "taker_buy_base",
        "taker_buy_quote",
    ]
    for c in float_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    df["trades"] = df["trades"].fillna(0).astype("int64")
    df = df.drop(columns=["ignore"])
    df = df.dropna(subset=["open", "high", "low", "close", "volume"])
    return df


def download_one(url: str, cache_path: Path, timeout: int = 30) -> Tuple[str, Optional[bytes], str]:
    if cache_path.exists() and cache_path.stat().st_size > 100:
        return (str(cache_path), cache_path.read_bytes(), "cached")
    try:
        resp = requests.get(url, timeout=timeout)
        if resp.status_code == 404:
            return (url, None, "404")
        resp.raise_for_status()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(resp.content)
        return (str(cache_path), resp.content, "downloaded")
    except Exception as exc:
        return (url, None, f"error:{exc}")


def fetch_binance_symbol(
    market: str,
    symbol: str,
    interval: str,
    start_ym: str,
    out_dir: Path,
    workers: int = 8,
) -> dict:
    now_utc = datetime.now(timezone.utc)
    last_completed_month_dt = now_utc.replace(day=1) - timedelta(days=1)
    end_ym = last_completed_month_dt.strftime("%Y-%m")

    cache_dir = out_dir / "raw_zip_cache" / market.replace("/", "_") / symbol / interval
    months = iter_months(start_ym, end_ym)

    tasks = []
    for ym in months:
        fname = f"{symbol}-{interval}-{ym}.zip"
        url = f"{BINANCE_BASE}/{market}/monthly/klines/{symbol}/{interval}/{fname}"
        tasks.append((url, cache_dir / "monthly" / fname))

    # 補齊當月已結束日期之日檔
    month_start = now_utc.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    yesterday = (now_utc - timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    if yesterday >= month_start:
        for ds in iter_dates(month_start, yesterday):
            fname = f"{symbol}-{interval}-{ds}.zip"
            url = f"{BINANCE_BASE}/{market}/daily/klines/{symbol}/{interval}/{fname}"
            tasks.append((url, cache_dir / "daily" / fname))

    frames = []
    stats = {"downloaded": 0, "cached": 0, "404": 0, "errors": 0}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(download_one, u, p) for u, p in tasks]
        for fut in concurrent.futures.as_completed(futs):
            _, data, status = fut.result()
            if status == "downloaded":
                stats["downloaded"] += 1
            elif status == "cached":
                stats["cached"] += 1
            elif status == "404":
                stats["404"] += 1
            else:
                stats["errors"] += 1
            if data is not None:
                df_part = parse_binance_zip(data)
                if not df_part.empty:
                    frames.append(df_part)

    if not frames:
        print(f"[WARN] No data collected for {market} {symbol} {interval}")
        return {"market": market, "symbol": symbol, "interval": interval, "rows": 0, "stats": stats}

    full_df = pd.concat(frames, ignore_index=True)
    full_df = full_df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
    # 僅保留已完成收盤的 K 棒
    full_df = full_df[full_df["close_time"] < now_utc].reset_index(drop=True)

    market_tag = market.replace("/", "_")
    parquet_dir = out_dir / "parquet" / market_tag
    parquet_dir.mkdir(parents=True, exist_ok=True)
    out_path = parquet_dir / f"{symbol}_{interval}.parquet"
    full_df.to_parquet(out_path, index=False)

    info = {
        "market": market,
        "symbol": symbol,
        "interval": interval,
        "rows": int(len(full_df)),
        "start_utc": str(full_df["open_time"].min()),
        "end_utc": str(full_df["open_time"].max()),
        "path": str(out_path),
        "stats": stats,
    }
    print(f"[OK] {market} {symbol} {interval}: {info['rows']} rows ({info['start_utc']} -> {info['end_utc']})")
    return info


def fetch_yfinance_tickers(tickers: List[str], out_dir: Path) -> List[dict]:
    try:
        import yfinance as yf
    except ImportError:
        print("[SKIP] yfinance not installed; skipping equity/macro download.")
        return []

    yf_dir = out_dir / "parquet" / "yfinance"
    yf_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for ticker in tickers:
        safe_name = ticker.replace("^", "IDX_").replace("-", "_").replace(".", "_")
        for interval, period in [("1d", "max"), ("1h", "730d")]:
            try:
                df = yf.download(
                    ticker,
                    period=period,
                    interval=interval,
                    auto_adjust=True,
                    progress=False,
                )
                if df is None or df.empty:
                    continue
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df = df.reset_index()
                ts_col = "Datetime" if "Datetime" in df.columns else "Date"
                df = df.rename(
                    columns={
                        ts_col: "open_time",
                        "Open": "open",
                        "High": "high",
                        "Low": "low",
                        "Close": "close",
                        "Volume": "volume",
                    }
                )
                df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
                keep = [c for c in ["open_time", "open", "high", "low", "close", "volume"] if c in df.columns]
                df = df[keep].dropna(subset=["close"]).sort_values("open_time").reset_index(drop=True)
                out_path = yf_dir / f"{safe_name}_{interval}.parquet"
                df.to_parquet(out_path, index=False)
                info = {
                    "market": "yfinance",
                    "symbol": ticker,
                    "interval": interval,
                    "rows": int(len(df)),
                    "start_utc": str(df["open_time"].min()),
                    "end_utc": str(df["open_time"].max()),
                    "path": str(out_path),
                }
                results.append(info)
                print(f"[OK] yfinance {ticker} {interval}: {info['rows']} rows")
            except Exception as exc:
                print(f"[WARN] yfinance {ticker} {interval} failed: {exc}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Binance Vision & yfinance datasets to Google Drive.")
    parser.add_argument("--out-dir", type=str, required=True, help="Output folder path (e.g. Drive path).")
    parser.add_argument("--market", type=str, default="futures/um", choices=["spot", "futures/um"])
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    parser.add_argument("--intervals", nargs="+", default=["15m", "1h", "5m"])
    parser.add_argument("--start-ym", type=str, default="2020-01")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--with-yfinance", action="store_true")
    parser.add_argument(
        "--yf-tickers",
        nargs="+",
        default=["SPY", "QQQ", "GLD", "DX-Y.NYB", "^TWII", "0050.TW"],
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": [],
    }

    for symbol in args.symbols:
        for interval in args.intervals:
            info = fetch_binance_symbol(
                market=args.market,
                symbol=symbol,
                interval=interval,
                start_ym=args.start_ym,
                out_dir=out_dir,
                workers=args.workers,
            )
            manifest["datasets"].append(info)

    if args.with_yfinance:
        manifest["datasets"].extend(fetch_yfinance_tickers(args.yf_tickers, out_dir))

    manifest_path = out_dir / "fetch_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
