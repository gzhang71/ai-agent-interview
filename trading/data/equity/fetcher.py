import argparse
from datetime import datetime

import pandas as pd
import yfinance as yf


def fetch_ohlcv(
    symbol: str,
    start_date: str,
    end_date: str,
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Fetch OHLCV price data for an equity symbol using yfinance.

    Args:
        symbol: Stock ticker symbol (e.g. "AAPL")
        start_date: Start date in "YYYY-MM-DD" format (inclusive)
        end_date: End date in "YYYY-MM-DD" format (exclusive)
        interval: Data interval — "1d", "1h", "5m", etc.

    Returns:
        DataFrame indexed by datetime with columns: Open, High, Low, Close, Volume

    Raises:
        ValueError: if symbol is empty or dates are invalid
        RuntimeError: if yfinance returns no data
    """
    if not symbol or not symbol.strip():
        raise ValueError("symbol must be a non-empty string")

    try:
        datetime.strptime(start_date, "%Y-%m-%d")
        datetime.strptime(end_date, "%Y-%m-%d")
    except ValueError as e:
        raise ValueError(f"Dates must be in YYYY-MM-DD format: {e}") from e

    if start_date >= end_date:
        raise ValueError(f"start_date ({start_date}) must be before end_date ({end_date})")

    df = yf.download(symbol.upper(), start=start_date, end=end_date, interval=interval, progress=False)

    if df.empty:
        raise RuntimeError(
            f"No data returned for symbol '{symbol}' between {start_date} and {end_date}. "
            "Check that the ticker is valid and the date range includes trading days."
        )

    # Drop non-price columns yfinance may include
    cols_to_drop = [c for c in df.columns if c in ("Dividends", "Stock Splits", "Capital Gains")]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    # Flatten MultiIndex columns produced by yf.download for a single ticker
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch OHLCV equity data via yfinance")
    parser.add_argument("symbol", type=str, help="Stock ticker symbol, e.g. AAPL")
    parser.add_argument("--start", required=True, help="Start date YYYY-MM-DD (inclusive)")
    parser.add_argument("--end", required=True, help="End date YYYY-MM-DD (exclusive)")
    parser.add_argument("--interval", default="1d", help="Data interval (default: 1d)")
    parser.add_argument(
        "--output",
        choices=["csv", "json", "print"],
        default="print",
        help="Output format (default: print)",
    )
    args = parser.parse_args()

    df = fetch_ohlcv(args.symbol, args.start, args.end, args.interval)

    if args.output == "csv":
        print(df.to_csv())
    elif args.output == "json":
        print(df.to_json(orient="records", date_format="iso"))
    else:
        print(df.to_string())


if __name__ == "__main__":
    main()
