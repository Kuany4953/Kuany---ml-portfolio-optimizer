from __future__ import annotations
import pandas as pd
import yfinance as yf
from typing import List, Tuple

def parse_tickers(raw_text: str) -> List[str]:
    tickers = [t.strip().upper() for t in raw_text.replace("\n", ",").replace(" ", ",").split(",") if t.strip()]
    return sorted(list(dict.fromkeys(tickers)))

def fetch_prices(tickers: List[str], start: str, end: str, interval: str="1d") -> pd.DataFrame:
    if not tickers:
        return pd.DataFrame()
    df = yf.download(tickers, start=start, end=end, interval=interval,
                     auto_adjust=True, progress=False, threads=True)
    if isinstance(df.columns, pd.MultiIndex):
        prices = df["Close"].copy()
    else:
        prices = df.rename(columns={"Close": tickers[0]})[["Close"]]
    prices = prices.dropna(how="all")
    return prices

def validate_tickers(tickers: List[str]) -> Tuple[List[str], List[str]]:
    good, bad = [], []
    if not tickers:
        return good, bad
    test = yf.download(tickers, period="5d", progress=False, auto_adjust=True, threads=True)
    if isinstance(test.columns, pd.MultiIndex):
        for t in tickers:
            if "Close" in test and t in test["Close"] and test["Close"][t].dropna().shape[0] > 0:
                good.append(t)
            else:
                bad.append(t)
    else:
        t = tickers[0]
        if "Close" in test and hasattr(test["Close"], "dropna") and test["Close"].dropna().shape[0] > 0:
            good.append(t)
        else:
            bad.append(t)
    return good, bad

def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    returns = prices.pct_change().dropna(how="all")
    return returns
