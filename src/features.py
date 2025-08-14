from __future__ import annotations
import pandas as pd
import numpy as np

def add_tech_features(prices: pd.DataFrame, windows=(5, 10, 20, 60)) -> dict[str, pd.DataFrame]:
    feats = {}
    for t in prices.columns:
        p = prices[t].dropna()
        if p.empty:
            continue
        df = pd.DataFrame(index=p.index)
        rets = p.pct_change()
        df["ret_1d"] = rets
        for w in windows:
            df[f"mom_{w}"] = p.pct_change(w)
            df[f"ma_{w}"] = p.rolling(w).mean()
            df[f"px_over_ma_{w}"] = p / df[f"ma_{w}"]
            df[f"vol_{w}"] = rets.rolling(w).std() * np.sqrt(252)
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        feats[t] = df
    return feats

def make_label_next_month_return(prices: pd.Series) -> pd.Series:
    return prices.pct_change().shift(-21).rolling(21).sum()
