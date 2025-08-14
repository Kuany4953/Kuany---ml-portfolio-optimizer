from __future__ import annotations
import pandas as pd
from .optimizer import mean_variance_opt

def monthly_rebalance_backtest(prices: pd.DataFrame, rf: float, wmin=0.0, wmax=1.0):
    rets = prices.pct_change().dropna()
    monthly_ends = rets.resample("M").last().index
    wealth = [1.0]
    dates = []
    for i in range(12, len(monthly_ends)-1):
        end = monthly_ends[i]
        nxt = monthly_ends[i+1]
        window = rets.loc[:end].iloc[-252:]
        mu = window.mean() * 252
        cov = window.cov() * 252
        w = mean_variance_opt(mu, cov, rf=rf, wmin=wmin, wmax=wmax, objective="max_sharpe")
        mret = (1 + rets.loc[end:nxt, w.index] @ w).prod()
        wealth.append(wealth[-1] * mret)
        dates.append(nxt)
    curve = pd.Series(wealth[1:], index=dates, name="Portfolio")
    bench = (1 + rets.mean(axis=1)).resample("M").prod().cumprod()
    bench.name = "Equal Weight"
    return pd.concat([curve, bench], axis=1).dropna()
