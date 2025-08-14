import numpy as np
import pandas as pd

def annualize_return(daily_returns: pd.Series | pd.DataFrame, trading_days: int = 252):
    mu = daily_returns.mean() * trading_days
    return mu

def annualize_vol(daily_returns: pd.Series | pd.DataFrame, trading_days: int = 252):
    sigma = daily_returns.std(ddof=1) * np.sqrt(trading_days)
    return sigma

def sharpe_ratio(mu, sigma, rf=0.0):
    return (mu - rf) / np.where(sigma==0, np.nan, sigma)

def to_percent(x, digits=2):
    return (x * 100).round(digits)
