from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from typing import Literal

Objective = Literal["max_sharpe", "min_vol", "target_return"]

def _bounds(n, lb, ub):
    return tuple((lb, ub) for _ in range(n))

def _constraints_sum_to_one(n):
    return {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

def mean_variance_opt(mu: pd.Series, cov: pd.DataFrame, rf: float = 0.0,
                      objective: Objective = "max_sharpe",
                      wmin: float = 0.0, wmax: float = 1.0,
                      target_ret: float | None = None) -> pd.Series:
    tickers = list(mu.index)
    n = len(tickers)
    mu_v = mu.values
    cov_v = cov.values

    def port_stats(w):
        r = w @ mu_v
        v = np.sqrt(w @ cov_v @ w)
        return r, v

    def neg_sharpe(w):
        r, v = port_stats(w)
        return -(r - rf) / (v + 1e-12)

    def vol(w):
        return port_stats(w)[1]

    w0 = np.repeat(1.0 / n, n)
    cons = [_constraints_sum_to_one(n)]
    bnds = _bounds(n, wmin, wmax)

    if objective == "max_sharpe":
        res = minimize(neg_sharpe, w0, bounds=bnds, constraints=cons, method="SLSQP")
    elif objective == "min_vol":
        res = minimize(vol, w0, bounds=bnds, constraints=cons, method="SLSQP")
    elif objective == "target_return":
        if target_ret is None:
            target_ret = float(mu.mean())
        cons = cons + [{"type": "eq", "fun": lambda w, tr=target_ret: w @ mu_v - tr}]
        res = minimize(vol, w0, bounds=bnds, constraints=cons, method="SLSQP")
    else:
        raise ValueError("Unknown objective")

    w = res.x if res.success else w0
    return pd.Series(w, index=tickers)

# ---- HRP ----
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

def _cov_to_corr(cov):
    d = np.sqrt(np.diag(cov))
    corr = cov / np.outer(d, d)
    corr = np.clip(corr, -1, 1)
    return corr

def hrp_weights(cov: pd.DataFrame) -> pd.Series:
    corr = _cov_to_corr(cov.values)
    dist = np.sqrt(0.5 * (1 - corr))
    dist = (dist + dist.T) / 2.0
    np.fill_diagonal(dist, 0.0)

    Z = linkage(squareform(dist, checks=False), method="ward")

    def seriation(Z, N, cur_index):
        if cur_index < N:
            return [cur_index]
        else:
            left = int(Z[cur_index - N, 0])
            right = int(Z[cur_index - N, 1])
            return seriation(Z, N, left) + seriation(Z, N, right)

    N = cov.shape[0]
    sort_ix = seriation(Z, N, 2*N-2)
    cov_ = cov.values[sort_ix][:, sort_ix]
    tickers = list(cov.columns)

    w = np.ones(N)
    def get_ivp(covmat):
        ivp = 1.0 / np.diag(covmat)
        ivp /= ivp.sum()
        return ivp

    def split_weights(covmat, start, end):
        if end - start <= 1:
            return
        mid = start + (end - start)//2
        left = slice(start, mid)
        right = slice(mid, end)
        cov_l = covmat[left, left]
        cov_r = covmat[right, right]
        w_l = get_ivp(cov_l)
        w_r = get_ivp(cov_r)
        var_l = float(w_l.T @ cov_l @ w_l)
        var_r = float(w_r.T @ cov_r @ w_r)
        alpha = 1.0 - var_l / (var_l + var_r)
        w[left] *= alpha
        w[right] *= (1.0 - alpha)
        split_weights(covmat, start, mid)
        split_weights(covmat, mid, end)

    split_weights(cov_, 0, N)
    w_series = pd.Series(0.0, index=tickers)
    for i, idx in enumerate(sort_ix):
        w_series.iloc[idx] = w[i]
    return w_series / w_series.sum()

# ---- Black–Litterman ----
def black_litterman(mu_prior: pd.Series, cov: pd.DataFrame,
                    P: np.ndarray, Q: np.ndarray,
                    tau: float = 0.05, omega: np.ndarray | None = None) -> pd.Series:
    import numpy as np
    n = len(mu_prior)
    cov_n = cov.values
    tau_cov = tau * cov_n
    if omega is None:
        omega = np.diag(np.diag(P @ tau_cov @ P.T))
    inv_tau_cov = np.linalg.inv(tau_cov)
    middle = P.T @ np.linalg.inv(omega) @ P
    m = np.linalg.inv(inv_tau_cov + middle) @ (inv_tau_cov @ mu_prior.values + P.T @ np.linalg.inv(omega) @ Q)
    return pd.Series(m, index=mu_prior.index)

def efficient_frontier(mu: pd.Series, cov: pd.DataFrame, rf: float,
                       points: int = 30, wmin: float = 0.0, wmax: float = 1.0) -> pd.DataFrame:
    rets = np.linspace(mu.min(), mu.max(), points)
    out = []
    mu_v = mu.values
    cov_v = cov.values
    for tr in rets:
        w = mean_variance_opt(mu, cov, rf, "target_return", wmin, wmax, tr)
        port_ret = float(w @ mu_v)
        port_vol = float(np.sqrt(w @ cov_v @ w))
        out.append((port_vol, port_ret))
    ef = pd.DataFrame(out, columns=["vol", "ret"])
    ef["sharpe"] = (ef["ret"] - rf) / ef["vol"].replace(0, np.nan)
    return ef
