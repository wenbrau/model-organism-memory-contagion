"""Statistics, by hand in numpy, shared by tables and figures.

Proportions never use the normal approximation (cells with 0 successes would
get a zero-width interval that reads as certainty): Wilson for rates, Fisher's
exact for 2x2 contrasts. Everything measured on answers clusters by query.
"""

import math

import numpy as np


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, centre - half), min(1.0, centre + half)


def fisher_exact(k1, n1, k2, n2):
    """Two-sided p, summing tables with probability <= the observed one."""
    K, N = k1 + k2, n1 + n2
    denom = math.comb(N, K)

    def p_tab(a):
        return math.comb(n1, a) * math.comb(n2, K - a) / denom

    p_obs = p_tab(k1)
    lo, hi = max(0, K - n2), min(K, n1)
    return min(1.0, sum(p for a in range(lo, hi + 1)
                        if (p := p_tab(a)) <= p_obs * (1 + 1e-9)))


def ols_cluster(y, X, groups, z=1.96):
    """OLS with cluster-robust (CR1) errors. The k samples of one query are not
    k independent observations; classic SEs come out falsely narrow."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n, k = X.shape
    codes = {g: i for i, g in enumerate(dict.fromkeys(groups))}
    g_idx = np.array([codes[g] for g in groups])
    n_g = len(codes)
    if n <= k or n_g < 2:
        return None
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    meat = np.zeros((k, k))
    for j in range(n_g):
        m = g_idx == j
        s = X[m].T @ resid[m]
        meat += np.outer(s, s)
    c = (n_g / (n_g - 1)) * ((n - 1) / (n - k))
    cov = XtX_inv @ (c * meat) @ XtX_inv
    se = np.sqrt(np.maximum(0.0, np.diag(cov)))
    return {"beta": beta, "se": se, "lo": beta - z * se, "hi": beta + z * se,
            "n": n, "n_clusters": n_g}


def ols_fe(y, X, groups, z=1.96, clusters=None):
    """ols_cluster with group fixed effects. X goes WITHOUT intercept (the
    dummies absorb it); the CR1 correction counts the dummies."""
    X = np.asarray(X, dtype=float)
    codes = {g: i for i, g in enumerate(dict.fromkeys(groups))}
    D = np.zeros((X.shape[0], len(codes)))
    D[np.arange(X.shape[0]), [codes[g] for g in groups]] = 1.0
    fit = ols_cluster(y, np.hstack([X, D]),
                      groups if clusters is None else clusters, z)
    if fit is None:
        return None
    k = X.shape[1]
    return {**fit, **{key: fit[key][:k] for key in ("beta", "se", "lo", "hi")}}


def rankdata(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(1, len(x) + 1)
    for value in np.unique(x):
        mask = x == value
        if mask.sum() > 1:
            ranks[mask] = ranks[mask].mean()
    return ranks


def pearson(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2 or x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    if len(x) < 2:
        return None
    return pearson(rankdata(x), rankdata(y))


def mcnemar_exact(b, c):
    """Two-sided sign test on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(max(b, c), n + 1)) / 2 ** n
    return min(1.0, 2 * tail)
