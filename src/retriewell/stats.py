"""Clustered statistics for per-query evaluation scores.

Queries that share an item (the captions of one image, the paraphrases of one scenario) are correlated, so the item,
not the query, is the independent unit. Everything here takes per-query values plus a group code per query.
"""
from __future__ import annotations

import math
import numbers
from statistics import NormalDist

import numpy as np

Z95 = 1.959963984540054   # two-sided 95% normal critical value


# ---------------------------------------------------------------- groups

def _missing(x) -> bool:
    if x is None:
        return True
    try:
        return bool(x != x)                      # NaN, NaT, Decimal('NaN')
    except TypeError:                            # pandas.NA refuses to be compared
        return True


def _key(x) -> str:
    if isinstance(x, (bool, np.bool_)):
        return f's:{x}'
    if isinstance(x, numbers.Integral):
        return f'n:{int(x)}'                     # exact, however large
    if isinstance(x, numbers.Real):
        f = float(x)
        return f'n:{int(f)}' if f.is_integer() and abs(f) < 2 ** 53 else f'n:{f!r}'
    return f's:{x}'


def group_index(groups) -> np.ndarray:
    """Map group labels to integer codes 0..k-1.

    Labels must be one-dimensional. Numbers are compared as numbers (1 and 1.0 are the same group, large integer ids
    stay exact) and strings as strings ('1' is a different group from 1). Missing labels (None, NaN, NaT, pandas.NA)
    are rejected.
    """
    arr = groups if isinstance(groups, np.ndarray) else np.asarray(list(groups), dtype=object)
    if arr.ndim != 1:
        raise ValueError('groups must be one label per query (1-D). For two groupings at once, pass the coarser one; '
                         'crossed groupings are not supported yet.')
    if arr.dtype.kind in 'biu':
        return np.unique(arr, return_inverse=True)[1].ravel()
    if arr.dtype.kind == 'f':
        if not np.isfinite(arr).all():
            raise ValueError('group labels contain NaN or inf')
        return np.unique(arr, return_inverse=True)[1].ravel()
    keys = []
    for x in arr:
        if _missing(x):
            raise ValueError('group labels contain a missing value (None, NaN, NaT or NA)')
        keys.append(_key(x))
    return np.unique(np.asarray(keys), return_inverse=True)[1].ravel()


def weighted_group_size(g) -> float:
    """Size-weighted mean group size, the m in the design effect 1 + (m - 1) ICC."""
    sizes = np.bincount(np.asarray(g)); sizes = sizes[sizes > 0]
    return float((sizes ** 2).sum() / sizes.sum())


def effective_groups(g) -> float:
    """n^2 / sum(n_g^2): the number of equally sized groups carrying the same information. Equals k when balanced."""
    sizes = np.bincount(np.asarray(g)).astype(float)
    return float(sizes.sum() ** 2 / (sizes ** 2).sum())


def bm_df(g) -> float:
    """Bell-McCaffrey degrees of freedom for the CR2 standard error of a mean (identity working model).

    Equals k - 1 for k equal-sized groups; larger (less conservative) than effective groups - 1 when sizes are skewed.
    Closed form of (tr M)^2 / tr(M^2) with M = C N C - n u u', c_j = 1 / (n sqrt(1 - p_j)), u_j = c_j p_j.
    """
    sizes = np.bincount(np.asarray(g)).astype(float); sizes = sizes[sizes > 0]
    n = sizes.sum(); p = sizes / n
    if len(sizes) < 2:
        return float('nan')
    c2 = 1 / (n * n * (1 - p)); a = c2 * sizes; u2 = c2 * p * p
    tr_m2 = (a * a).sum() - 2 * n * (a * u2).sum() + n * n * u2.sum() ** 2
    return float((1 / n) ** 2 / tr_m2) if tr_m2 > 0 else float('nan')


# ---------------------------------------------------------------- standard errors

def naive_se(values) -> float:
    """Standard error of the mean, treating every query as independent."""
    v = np.asarray(values, float)
    return float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float('nan')


def cluster_se(values, g) -> float:
    """Cluster-robust standard error of the mean, clusters = groups (CR2 small-sample correction).

    Each squared group total is divided by 1 - n_g / n. With equal group sizes this equals the common CR1 correction
    k / (k - 1) exactly; with one query per group it equals the naive SE exactly.
    """
    v = np.asarray(values, float); g = np.asarray(g); k = int(g.max()) + 1; n = len(v)
    if k < 2:
        return float('nan')
    sizes = np.bincount(g, minlength=k)
    totals = np.bincount(g, v - v.mean(), minlength=k)
    return float(math.sqrt((totals ** 2 / (1 - sizes / n)).sum()) / n)


def _bootstrap_se(values, g, reps=1000, seed=0) -> float:
    """Cluster bootstrap SE (resample whole groups). Used in tests as an independent check."""
    v = np.asarray(values, float); g = np.asarray(g); k = int(g.max()) + 1
    sums, sizes = np.bincount(g, v, minlength=k), np.bincount(g, minlength=k)
    draws = np.random.default_rng(seed).integers(0, k, (reps, k))
    return float((sums[draws].sum(1) / sizes[draws].sum(1)).std(ddof=1))


def icc1(values, g) -> float:
    """One-way random-effects ICC(1) for unbalanced groups (ANOVA estimator); nan if undefined."""
    v = np.asarray(values, float); g = np.asarray(g); k = int(g.max()) + 1; n = len(v)
    if k < 2 or n <= k:
        return float('nan')
    sizes = np.bincount(g, minlength=k); means = np.bincount(g, v, minlength=k) / sizes; grand = v.mean()
    msb = (sizes * (means - grand) ** 2).sum() / (k - 1)
    msw = ((v - means[g]) ** 2).sum() / (n - k)
    n0 = (n - (sizes ** 2).sum() / n) / (k - 1)
    denom = msb + (n0 - 1) * msw
    return float((msb - msw) / denom) if denom > 0 else float('nan')


# ---------------------------------------------------------------- Student t without SciPy

def _betacf(a, b, x):
    """Continued fraction for the regularised incomplete beta function (Numerical Recipes, Lentz's method)."""
    tiny = 1e-300; qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > tiny else tiny); h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d; d = 1 / (d if abs(d) > tiny else tiny)
        c = 1 + aa / c if abs(1 + aa / c) > tiny else tiny; h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d; d = 1 / (d if abs(d) > tiny else tiny)
        c = 1 + aa / c if abs(1 + aa / c) > tiny else tiny; delta = d * c; h *= delta
        if abs(delta - 1) < 1e-14:
            break
    return h


def _betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbeta) * _betacf(a, b, x) / a
    return 1 - math.exp(lbeta) * _betacf(b, a, 1 - x) / b


def t_sf(t: float, df: float) -> float:
    """Upper tail P(T > t) of Student's t, accurate far into the tail."""
    if not math.isfinite(df) or df > 1e7:
        return 0.5 * math.erfc(t / math.sqrt(2))
    if t < 0:
        return 1 - t_sf(-t, df)
    return 0.5 * _betainc(df / 2, 0.5, df / (df + t * t))


def t_cdf(t: float, df: float) -> float:
    return 1 - t_sf(t, df)


def t_ppf(p: float, df: float) -> float:
    """Quantile of Student's t (df > 0, may be fractional as from Satterthwaite)."""
    if not 0 < p < 1:
        raise ValueError('p must be between 0 and 1')
    if not df > 0:
        raise ValueError('df must be positive')
    if not math.isfinite(df) or df > 1e7:
        return NormalDist().inv_cdf(p)
    if p < 0.5:
        return -t_ppf(1 - p, df)
    lo, hi = 0.0, 1.0
    while t_sf(hi, df) > 1 - p:                   # widen the bracket as far as needed (df near 1 has heavy tails)
        lo, hi = hi, hi * 10
        if hi > 1e300:
            return float('inf')
    for _ in range(300):
        mid = (lo + hi) / 2
        if t_sf(mid, df) > 1 - p:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-12 * max(1.0, hi):
            break
    return (lo + hi) / 2


def p_value(t: float, df: float) -> float:
    """Two-sided p-value of a t statistic."""
    return min(1.0, 2 * t_sf(abs(t), df))


def critical(df: float, level: float = 0.95) -> float:
    """Two-sided critical value."""
    return t_ppf(1 - (1 - level) / 2, df)


def power_multiplier(df: float, alpha: float = 0.05, power: float = 0.80) -> float:
    """A true gap this many SEs wide is detected with the given power: t(1 - alpha/2) + t(power). About 2.8."""
    return t_ppf(1 - alpha / 2, df) + t_ppf(power, df)
