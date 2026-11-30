"""Shared functions for the Spain compound dry-hot pipeline.

Everything here is vectorised over grid cells: time runs along axis 0 and
cells along axis 1 unless stated otherwise.
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from pathlib import Path

import numpy as np
import yaml
from scipy import special, stats

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------
# configuration, paths, logging
# --------------------------------------------------------------------------
def load_config() -> dict:
    import datetime as _dt

    def fix(o):
        if isinstance(o, dict):
            return {k: fix(v) for k, v in o.items()}
        if isinstance(o, list):
            return [fix(v) for v in o]
        if isinstance(o, _dt.date):
            return o.isoformat()
        return o

    with open(ROOT / "config" / "analysis_config.yml", encoding="utf-8") as f:
        return fix(yaml.safe_load(f))


def path(rel: str) -> Path:
    p = ROOT / rel
    return p


def get_logger(name: str) -> logging.Logger:
    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        stamp = time.strftime("%Y%m%d")
        fh = logging.FileHandler(log_dir / f"{name}_{stamp}.log", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        sh = logging.StreamHandler()
        sh.setFormatter(logging.Formatter("[%(name)s] %(message)s"))
        logger.addHandler(fh)
        logger.addHandler(sh)
    return logger


def save_json(obj, p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)

    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.ndarray):
            return [conv(x) for x in o.tolist()]
        if isinstance(o, float) and not math.isfinite(o):
            return None
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        return o

    with open(p, "w", encoding="utf-8") as f:
        json.dump(conv(obj), f, indent=1)


# --------------------------------------------------------------------------
# calendar helpers
# --------------------------------------------------------------------------
def month_index(start_year: int, end_year: int):
    """Return arrays (year, month) for every month in [start_year, end_year]."""
    years = np.repeat(np.arange(start_year, end_year + 1), 12)
    months = np.tile(np.arange(1, 13), end_year - start_year + 1)
    return years, months


def days_in_month(years, months):
    years = np.asarray(years)
    months = np.asarray(months)
    leap = ((years % 4 == 0) & (years % 100 != 0)) | (years % 400 == 0)
    base = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    d = base[months - 1].copy()
    d[(months == 2) & leap] = 29
    return d


# --------------------------------------------------------------------------
# rolling sums for SPI/SPEI accumulation
# --------------------------------------------------------------------------
def rolling_sum(x: np.ndarray, k: int) -> np.ndarray:
    """k-month trailing sum along axis 0; first k-1 values are NaN, and so is
    every window that contains a missing month (a gap does not propagate
    beyond the windows that include it)."""
    x = np.asarray(x, dtype=np.float64)
    out = np.full_like(x, np.nan)
    bad = ~np.isfinite(x)
    z = np.zeros((1,) + x.shape[1:])
    c = np.cumsum(np.vstack([z, np.where(bad, 0.0, x)]), axis=0)
    nb = np.cumsum(np.vstack([z, bad.astype(np.float64)]), axis=0)
    s = c[k:] - c[:-k]
    n = nb[k:] - nb[:-k]
    out[k - 1:] = np.where(n == 0, s, np.nan)
    return out


# --------------------------------------------------------------------------
# L-moments from unbiased probability-weighted moments (Hosking, 1990)
# --------------------------------------------------------------------------
def lmoments_ub(x: np.ndarray):
    """Unbiased PWM -> first three L-moments, column-wise, NaN-aware.

    x: (n, m). Returns l1, l2, t3 (each (m,)) and the count of valid values.
    """
    xs = np.sort(x, axis=0)                       # NaNs go to the end
    valid = np.isfinite(xs)
    n = valid.sum(axis=0).astype(np.float64)
    j = np.arange(1, x.shape[0] + 1, dtype=np.float64)[:, None]
    xz = np.where(valid, xs, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        b0 = xz.sum(axis=0) / n
        w1 = np.where(valid, (j - 1) / (n - 1), 0.0)
        b1 = (w1 * xz).sum(axis=0) / n
        w2 = np.where(valid, (j - 1) * (j - 2) / ((n - 1) * (n - 2)), 0.0)
        b2 = (w2 * xz).sum(axis=0) / n
        l1 = b0
        l2 = 2 * b1 - b0
        l3 = 6 * b2 - 6 * b1 + b0
        t3 = l3 / l2
    return l1, l2, t3, n


def gamma_lmom(l1, l2):
    """Gamma shape/scale from L-moments (Hosking's rational approximation;
    identical to lmom::pelgam)."""
    t = l2 / l1
    alpha = np.full_like(t, np.nan)
    a = (t > 0) & (t < 0.5)
    z = np.pi * t[a] ** 2
    alpha[a] = (1 - 0.3080 * z) / (z - 0.05812 * z ** 2 + 0.01765 * z ** 3)
    b = (t >= 0.5) & (t < 1)
    z = 1 - t[b]
    alpha[b] = (0.7213 * z - 0.5947 * z ** 2) / (1 - 2.1817 * z + 1.2113 * z ** 2)
    beta = l1 / alpha
    return alpha, beta


def glo_lmom(l1, l2, t3):
    """Generalized logistic parameters (xi, alpha, k) from L-moments
    (Hosking and Wallis, 1997; identical to lmomco::parglo)."""
    k = -t3
    small = np.abs(k) < 1e-6
    with np.errstate(divide="ignore", invalid="ignore"):
        kk = np.where(small, 1.0, k)
        alpha = np.where(small, l2, l2 * np.sin(kk * np.pi) / (kk * np.pi))
        xi = np.where(small, l1, l1 - alpha * (1 / kk - np.pi / np.sin(kk * np.pi)))
    return xi, alpha, k


def glo_cdf(x, xi, alpha, k):
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        small = np.abs(k) < 1e-6
        arg = 1 - k * (x - xi) / alpha
        y_k = -np.log(arg) / np.where(small, 1.0, k)
        y = np.where(small, (x - xi) / alpha, y_k)
        F = 1 / (1 + np.exp(-y))
        # outside the support: below lower bound (k<0) -> 0, above upper (k>0) -> 1
        F = np.where(arg <= 0, np.where(k > 0, 1.0, 0.0), F)
    return F


def standardized_index(acc: np.ndarray, months: np.ndarray, kind: str,
                       calib_mask: np.ndarray, clip: float = 1e-6,
                       zero_rule: str = "center_of_mass"):
    """SPI (kind='spi', zero-inflated gamma) or SPEI (kind='spei', GLO).

    acc: (t, m) accumulated series. Distributions are fitted separately for
    each calendar month using the time steps in calib_mask.
    Returns (index, info) where info holds per-month diagnostics.
    """
    out = np.full(acc.shape, np.nan)
    info = {"zero_fraction": np.full((12, acc.shape[1]), np.nan),
            "fit_ok": np.zeros((12, acc.shape[1]), dtype=bool)}
    for m in range(1, 13):
        sel = months == m
        xm = acc[sel]                         # (years, cells)
        cal = xm[calib_mask[sel]]
        if kind == "spi":
            pos = np.where(cal > 0, cal, np.nan)
            n_all = np.isfinite(cal).sum(axis=0).astype(float)
            n0 = (cal == 0).sum(axis=0).astype(float)
            q = np.where(n_all > 0, n0 / n_all, np.nan)
            l1, l2, _, npos = lmoments_ub(pos)
            a, b = gamma_lmom(l1, l2)
            ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (npos >= 10)
            with np.errstate(invalid="ignore"):
                G = special.gammainc(a[None, :], np.where(xm > 0, xm, 0.0) / b[None, :])
            if zero_rule == "center_of_mass":
                F = np.where(xm > 0, q[None, :] + (1 - q[None, :]) * G, q[None, :] / 2)
            else:
                F = q[None, :] + (1 - q[None, :]) * G
            info["zero_fraction"][m - 1] = q
        elif kind == "spei":
            l1, l2, t3, n = lmoments_ub(cal)
            xi, al, k = glo_lmom(l1, l2, t3)
            ok = np.isfinite(xi) & np.isfinite(al) & (al > 0) & (n >= 10)
            F = glo_cdf(xm, xi[None, :], al[None, :], k[None, :])
        else:
            raise ValueError(kind)
        F = np.clip(F, clip, 1 - clip)
        z = stats.norm.ppf(F)
        z[:, ~ok] = np.nan
        z[~np.isfinite(xm)] = np.nan
        out[sel] = z
        info["fit_ok"][m - 1] = ok
    return out, info


# --------------------------------------------------------------------------
# reference evapotranspiration
# --------------------------------------------------------------------------
def extraterrestrial_radiation_monthly(lat_deg: np.ndarray, months: np.ndarray):
    """Ra (MJ m-2 day-1) at the middle of each month (as SPEI::hargreaves).

    lat_deg: (m,), months: (t,). Returns (t, m).
    """
    J = np.floor(30.5 * months - 14.6)[:, None]
    delta = 0.409 * np.sin(0.0172 * J - 1.39)
    dr = 1 + 0.033 * np.cos(0.0172 * J)
    latr = np.deg2rad(lat_deg)[None, :]
    sset = -np.tan(latr) * np.tan(delta)
    omegas = np.arccos(np.clip(sset, -1, 1))
    Ra = 37.6 * dr * (omegas * np.sin(latr) * np.sin(delta)
                      + np.cos(latr) * np.cos(delta) * np.sin(omegas))
    return np.maximum(Ra, 0.0)


def pet_hargreaves(tmax, tmin, Ra, ndays):
    """Hargreaves and Samani (1985), monthly totals in mm."""
    tmean = (tmax + tmin) / 2
    tr = np.maximum(tmax - tmin, 0)
    et0 = 0.0023 * 0.408 * Ra * (tmean + 17.8) * np.sqrt(tr)
    return np.maximum(et0, 0) * ndays[:, None]


def pet_droogers_allen(tmax, tmin, prec, Ra, ndays):
    """Modified Hargreaves of Droogers and Allen (2002) with the monthly
    precipitation term, as in SPEI::hargreaves(Pre=...)."""
    tmean = (tmax + tmin) / 2
    tr = np.maximum(tmax - tmin, 0)
    ab = tr - 0.0123 * prec
    with np.errstate(invalid="ignore"):
        et0 = 0.0013 * 0.408 * Ra * (tmean + 17.0) * np.power(np.maximum(ab, 0), 0.76)
    return np.maximum(et0, 0) * ndays[:, None]


def sat_vp(t):
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))


def pet_penman_monteith_daily(tmax, tmin, rh, rs_wm2, u10, elev_m, lat_deg, doy,
                              albedo=0.23):
    """FAO-56 Penman-Monteith reference ET (mm/day) for daily data.

    tmax, tmin (degC), rh (%), rs_wm2 (daily mean global radiation, W m-2),
    u10 (m/s at 10 m), elev_m (m), lat_deg (deg), doy (day of year).
    Arrays broadcast as (t, m); elev_m and lat_deg are (m,), doy is (t,).
    """
    tmean = (tmax + tmin) / 2
    P = 101.3 * ((293 - 0.0065 * elev_m[None, :]) / 293) ** 5.26
    gamma = 0.000665 * P
    es = (sat_vp(tmax) + sat_vp(tmin)) / 2
    ea = np.clip(rh, 0, 100) / 100 * es
    delta = 4098 * sat_vp(tmean) / (tmean + 237.3) ** 2
    u2 = u10 * 4.87 / np.log(67.8 * 10 - 5.42)
    Rs = rs_wm2 * 0.0864                         # MJ m-2 day-1
    # extraterrestrial radiation for the day
    J = doy[:, None].astype(float)
    dr = 1 + 0.033 * np.cos(2 * np.pi / 365 * J)
    dec = 0.409 * np.sin(2 * np.pi / 365 * J - 1.39)
    phi = np.deg2rad(lat_deg)[None, :]
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(dec), -1, 1))
    Ra = 24 * 60 / np.pi * 0.0820 * dr * (ws * np.sin(phi) * np.sin(dec)
                                          + np.cos(phi) * np.cos(dec) * np.sin(ws))
    Rso = (0.75 + 2e-5 * elev_m[None, :]) * Ra
    Rns = (1 - albedo) * Rs
    ratio = np.clip(np.where(Rso > 0, Rs / Rso, 0.5), 0.3, 1.0)
    sigma = 4.903e-9
    Rnl = sigma * (((tmax + 273.16) ** 4 + (tmin + 273.16) ** 4) / 2) \
        * (0.34 - 0.14 * np.sqrt(np.maximum(ea, 0))) * (1.35 * ratio - 0.35)
    Rn = Rns - Rnl
    G = 0.0
    et0 = (0.408 * delta * (Rn - G) + gamma * 900 / (tmean + 273) * u2 * (es - ea)) \
        / (delta + gamma * (1 + 0.34 * u2))
    return np.maximum(et0, 0)


# --------------------------------------------------------------------------
# trend statistics
# --------------------------------------------------------------------------
def _rank_columns(x):
    return stats.rankdata(x, axis=0, method="average")


def sen_slope(y: np.ndarray, t: np.ndarray | None = None):
    """Theil-Sen slope per column (NaN if any NaN in the column)."""
    n = y.shape[0]
    if t is None:
        t = np.arange(n, dtype=float)
    i, j = np.triu_indices(n, k=1)
    d = (y[j] - y[i]) / (t[j] - t[i])[:, None]
    return np.median(d, axis=0)


def mk_hamed_rao(y: np.ndarray, alpha: float = 0.05):
    """Mann-Kendall test with the Hamed and Rao (1998) variance correction,
    vectorised over columns. Follows pymannkendall.hamed_rao_modification_test
    (all lags, significant ones only); where the corrected variance is not
    positive, the correction is recomputed from the first three lags, and the
    uncorrected variance is used if that also fails.

    Returns dict with s, var_s, z, p, sen, n_ns, method (0 full, 1 three-lag,
    2 uncorrected). Columns containing NaN return NaN.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    n, m = y.shape
    good = np.all(np.isfinite(y), axis=0)
    yy = np.where(good[None, :], y, 0.0)
    # S statistic
    i, j = np.triu_indices(n, k=1)
    s = np.sign(yy[j] - yy[i]).sum(axis=0)
    # ties correction
    var_s = np.empty(m)
    srt = np.sort(yy, axis=0)
    for c in range(m):
        _, cnt = np.unique(srt[:, c], return_counts=True)
        tp = cnt[cnt > 1].astype(float)
        var_s[c] = (n * (n - 1) * (2 * n + 5) - np.sum(tp * (tp - 1) * (2 * tp + 5))) / 18
    sen = np.median((yy[j] - yy[i]) / (j - i)[:, None], axis=0)
    detr = yy - np.arange(1, n + 1)[:, None] * sen[None, :]
    R = _rank_columns(detr)
    Rc = R - R.mean(axis=0)
    # autocorrelation of ranks (biased estimator, as pymannkendall.__acf)
    denom = (Rc ** 2).sum(axis=0)
    lags = np.arange(1, n)
    acf = np.empty((n - 1, m))
    for k in lags:
        acf[k - 1] = (Rc[k:] * Rc[:-k]).sum(axis=0) / np.where(denom > 0, denom, np.nan)
    bound = stats.norm.ppf(1 - alpha / 2) / np.sqrt(n)
    sig = np.abs(acf) > bound
    wts = ((n - lags) * (n - lags - 1) * (n - lags - 2)).astype(float)[:, None]
    sni = np.nansum(np.where(sig, wts * acf, 0.0), axis=0)
    n_ns = 1 + 2 / (n * (n - 1) * (n - 2)) * sni
    method = np.zeros(m, dtype=int)
    bad = ~(n_ns > 0) | ~np.isfinite(n_ns)
    if bad.any():
        sni3 = np.nansum(np.where(sig[:3], wts[:3] * acf[:3], 0.0), axis=0)
        n3 = 1 + 2 / (n * (n - 1) * (n - 2)) * sni3
        use3 = bad & (n3 > 0) & np.isfinite(n3)
        n_ns = np.where(use3, n3, n_ns)
        method[use3] = 1
        still = bad & ~use3
        n_ns = np.where(still, 1.0, n_ns)
        method[still] = 2
    v = var_s * n_ns
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(s > 0, (s - 1) / np.sqrt(v), np.where(s < 0, (s + 1) / np.sqrt(v), 0.0))
    p = 2 * (1 - stats.norm.cdf(np.abs(z)))
    out = {"s": s, "var_s": v, "z": z, "p": p, "sen": sen, "n_ns": n_ns, "method": method}
    for k_ in out:
        out[k_] = np.where(good, out[k_], np.nan) if k_ != "method" else np.where(good, out[k_], -1)
    return out


def ols_slope(y: np.ndarray, t: np.ndarray | None = None):
    n = y.shape[0]
    if t is None:
        t = np.arange(n, dtype=float)
    tc = t - t.mean()
    good = np.all(np.isfinite(y), axis=0)
    yc = np.where(good[None, :], y, 0.0)
    b = (tc[:, None] * (yc - yc.mean(axis=0))).sum(axis=0) / (tc ** 2).sum()
    return np.where(good, b, np.nan)


def poisson_rate(y: np.ndarray, t: np.ndarray | None = None, iters: int = 50):
    """Poisson GLM log-link slope per column via IRLS (vectorised).
    Returns the log-rate slope per time unit and its Wald p-value."""
    n, m = y.shape
    if t is None:
        t = np.arange(n, dtype=float)
    x = (t - t.mean()) / t.std()
    X = np.column_stack([np.ones(n), x])
    good = np.all(np.isfinite(y), axis=0) & (np.nansum(y, axis=0) > 0)
    Y = np.where(good[None, :], y, 0.0)
    beta = np.zeros((2, m))
    beta[0] = np.log(np.maximum(Y.mean(axis=0), 1e-6))
    for _ in range(iters):
        eta = X @ beta
        mu = np.exp(np.clip(eta, -30, 30))
        W = mu
        zres = eta + (Y - mu) / np.maximum(mu, 1e-12)
        # solve (X'WX) b = X'Wz per column
        a11 = W.sum(axis=0)
        a12 = (W * x[:, None]).sum(axis=0)
        a22 = (W * x[:, None] ** 2).sum(axis=0)
        r1 = (W * zres).sum(axis=0)
        r2 = (W * x[:, None] * zres).sum(axis=0)
        det = a11 * a22 - a12 ** 2
        nb0 = (a22 * r1 - a12 * r2) / det
        nb1 = (a11 * r2 - a12 * r1) / det
        conv = np.nanmax(np.abs(nb1 - beta[1])) < 1e-10 if m else True
        beta = np.vstack([nb0, nb1])
        if conv:
            break
    eta = X @ beta
    mu = np.exp(np.clip(eta, -30, 30))
    a11 = mu.sum(axis=0)
    a12 = (mu * x[:, None]).sum(axis=0)
    a22 = (mu * x[:, None] ** 2).sum(axis=0)
    det = a11 * a22 - a12 ** 2
    se1 = np.sqrt(a11 / det)
    slope = beta[1] / t.std()
    pval = 2 * (1 - stats.norm.cdf(np.abs(beta[1] / se1)))
    return np.where(good, slope, np.nan), np.where(good, pval, np.nan)


def bh_fdr(p: np.ndarray):
    """Benjamini-Hochberg adjusted p-values (q), NaN-aware, 1-D."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    nval = pv.size
    if nval == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * nval / np.arange(1, nval + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.minimum(adj, 1.0)
    out = np.empty(nval)
    out[order] = adj
    q[ok] = out
    return q


def pettitt(y: np.ndarray):
    """Pettitt (1979) change-point test for a single series.
    Returns (index of last point before the change, K, approximate p)."""
    y = np.asarray(y, dtype=float)
    n = y.size
    U = np.zeros(n)
    sgn = np.sign(y[:, None] - y[None, :])
    for t in range(n):
        U[t] = sgn[: t + 1, t + 1:].sum()
    K = np.max(np.abs(U[:-1]))
    tau = int(np.argmax(np.abs(U[:-1])))
    p = 2 * np.exp(-6 * K ** 2 / (n ** 3 + n ** 2))
    return tau, K, min(1.0, p)


# --------------------------------------------------------------------------
# penalised-spline smoother (linear operator shared by all series)
# --------------------------------------------------------------------------
def _bspline_basis(x, n_knots=10, degree=3):
    from scipy.interpolate import BSpline
    xmin, xmax = x.min(), x.max()
    inner = np.linspace(xmin, xmax, n_knots)
    dx = inner[1] - inner[0]
    knots = np.concatenate([xmin - dx * np.arange(degree, 0, -1), inner,
                            xmax + dx * np.arange(1, degree + 1)])
    nb = len(knots) - degree - 1
    B = np.zeros((x.size, nb))
    for i in range(nb):
        c = np.zeros(nb)
        c[i] = 1
        B[:, i] = BSpline(knots, c, degree, extrapolate=False)(x)
    return np.nan_to_num(B)


def pspline_smoother(n: int, edf: float = 4.0, n_knots: int = 10):
    """Smoothing matrix S (n x n) of a cubic P-spline (second-order difference
    penalty) whose effective degrees of freedom trace(S) equal edf."""
    x = np.arange(n, dtype=float)
    B = _bspline_basis(x, n_knots)
    D = np.diff(np.eye(B.shape[1]), n=2, axis=0)
    BtB = B.T @ B
    P = D.T @ D

    def S_of(lam):
        return B @ np.linalg.solve(BtB + lam * P, B.T)

    lo, hi = 1e-8, 1e8
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        tr = np.trace(S_of(mid))
        if tr > edf:
            lo = mid
        else:
            hi = mid
        if hi / lo < 1 + 1e-9:
            break
    return S_of(math.sqrt(lo * hi))


# --------------------------------------------------------------------------
# skill scores
# --------------------------------------------------------------------------
def kge(sim, obs, axis=0):
    sim = np.asarray(sim, float)
    obs = np.asarray(obs, float)
    ok = np.isfinite(sim) & np.isfinite(obs)
    s = np.where(ok, sim, np.nan)
    o = np.where(ok, obs, np.nan)
    ms, mo = np.nanmean(s, axis), np.nanmean(o, axis)
    ss, so = np.nanstd(s, axis), np.nanstd(o, axis)
    sa = s - np.expand_dims(ms, axis)
    oa = o - np.expand_dims(mo, axis)
    r = np.nanmean(sa * oa, axis) / (ss * so)
    return 1 - np.sqrt((r - 1) ** 2 + (ss / so - 1) ** 2 + (ms / mo - 1) ** 2), r


def categorical_skill(pred: np.ndarray, ref: np.ndarray, axis=0):
    """POD, FAR and Heidke skill score for boolean event series."""
    pred = np.asarray(pred, bool)
    ref = np.asarray(ref, bool)
    a = (pred & ref).sum(axis)
    b = (pred & ~ref).sum(axis)
    c = (~pred & ref).sum(axis)
    d = (~pred & ~ref).sum(axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        pod = a / (a + c)
        far = b / (a + b)
        hss = 2 * (a * d - b * c) / ((a + c) * (c + d) + (a + b) * (b + d))
    return pod, far, hss


# --------------------------------------------------------------------------
# copula / marginal decomposition of a joint exceedance probability
# --------------------------------------------------------------------------
def _ecdf_at(sample, value):
    s = sample[np.isfinite(sample)]
    return np.mean(s <= value) if s.size else np.nan


def empirical_copula(u_d, u_t, sample_d, sample_t):
    """Empirical copula of (D, T) from one sample evaluated at (u_d, u_t)."""
    ok = np.isfinite(sample_d) & np.isfinite(sample_t)
    d = sample_d[ok]
    t = sample_t[ok]
    n = d.size
    if n < 10:
        return np.nan
    rd = stats.rankdata(d, method="max") / n
    rt = stats.rankdata(t, method="max") / n
    return np.mean((rd <= u_d) & (rt <= u_t))


def joint_prob(md, mt, cop, d0, t0):
    """P(D <= d0, T > t0) using marginal sample md (for D), mt (for T) and the
    copula of sample cop=(d, t)."""
    u_d = _ecdf_at(md, d0)
    u_t = _ecdf_at(mt, t0)
    C = empirical_copula(u_d, u_t, cop[0], cop[1])
    return u_d - C


def copula_decomposition(d_early, t_early, d_late, t_late, d0, t0):
    """Symmetric three-factor decomposition of the change in
    p = P(D <= d0, T > t0) between two periods into the contributions of the
    drought marginal (dD), the temperature marginal (dT), the dependence
    (copula, dC) and the interaction I = total - (dD + dT + dC).
    Each main effect is the mean of the one-at-a-time change evaluated from
    the early state and from the late state.
    """
    E = {"d": d_early, "t": t_early}
    L = {"d": d_late, "t": t_late}

    def p(sd, st, sc):
        return joint_prob(sd["d"], st["t"], (sc["d"], sc["t"]), d0, t0)

    pEEE = p(E, E, E)
    pLLL = p(L, L, L)
    dD = 0.5 * ((p(L, E, E) - pEEE) + (pLLL - p(E, L, L)))
    dT = 0.5 * ((p(E, L, E) - pEEE) + (pLLL - p(L, E, L)))
    dC = 0.5 * ((p(E, E, L) - pEEE) + (pLLL - p(L, L, E)))
    total = pLLL - pEEE
    inter = total - (dD + dT + dC)
    return {"p_early": pEEE, "p_late": pLLL, "total": total, "dD": dD,
            "dT": dT, "dC": dC, "I": inter}


# --------------------------------------------------------------------------
# area weights
# --------------------------------------------------------------------------
def cell_area_km2(lat, lon, dlat=0.1, dlon=0.1):
    R = 6371.0088
    lat = np.asarray(lat)
    a = (np.deg2rad(dlon) * R ** 2 *
         (np.sin(np.deg2rad(lat + dlat / 2)) - np.sin(np.deg2rad(lat - dlat / 2))))
    return np.broadcast_to(a[:, None], (lat.size, np.asarray(lon).size)).copy()


# --------------------------------------------------------------------------
# station tiers: one definition for Fig. 6, Table 1, the audit report and the
# manuscript (which reads the counts from metrics_master.json)
# --------------------------------------------------------------------------
def station_tier_definitions(cfg: dict) -> dict:
    v = cfg["validation"]
    s0, s1 = v["station_start_max"], v["station_end_min"]
    return {
        "matched": "ECA&D non-blended AEMET stations whose E-OBS cell lies in the analysis domain",
        "with_series": "matched stations with a daily series of the variable",
        "monthly_r": "stations with at least 120 valid monthly values (a month is valid with at most 10% missing "
                     "days); monthly anomaly correlation",
        "long_term_anchor": f"record begins in or before {s0} and continues to {s1} or later, with at least "
                            f"{100 * v['station_min_completeness']:.0f}% of the {s0}-{s1} months valid",
        "long_term_anchor_homogeneous": "long-term anchors without a break in the station-minus-E-OBS Apr-Sep "
                                        "difference series (Pettitt p < 0.01 with a shift above 0.5 °C, or 15% "
                                        "of the warm-season mean for P)",
        "trend_eligible": f"at least {100 * v['station_trend_min_season_fraction']:.0f}% of the Apr-Sep seasons "
                          f"of the trend window have at least {v['station_season_min_months']} valid months "
                          "(E-OBS masked to the same months); these stations carry the trends in Fig. 6c,f",
        "cdh_skill": "P, Tmax and Tmin valid together in at least 50% of the 1951-2025 months (Heidke skill "
                     "of compound months)",
    }


def station_tiers(st, cfg: dict, d1: dict | None = None) -> dict:
    """Station counts per tier from 04_validation/station_matchups.csv.

    The long-term flag stored by step 06 is recomputed here from the record
    span and completeness with the configured thresholds; a mismatch raises,
    so the counts and the stated definition cannot drift apart. `d1` is the
    D1 block of logs/06b_diagnostics_report.json (1951-2022 window shared
    with ROCIO_IBEB)."""
    v = cfg["validation"]
    out = {"_definitions": station_tier_definitions(cfg), "matched": int(len(st))}
    for k in ("pr", "tx", "tn"):
        lt = st[f"{k}_longterm"].fillna(False).astype(bool)
        again = ((st[f"{k}_first_year"] <= v["station_start_max"]) & (st[f"{k}_last_year"] >= v["station_end_min"])
                 & (st[f"{k}_completeness_1951_2025"] >= v["station_min_completeness"])).fillna(False)
        if not bool((again == lt).all()):
            raise ValueError(f"{k}: stored long-term flags do not match the configured definition")
        t51 = st[f"{k}_slope_station_1951"].notna()
        rec = {"with_series": int(st[f"{k}_first_year"].notna().sum()),
               "monthly_r": int(st[f"{k}_anom_r_lag0"].notna().sum()),
               "long_term_anchor": int(lt.sum()),
               "long_term_anchor_homogeneous": int(st[f"{k}_longterm_homogeneous"].fillna(False).astype(bool).sum()),
               "trend_eligible_1951_2025": int(t51.sum()),
               "trend_eligible_1981_2025": int(st[f"{k}_slope_station_1981"].notna().sum()),
               "long_term_anchors_not_trend_eligible": int((lt & ~t51).sum())}
        if d1 and k in ("tx", "tn") and f"{k}.all" in d1:
            rec["trend_eligible_1951_2022"] = int(d1[f"{k}.all"]["n_stations"])
            if f"{k}.homogeneous_longterm" in d1:
                rec["long_term_anchor_homogeneous_1951_2022"] = int(d1[f"{k}.homogeneous_longterm"]["n_stations"])
        out[k] = rec
    out["long_term_anchor_all_three"] = int(st["all3_longterm"].fillna(False).astype(bool).sum())
    out["cdh_skill"] = int(st["cdh_spei_hss"].notna().sum())
    return out
