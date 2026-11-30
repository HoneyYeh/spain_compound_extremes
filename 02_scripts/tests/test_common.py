"""Unit tests for common.py. Run: python -m pytest 02_scripts/tests -q"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C  # noqa: E402


def ar1(n, m, phi, rng):
    e = rng.standard_normal((n, m))
    x = np.zeros((n, m))
    for t in range(n):
        x[t] = (phi * x[t - 1] if t else 0) + e[t]
    return x


def test_mk_hamed_rao_matches_pymannkendall():
    pmk = pytest.importorskip("pymannkendall")
    rng = np.random.default_rng(1)
    n = 76
    series = []
    for phi in (0.0, 0.3, 0.6):
        for slope in (0.0, 0.02, -0.03):
            x = ar1(n, 100, phi, rng) + slope * np.arange(n)[:, None]
            series.append(x)
    X = np.hstack(series)                       # 76 x 900
    X[:, :50] = np.round(X[:, :50])             # ties
    ours = C.mk_hamed_rao(X)
    n_cmp = 0
    for c in range(X.shape[1]):
        ref = pmk.hamed_rao_modification_test(X[:, c])
        if not np.isfinite(ref.p) or ours["method"][c] != 0:
            continue
        n_cmp += 1
        assert ours["p"][c] == pytest.approx(ref.p, abs=1e-10)
        assert ours["sen"][c] == pytest.approx(ref.slope, abs=1e-12)
        assert ours["s"][c] == ref.s
    assert n_cmp > 800


def test_sen_and_ols():
    t = np.arange(50.0)
    y = (2.0 + 0.5 * t)[:, None]
    assert C.sen_slope(y)[0] == pytest.approx(0.5)
    assert C.ols_slope(y)[0] == pytest.approx(0.5)


def test_bh_fdr_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.stats.multitest")
    rng = np.random.default_rng(2)
    p = np.concatenate([rng.uniform(0, 1, 500), rng.uniform(0, 0.01, 50)])
    ref = sm.multipletests(p, method="fdr_bh")[1]
    assert np.allclose(C.bh_fdr(p), ref)


def test_gamma_lmom_recovers_parameters():
    rng = np.random.default_rng(3)
    x = rng.gamma(2.5, 40.0, size=(20000, 1))
    l1, l2, t3, n = C.lmoments_ub(x)
    a, b = C.gamma_lmom(l1, l2)
    assert a[0] == pytest.approx(2.5, rel=0.03)
    assert b[0] == pytest.approx(40.0, rel=0.03)


def test_lmoments_ub_against_definition():
    rng = np.random.default_rng(4)
    x = rng.normal(size=37)
    xs = np.sort(x)
    n = x.size
    j = np.arange(1, n + 1)
    b0 = xs.mean()
    b1 = np.sum((j - 1) / (n - 1) * xs) / n
    b2 = np.sum((j - 1) * (j - 2) / ((n - 1) * (n - 2)) * xs) / n
    l1, l2, t3, _ = C.lmoments_ub(x[:, None])
    assert l1[0] == pytest.approx(b0)
    assert l2[0] == pytest.approx(2 * b1 - b0)
    assert t3[0] == pytest.approx((6 * b2 - 6 * b1 + b0) / (2 * b1 - b0))


def test_spi_spei_are_standard_normal():
    rng = np.random.default_rng(5)
    years = 76
    months = np.tile(np.arange(1, 13), years)
    p = rng.gamma(1.5, 30.0, size=(years * 12, 4))
    p[rng.uniform(size=p.shape) < 0.05] = 0.0
    acc = C.rolling_sum(p, 3)
    calib = np.isfinite(acc).all(axis=1)
    spi, info = C.standardized_index(acc, months, "spi", calib)
    z = spi[np.isfinite(spi)]
    assert abs(z.mean()) < 0.08 and abs(z.std() - 1) < 0.08
    d = p - rng.gamma(2.0, 25.0, size=p.shape)
    accd = C.rolling_sum(d, 3)
    spei, _ = C.standardized_index(accd, months, "spei", calib)
    z = spei[np.isfinite(spei)]
    assert abs(z.mean()) < 0.08 and abs(z.std() - 1) < 0.08


def test_glo_cdf_monotone_and_bounded():
    x = np.linspace(-200, 200, 2001)
    F = C.glo_cdf(x, 10.0, 30.0, -0.2)
    assert np.all(np.diff(F) >= -1e-12)
    assert F.min() >= 0 and F.max() <= 1


def test_copula_decomposition_closure_and_null():
    rng = np.random.default_rng(6)
    cov = [[1, -0.4], [-0.4, 1]]
    e = rng.multivariate_normal([0, 0], cov, size=400)
    l = rng.multivariate_normal([-0.3, 0.6], [[1, -0.6], [-0.6, 1]], size=400)
    r = C.copula_decomposition(e[:, 0], e[:, 1], l[:, 0], l[:, 1], -1.0, 0.84)
    assert abs((r["dD"] + r["dT"] + r["dC"] + r["I"]) - r["total"]) < 1e-12
    assert r["dT"] > 0 and r["dD"] > 0
    r0 = C.copula_decomposition(e[:, 0], e[:, 1], e[:, 0], e[:, 1], -1.0, 0.84)
    for k in ("total", "dD", "dT", "dC", "I"):
        assert abs(r0[k]) < 1e-12


def test_extraterrestrial_radiation_matches_fao56_daily():
    lat = np.array([36.0, 40.0, 43.5])
    months = np.arange(1, 13)
    Ra_m = C.extraterrestrial_radiation_monthly(lat, months)
    J = np.floor(30.5 * months - 14.6)
    dr = 1 + 0.033 * np.cos(2 * np.pi / 365 * J)
    dec = 0.409 * np.sin(2 * np.pi / 365 * J - 1.39)
    phi = np.deg2rad(lat)[None, :]
    ws = np.arccos(-np.tan(phi) * np.tan(dec[:, None]))
    Ra = 24 * 60 / np.pi * 0.0820 * dr[:, None] * (ws * np.sin(phi) * np.sin(dec[:, None]) + np.cos(phi) * np.cos(dec[:, None]) * np.sin(ws))
    assert np.allclose(Ra_m, Ra, rtol=0.01)


def test_penman_monteith_fao56_example():
    # FAO-56 Example 18 (Brussels, 6 July, 100 m a.s.l., 50.8 N): Tmax 21.5,
    # Tmin 12.3, RHmax 84, RHmin 63, wind 10 km/h at 10 m, Rs 22.07 MJ/m2/day.
    # FAO-56 gives ET0 = 3.9 mm/day using ea from RHmax/RHmin; with RHmean
    # (the only humidity E-OBS provides) ea is slightly higher, so allow 0.2.
    et0 = C.pet_penman_monteith_daily(
        np.array([[21.5]]), np.array([[12.3]]),
        np.array([[(63 + 84) / 2]]),
        np.array([[22.07 / 0.0864]]),
        np.array([[10 / 3.6]]),
        np.array([100.0]), np.array([50.8]), np.array([187]))
    assert et0[0, 0] == pytest.approx(3.9, abs=0.2)


def test_pspline_smoother_edf_and_linear_preservation():
    S = C.pspline_smoother(76, edf=4.0)
    assert np.trace(S) == pytest.approx(4.0, abs=1e-3)
    line = 3 + 0.1 * np.arange(76.0)
    assert np.allclose(S @ line, line, atol=1e-6)


def test_poisson_rate_recovers_trend():
    rng = np.random.default_rng(7)
    t = np.arange(76.0)
    lam = np.exp(-1 + 0.02 * t)
    y = rng.poisson(lam[:, None] * np.ones((1, 300)))
    b, p = C.poisson_rate(y.astype(float), t)
    assert np.median(b) == pytest.approx(0.02, abs=0.004)


def test_categorical_skill_perfect_and_random():
    rng = np.random.default_rng(8)
    ref = rng.uniform(size=5000) < 0.2
    pod, far, hss = C.categorical_skill(ref, ref)
    assert pod == 1 and far == 0 and hss == pytest.approx(1)
    pod, far, hss = C.categorical_skill(rng.uniform(size=5000) < 0.2, ref)
    assert abs(hss) < 0.05


def test_rolling_sum_gaps_do_not_propagate():
    x = np.arange(1.0, 13.0)[:, None]
    full = C.rolling_sum(x, 3)
    assert np.isnan(full[:2]).all() and full[2, 0] == 6 and full[-1, 0] == 33
    g = x.copy()
    g[5] = np.nan
    r = C.rolling_sum(g, 3)
    assert np.isnan(r[5:8]).all()                 # only windows containing the gap
    assert r[8, 0] == 9 + 8 + 7 and r[4, 0] == 3 + 4 + 5
    # identical to the plain cumsum result for complete series
    rng = np.random.default_rng(3)
    y = rng.gamma(2.0, 30.0, size=(912, 50))
    c = np.cumsum(np.vstack([np.zeros((1, 50)), y]), axis=0)
    assert np.array_equal(C.rolling_sum(y, 3)[2:], c[3:] - c[:-3])
