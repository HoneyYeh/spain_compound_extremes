#!/usr/bin/env python3
"""Step 04: trends, non-linearity, change points and false discovery rate.

Cell level   : Hamed-Rao modified Mann-Kendall, Theil-Sen slope for
               continuous indices and OLS slope for discrete event counts
               (and for any index where > 25 % of domain cells have a zero
               Sen slope), the same rule as at region level;
               Benjamini-Hochberg FDR across domain cells per index.
Region level : same tests plus Poisson GLM rate (counts), penalised-spline
               GAM, segmented regression (slope change after 1980 and 2000),
               Pettitt change point; FDR across region x index tests per
               period.
Gap          : evaporative amplification gap = trend(CDH-SPEI) - trend(CDH-SPI)
               tested on the paired difference series (modified MK) with a
               moving-block bootstrap confidence interval.
"""
import sys
import warnings
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
cfg = C.load_config()
log = C.get_logger("04_trends_and_fdr")
PROC = C.path(cfg["paths"]["processed"])
TAB = C.path(cfg["paths"]["tables"])
TR = cfg["trends"]
PERIODS = cfg["period"]["trend_periods"]
RNG = np.random.default_rng(cfg["project"]["seed"])

CELL_INDICES = ["cdh_spi", "cdh_spei", "cdh_spi_sev", "cdh_spei_sev", "cdh_tmin", "cdh_tmin_sev",
                "hot_months", "hot_months_tmin", "dry_months_spi", "dry_months_spei",
                "pre_cdh_spi6", "pre_cdh_spei6", "precond_dry_spi6", "precond_dry_spei6",
                "tx_warm_mean", "tn_warm_mean", "pr_warm_mean", "dtr_warm_mean",
                "tx90p_in_drought", "tn90p_in_drought", "hwd_in_drought", "tr20_in_cdh_tmin",
                "tr20_warm", "cdh_spei_da", "jja_tx", "jja_tn"]
COUNT_INDICES = {"cdh_spi", "cdh_spei", "cdh_tmin", "hot_months", "hot_months_tmin",
                 "dry_months_spi", "dry_months_spei", "pre_cdh_spi6", "pre_cdh_spei6",
                 "precond_dry_spi6", "precond_dry_spei6", "cdh_spei_da", "cdh_spi_strict",
                 "cdh_spei_strict", "cdh_spi_p20", "cdh_spei_p20", "pre_cdh_spi7", "pre_cdh_spei7",
                 "cdh_spi_spring", "cdh_spei_spring", "cdh_spi_may_oct", "cdh_spei_may_oct",
                 "pre_cdh_spi6_tmin", "pre_cdh_spei6_tmin", "pre_cdh_spi7_tmin", "pre_cdh_spei7_tmin",
                 "precond_dry_spi7", "precond_dry_spei7", "hot_summer", "tr20_warm"}
SPARSE = set()   # filled by cell_trends: indices with > 25 % zero Sen slopes


def is_count(k):
    """Discrete event counts and zero-inflated severities get OLS slopes: the
    Theil-Sen median of pairwise slopes is often exactly zero for integer
    counts even where the Mann-Kendall test finds a significant trend."""
    return k in COUNT_INDICES or k.endswith("_sev") or "_in_" in k


def load_cells():
    with netCDF4.Dataset(PROC / "masks.nc") as m:
        dom = m["domain"][:].astype(bool).reshape(-1)
    with netCDF4.Dataset(PROC / "compound_annual.nc") as ds:
        years = ds["year"][:]
        data = {k: np.asarray(ds[k][:].reshape(years.size, -1)[:, dom], dtype=float)
                for k in CELL_INDICES if k in ds.variables}
    return years, dom, data


def cell_trends(years, data):
    rows, maps = [], {}
    for k, arr in data.items():
        for pname, (a, b) in PERIODS.items():
            sel = (years >= a) & (years <= b)
            y = arr[sel]
            t = years[sel].astype(float)
            mk = C.mk_hamed_rao(y)
            sen = mk["sen"] * 10
            ols = C.ols_slope(y, t) * 10
            zero_frac = float(np.mean(sen == 0))
            use_ols = is_count(k) or zero_frac > TR["zero_sen_fraction_for_ols"]
            if use_ols and pname == "full":
                SPARSE.add(k)
            slope = ols if use_ols else sen
            q = C.bh_fdr(mk["p"])
            n = np.isfinite(mk["p"]).sum()
            rows.append({
                "index": k, "period": pname, "n_cells": int(n),
                "slope_method": "OLS" if use_ols else "Sen",
                "zero_sen_fraction": zero_frac,
                "median_slope_per_decade": float(np.nanmedian(slope)),
                "pct_increase": float(100 * np.mean(slope[np.isfinite(slope)] > 0)),
                "pct_decrease": float(100 * np.mean(slope[np.isfinite(slope)] < 0)),
                "pct_inc_p05": float(100 * np.mean((mk["p"] < 0.05) & (slope > 0))),
                "pct_dec_p05": float(100 * np.mean((mk["p"] < 0.05) & (slope < 0))),
                "pct_inc_q05": float(100 * np.mean((q < TR["fdr_q"]) & (slope > 0))),
                "pct_dec_q05": float(100 * np.mean((q < TR["fdr_q"]) & (slope < 0))),
                "mk_fallback_three_lag": int((mk["method"] == 1).sum()),
                "mk_fallback_uncorrected": int((mk["method"] == 2).sum()),
            })
            if pname == "full" or k in ("cdh_spi", "cdh_spei", "cdh_tmin"):
                maps[f"{k}__{pname}__slope"] = slope
                maps[f"{k}__{pname}__p"] = mk["p"]
                maps[f"{k}__{pname}__q"] = q
    return pd.DataFrame(rows), maps


def gam_fit(t, y):
    from pygam import LinearGAM, s
    X = t[:, None]
    gam = LinearGAM(s(0, n_splines=TR["gam_knots"], spline_order=3)).gridsearch(
        X, y, lam=np.logspace(-3, 3, 13), progress=False)
    pred = gam.predict(X)
    ci = gam.confidence_intervals(X, width=0.95)
    edf = float(gam.statistics_["edof"])
    pval = float(gam.statistics_["p_values"][0])
    return pred, ci, edf, pval


def segmented_test(t, y, brk):
    """OLS y ~ a + b t + c (t - brk)+ ; returns c (per decade) and p."""
    X = np.column_stack([np.ones_like(t), t - t.mean(), np.maximum(t - brk, 0)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    dof = len(y) - 3
    s2 = res @ res / dof
    cov = s2 * np.linalg.inv(X.T @ X)
    tstat = beta[2] / np.sqrt(cov[2, 2])
    return beta[2] * 10, float(2 * (1 - stats.t.cdf(abs(tstat), dof)))


def block_bootstrap_slope_ci(t, d, nboot, block):
    """Moving-block bootstrap of OLS residuals around the fitted trend."""
    n = len(d)
    X = np.column_stack([np.ones(n), t - t.mean()])
    beta, *_ = np.linalg.lstsq(X, d, rcond=None)
    fit = X @ beta
    res = d - fit
    nb = int(np.ceil(n / block))
    starts = RNG.integers(0, n - block + 1, size=(nboot, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(nboot, -1)[:, :n]
    yb = fit[None, :] + res[idx]
    tc = t - t.mean()
    slopes = (yb * tc[None, :]).sum(axis=1) / (tc ** 2).sum()
    return np.percentile(slopes * 10, [2.5, 97.5])


def regional_trends():
    df = pd.read_csv(TAB / "regional_annual_series.csv")
    indices = sorted(df["index"].unique())
    rows = []
    gams = []
    for (reg, idx), g in df.groupby(["region", "index"]):
        g = g.sort_values("year")
        years = g["year"].values.astype(float)
        vals = g["value"].values.astype(float)
        for pname, (a, b) in PERIODS.items():
            sel = (years >= a) & (years <= b)
            t, y = years[sel], vals[sel]
            if not np.all(np.isfinite(y)):
                continue
            mk = C.mk_hamed_rao(y[:, None])
            sen = float(mk["sen"][0]) * 10
            ols = float(C.ols_slope(y[:, None], t)[0]) * 10
            count_like = is_count(idx) or (idx in SPARSE)
            rec = {"region": reg, "index": idx, "period": pname,
                   "mean_first_half": float(np.mean(y[: len(y) // 2])),
                   "mean_second_half": float(np.mean(y[len(y) // 2:])),
                   "sen_per_decade": sen, "ols_per_decade": ols,
                   "slope_per_decade": ols if count_like else sen,
                   "slope_method": "OLS" if count_like else "Sen",
                   "p_mk": float(mk["p"][0]), "mk_method": int(mk["method"][0])}
            if pname == "full":
                tau, K, pp = C.pettitt(y)
                rec.update({"pettitt_year": int(t[tau]), "pettitt_p": pp})
                for brk in (1980, 2000):
                    c, p = segmented_test(t, y, brk)
                    rec[f"slope_change_after_{brk}_per_decade"] = c
                    rec[f"p_slope_change_{brk}"] = p
                if np.std(y) > 0:
                    try:
                        pred, ci, edf, pg = gam_fit(t, y)
                        rec.update({"gam_edf": edf, "gam_p": pg})
                        for (s0, s1) in ((1951, 1980), (1981, 2000), (2001, 2025)):
                            m0 = (t >= s0) & (t <= s1)
                            rec[f"gam_rate_{s0}_{s1}_per_decade"] = float(
                                (pred[m0][-1] - pred[m0][0]) / (t[m0][-1] - t[m0][0]) * 10)
                        gams.append(pd.DataFrame({"region": reg, "index": idx, "year": t.astype(int),
                                                  "value": y, "gam": pred, "lo": ci[:, 0], "hi": ci[:, 1]}))
                    except Exception as e:  # pragma: no cover
                        rec["gam_error"] = str(e)[:80]
            if count_like and np.nansum(y) > 0:
                yy = y * 1.0
                br, pr_ = C.poisson_rate(yy[:, None], t)
                rec["poisson_rate_pct_per_decade"] = float((np.exp(br[0] * 10) - 1) * 100)
                rec["p_poisson"] = float(pr_[0])
            rows.append(rec)
    out = pd.DataFrame(rows)
    out["q_fdr"] = np.nan
    for pname in PERIODS:
        m = out["period"] == pname
        out.loc[m, "q_fdr"] = C.bh_fdr(out.loc[m, "p_mk"].values)
    gam_df = pd.concat(gams, ignore_index=True) if gams else pd.DataFrame()
    return out, gam_df, df


def amplification_gap(df):
    rows = []
    pairs = [("cdh_spi", "cdh_spei", "concurrent"),
             ("cdh_spi_sev", "cdh_spei_sev", "severity"),
             ("pre_cdh_spi6", "pre_cdh_spei6", "preconditioned"),
             ("dry_months_spi", "dry_months_spei", "drought_months"),
             ("cdh_spi_strict", "cdh_spei_strict", "concurrent_strict"),
             ("cdh_spi_p20", "cdh_spei_p20", "concurrent_p20")]
    for reg, g in df.groupby("region"):
        piv = g.pivot(index="year", columns="index", values="value")
        for a_k, b_k, lab in pairs:
            if a_k not in piv or b_k not in piv:
                continue
            for pname, (a, b) in PERIODS.items():
                sub = piv.loc[(piv.index >= a) & (piv.index <= b)]
                t = sub.index.values.astype(float)
                ya, yb = sub[a_k].values, sub[b_k].values
                d = yb - ya
                sa = float(C.ols_slope(ya[:, None], t)[0]) * 10
                sb = float(C.ols_slope(yb[:, None], t)[0]) * 10
                mk = C.mk_hamed_rao(d[:, None])
                lo, hi = block_bootstrap_slope_ci(t, d, TR["bootstrap_n"], TR["bootstrap_block_years"])
                rows.append({"region": reg, "pair": lab, "period": period_label(pname), "period_key": pname,
                             "slope_spi_per_decade": sa, "slope_spei_per_decade": sb,
                             "gap_per_decade": sb - sa, "gap_ci_lo": lo, "gap_ci_hi": hi,
                             "ratio_spei_to_spi": sb / sa if sa != 0 else np.nan,
                             "p_mk_difference": float(mk["p"][0]),
                             "mean_spi": float(ya.mean()), "mean_spei": float(yb.mean())})
    out = pd.DataFrame(rows)
    out["q_fdr"] = np.nan
    for (pair, pk), m in out.groupby(["pair", "period_key"]).groups.items():
        out.loc[m, "q_fdr"] = C.bh_fdr(out.loc[m, "p_mk_difference"].values)
    return out


def period_label(k):
    a, b = PERIODS[k]
    return f"{a}-{b}"


def write_maps(maps, dom):
    with netCDF4.Dataset(PROC / "masks.nc") as m:
        lat = m["latitude"][:]
        lon = m["longitude"][:]
    ny, nx = lat.size, lon.size
    with netCDF4.Dataset(PROC / "cell_trends.nc", "w") as ds:
        ds.createDimension("latitude", ny)
        ds.createDimension("longitude", nx)
        ds.createVariable("latitude", "f8", ("latitude",))[:] = lat
        ds.createVariable("longitude", "f8", ("longitude",))[:] = lon
        for k, v in maps.items():
            full = np.full(ny * nx, np.nan, dtype=np.float32)
            full[dom] = v
            ds.createVariable(k, "f4", ("latitude", "longitude"), zlib=True)[:] = full.reshape(ny, nx)


def main():
    years, dom, data = load_cells()
    cdf, maps = cell_trends(years, data)
    cdf.to_csv(TAB / "cell_trend_summary.csv", index=False)
    write_maps(maps, dom)
    log.info("cell trends done (%d rows)", len(cdf))
    rdf, gam_df, series = regional_trends()
    rdf.to_csv(TAB / "regional_trends.csv", index=False)
    gam_df.to_csv(TAB / "regional_gam_fits.csv", index=False)
    log.info("regional trends done (%d rows)", len(rdf))
    gdf = amplification_gap(series)
    gdf.to_csv(TAB / "amplification_gap.csv", index=False)
    log.info("amplification gap done (%d rows)", len(gdf))


if __name__ == "__main__":
    main()
