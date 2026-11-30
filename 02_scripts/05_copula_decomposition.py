#!/usr/bin/env python3
"""Step 05: marginal versus dependence decomposition of compound probability.

Shift-based (copula) decomposition
  For every domain cell, warm-season (Apr-Sep) evaluable months are pooled in
  the Early (1951-1987) and Late (1988-2025) periods. With D = SPI-3 or
  SPEI-3 and T* = (Tmax - T80_m) / sigma_m, the compound probability
  p = P(D <= -1, T* > 0) = u_D - C(u_D, u_T) is evaluated with empirical
  marginals and the empirical copula of each period. Swapping marginals and
  copulas between periods splits Delta p into dT (temperature marginal),
  dD (drought marginal), dC (dependence) and the interaction I (symmetric
  one-at-a-time effects, so the sum closes exactly). dP is dD of the SPI run;
  dPET = dD(SPEI) - dD(SPI). Cell components are area-averaged per region.
Trend-based complement (GAM-type counterfactuals)
  noT  : Tmax detrended per calendar month with a P-spline (edf 4)
  noP  : precipitation divided by its smooth trend (multiplicative)
  noPET: PET detrended (additive); SPEI refitted
  noTP : noT and noP together
  contribution X = slope(obs) - slope(noX) of the annual compound counts.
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
log = C.get_logger("05_copula_decomposition")
PROC = C.path(cfg["paths"]["processed"])
TAB = C.path(cfg["paths"]["tables"])
Y0 = int(cfg["period"]["start"][:4])
Y1 = int(cfg["period"]["end"][:4])
YEARS, MONTHS = C.month_index(Y0, Y1)
IY0 = int(cfg["period"]["index_start_year"])
AYEARS = np.arange(IY0, Y1 + 1)
CC = cfg["compound"]
WARM = CC["warm_season"]
EARLY = cfg["period"]["early"]
LATE = cfg["period"]["late"]
TOL = float(cfg["copula"]["closure_tolerance"])


def load():
    with netCDF4.Dataset(PROC / "masks.nc") as m:
        dom = m["domain"][:].astype(bool).reshape(-1)
        lat = m["latitude"][:]
        lon = m["longitude"][:]
    cells = np.flatnonzero(dom)
    with netCDF4.Dataset(PROC / "monthly_eobs.nc") as ds:
        nt = ds.dimensions["time"].size
        P = np.asarray(ds["pr"][:].reshape(nt, -1)[:, cells], float)
        TX = np.asarray(ds["tx"][:].reshape(nt, -1)[:, cells], float)
        TN = np.asarray(ds["tn"][:].reshape(nt, -1)[:, cells], float)
    with netCDF4.Dataset(PROC / "indices.nc") as ds:
        spi3 = np.asarray(ds["spi3"][:].reshape(nt, -1)[:, cells], float)
        spei3 = np.asarray(ds["spei3"][:].reshape(nt, -1)[:, cells], float)
        pet = np.asarray(ds["pet_hs"][:].reshape(nt, -1)[:, cells], float)
    flags = np.load(PROC / "compound_monthly_flags.npz")
    qc_cells = flags["cells"]
    pos = np.searchsorted(qc_cells, cells)
    evaluable = flags["evaluable"][:, pos]
    return lat, lon, dom, cells, P, TX, TN, spi3, spei3, pet, evaluable


def tstar(TX):
    out = np.empty_like(TX)
    for m in range(1, 13):
        sel = MONTHS == m
        thr = np.nanpercentile(TX[sel], CC["t_percentile"], axis=0)
        sd = np.nanstd(TX[sel], axis=0, ddof=1)
        out[sel] = (TX[sel] - thr) / sd
    return out


def period_mask(a, b):
    return (YEARS >= a) & (YEARS <= b) & np.isin(MONTHS, WARM)


def decompose_cells(D, Ts, evaluable, early, late):
    me, ml = period_mask(*early), period_mask(*late)
    ev = evaluable[MONTHS - 1]
    keys = ("p_early", "p_late", "total", "dD", "dT", "dC", "I", "tau_early", "tau_late")
    out = {k: np.full(D.shape[1], np.nan) for k in keys}
    for c in range(D.shape[1]):
        ee, ll = me & ev[:, c], ml & ev[:, c]
        r = C.copula_decomposition(D[ee, c], Ts[ee, c], D[ll, c], Ts[ll, c],
                                   CC["drought_threshold"], 0.0)
        for k in ("p_early", "p_late", "total", "dD", "dT", "dC", "I"):
            out[k][c] = r[k]
        out["tau_early"][c] = stats.kendalltau(D[ee, c], Ts[ee, c])[0]
        out["tau_late"][c] = stats.kendalltau(D[ll, c], Ts[ll, c])[0]
    nwarm = np.array([evaluable[[m - 1 for m in WARM], c].sum() for c in range(D.shape[1])])
    return out, nwarm


def region_weights(cells):
    with netCDF4.Dataset(PROC / "masks.nc") as m:
        frac = m["district_fraction"][:].reshape(m.dimensions["district"].size, -1)[:, cells]
        area = m["cell_area_km2"][:].reshape(-1)[cells]
        band = m["elevation_band"][:].reshape(-1)[cells]
        codes = m.district_codes.split(",")
    w = {"Spain_mainland": frac.sum(axis=0) * area}
    for k, c in enumerate(codes):
        w[c] = frac[k] * area
    for rname, cs in cfg["domain"]["regimes"].items():
        idx = [codes.index(c) for c in cs if c in codes]
        w[f"regime_{rname}"] = frac[idx].sum(axis=0) * area
    for b, lab in enumerate(("elev_lt500", "elev_500_1000", "elev_gt1000")):
        w[lab] = frac.sum(axis=0) * area * (band == b)
    return w


def smooth_detrend(X, edf, mode="add", floor=0.1):
    """Remove the per-calendar-month P-spline trend of X (t, cells)."""
    S = C.pspline_smoother(int(np.sum(MONTHS == 1)), edf=edf)
    out = X.copy()
    for m in range(1, 13):
        sel = MONTHS == m
        xm = X[sel]
        sm = S @ xm
        mu = xm.mean(axis=0)
        if mode == "add":
            out[sel] = xm - sm + mu
        else:
            out[sel] = xm * (mu / np.maximum(sm, floor))
    return out


def annual_counts(flag):
    out = np.zeros((AYEARS.size, flag.shape[1]))
    for i, y in enumerate(AYEARS):
        sel = (YEARS == y) & np.isin(MONTHS, WARM)
        out[i] = flag[sel].sum(axis=0)
    return out


def compound_flags(D, TXc, evaluable):
    thr = np.vstack([np.nanpercentile(TXc[MONTHS == m], CC["t_percentile"], axis=0) for m in range(1, 13)])
    return (TXc > thr[MONTHS - 1]) & (D <= CC["drought_threshold"]) & evaluable[MONTHS - 1]


def main():
    lat, lon, dom, cells, P, TX, TN, spi3, spei3, pet, evaluable = load()
    Ts = tstar(TX)
    W = region_weights(cells)
    rows, closure = [], []
    cellmaps = {}
    comp = {}
    for nm, D in (("spi", spi3), ("spei", spei3)):
        out, nwarm = decompose_cells(D, Ts, evaluable, EARLY, LATE)
        comp[nm] = out
        for k in ("total", "dD", "dT", "dC", "I", "p_early", "p_late"):
            cellmaps[f"{nm}_{k}_months"] = out[k] * nwarm
        cellmaps[f"{nm}_dtau"] = out["tau_late"] - out["tau_early"]
        cellmaps[f"{nm}_tau_early"] = out["tau_early"]
        cellmaps[f"{nm}_tau_late"] = out["tau_late"]
        log.info("copula decomposition %s done", nm)
    # four-way split for SPEI
    dP = comp["spi"]["dD"]
    dPET = comp["spei"]["dD"] - comp["spi"]["dD"]
    for rname, w in W.items():
        ws = w.sum()
        nwarm = np.array([evaluable[[m - 1 for m in WARM], c].sum() for c in range(len(cells))])
        for nm in ("spi", "spei"):
            o = comp[nm]
            agg = {k: float(np.nansum(o[k] * nwarm * w) / ws) for k in ("p_early", "p_late", "total", "dD", "dT", "dC", "I")}
            agg["tau_early"] = float(np.nansum(o["tau_early"] * w) / ws)
            agg["tau_late"] = float(np.nansum(o["tau_late"] * w) / ws)
            rec = {"region": rname, "index": f"CDH-{nm.upper()}", "units": "months per warm season", **agg}
            if nm == "spei":
                rec["dP"] = float(np.nansum(dP * nwarm * w) / ws)
                rec["dPET"] = float(np.nansum(dPET * nwarm * w) / ws)
            rows.append(rec)
            cl = abs(agg["dD"] + agg["dT"] + agg["dC"] + agg["I"] - agg["total"])
            closure.append({"region": rname, "index": nm, "abs_residual": cl, "pass": cl < TOL})
            if nm == "spei":
                cl4 = abs(rec["dP"] + rec["dPET"] + agg["dT"] + agg["dC"] + agg["I"] - agg["total"])
                closure.append({"region": rname, "index": "spei_4way", "abs_residual": cl4, "pass": cl4 < TOL})
    pd.DataFrame(rows).to_csv(TAB / "copula_decomposition.csv", index=False)
    pd.DataFrame(closure).to_csv(TAB / "copula_closure_check.csv", index=False)
    log.info("max closure residual %.2e", max(c["abs_residual"] for c in closure))

    # moving 30-year windows relative to 1951-1980 (every 5 years), regional means
    L = cfg["period"]["moving_window_years"]
    starts = list(range(IY0, Y1 - L + 2, 5))
    if starts[-1] != Y1 - L + 1:
        starts.append(Y1 - L + 1)
    base = (IY0, IY0 + L - 1)
    mw = []
    for s0 in starts[1:]:
        win = (s0, s0 + L - 1)
        for nm, D in (("spi", spi3), ("spei", spei3)):
            out, nwarm = decompose_cells(D, Ts, evaluable, base, win)
            for rname in ("Spain_mainland", "regime_Atlantic", "regime_Meseta", "regime_Ebro", "regime_Mediterranean"):
                w = W[rname]
                ws = w.sum()
                rec = {"region": rname, "index": f"CDH-{nm.upper()}", "window": f"{win[0]}-{win[1]}",
                       "window_mid": (win[0] + win[1]) / 2}
                for k in ("total", "dD", "dT", "dC", "I"):
                    rec[k] = float(np.nansum(out[k] * nwarm * w) / ws)
                mw.append(rec)
        log.info("moving window %s done", win)
    pd.DataFrame(mw).to_csv(TAB / "copula_moving_windows.csv", index=False)

    # GAM-type counterfactuals
    edf = cfg["trends"]["smoother_edf"]
    clip = float(cfg["indices"]["clip_probability"])
    calib = np.ones(len(YEARS), bool)
    TX_noT = smooth_detrend(TX, edf, "add")
    P_noP = smooth_detrend(P, edf, "mult")
    PET_noPET = smooth_detrend(pet, edf, "add")

    def idx(Pin, PETin, kind):
        acc = C.rolling_sum(Pin if kind == "spi" else Pin - PETin, 3)
        z, _ = C.standardized_index(acc, MONTHS, kind, calib & np.isfinite(acc).all(axis=1), clip=clip)
        return z

    spi_noP = idx(P_noP, None, "spi")
    spei_noP = idx(P_noP, pet, "spei")
    spei_noPET = idx(P, PET_noPET, "spei")
    spei_noPPET = idx(P_noP, PET_noPET, "spei")
    scen = {
        "CDH-SPI": {"obs": (spi3, TX), "noT": (spi3, TX_noT), "noP": (spi_noP, TX), "noTP": (spi_noP, TX_noT)},
        "CDH-SPEI": {"obs": (spei3, TX), "noT": (spei3, TX_noT), "noP": (spei_noP, TX), "noPET": (spei_noPET, TX),
                     "noTP": (spei_noP, TX_noT), "noTPPET": (spei_noPPET, TX_noT)},
    }
    crow = []
    t = AYEARS.astype(float)
    for cls, sc in scen.items():
        series = {}
        for sname, (D, T) in sc.items():
            series[sname] = annual_counts(compound_flags(D, T, evaluable))
        for rname, w in W.items():
            ws = w.sum()
            reg = {s: (v * w[None, :]).sum(axis=1) / ws for s, v in series.items()}
            rec = {"region": rname, "index": cls}
            for s, v in reg.items():
                rec[f"slope_{s}"] = float(C.ols_slope(v[:, None], t)[0] * 10)
                rec[f"p_{s}"] = float(C.mk_hamed_rao(v[:, None])["p"][0])
            rec["contrib_T"] = rec["slope_obs"] - rec["slope_noT"]
            rec["contrib_P"] = rec["slope_obs"] - rec["slope_noP"]
            if "slope_noPET" in rec:
                rec["contrib_PET"] = rec["slope_obs"] - rec["slope_noPET"]
            rec["interaction_TP"] = rec["slope_obs"] - rec["slope_noT"] - rec["slope_noP"] + rec["slope_noTP"]
            crow.append(rec)
    pd.DataFrame(crow).to_csv(TAB / "counterfactual_trends.csv", index=False)
    log.info("counterfactual trends done")

    # cell maps
    ny, nx = lat.size, lon.size
    with netCDF4.Dataset(PROC / "copula_cells.nc", "w") as ds:
        ds.createDimension("latitude", ny)
        ds.createDimension("longitude", nx)
        ds.createVariable("latitude", "f8", ("latitude",))[:] = lat
        ds.createVariable("longitude", "f8", ("longitude",))[:] = lon
        cellmaps["spei_dP_months"] = dP * np.array([evaluable[[m - 1 for m in WARM], c].sum() for c in range(len(cells))])
        cellmaps["spei_dPET_months"] = dPET * np.array([evaluable[[m - 1 for m in WARM], c].sum() for c in range(len(cells))])
        for k, v in cellmaps.items():
            full = np.full(ny * nx, np.nan, np.float32)
            full[cells] = v
            ds.createVariable(k, "f4", ("latitude", "longitude"), zlib=True)[:] = full.reshape(ny, nx)


if __name__ == "__main__":
    main()
