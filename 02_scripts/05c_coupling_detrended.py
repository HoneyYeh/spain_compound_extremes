#!/usr/bin/env python3
"""Step 05c: does the weaker dry-hot rank correlation survive within-period
detrending of temperature?

Step 05 reports Kendall's tau between the drought index D (SPI-3 or SPEI-3) and
T* = (Tmax - T80_m) / sigma_m over the evaluable April-September months of the
early (1951-1987) and late (1988-2025) periods. A strong warming trend inside a
period adds a component to T* that is unrelated to the month-to-month
variability of precipitation, which by itself lowers the rank correlation. This
step recomputes tau, per cell and period, after removing a least-squares linear
trend within each period:

  raw            T* as in step 05 (reproduced and checked against copula_cells.nc,
                 which stores float32: agreement to 1e-6)
  t_detrended    T* minus its linear trend in time, fitted separately within each
                 period over the pooled months (time = year + (month - 0.5) / 12)
  t_detrended_m  as above with a separate linear trend for each calendar month
  both_detrended D and T* both detrended (pooled linear trend within each period)

A rise of tau towards zero (tau_late > tau_early, as dry months have negative
index values) means weaker dry-hot dependence. Regional tau is the area-weighted
mean of the cell values (same weights as step 05); the share of cells with
weaker dependence is computed over domain cells, and by regime and dominant
district.

The within-period linear trends that the detrending removes are also reported
(per decade, area-weighted mean of the cell slopes over the same pooled months):
T* in standard deviations, SPI-3 and SPEI-3 in index units.
Outputs: 03_outputs/tables/coupling_detrended.csv,
         03_outputs/tables/coupling_within_period_trends.csv,
         01_processed/coupling_detrended_cells.npz, logs/05c_coupling_detrended.json
"""
import importlib.util
import json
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
log = C.get_logger("05c_coupling_detrended")
PROC = C.path(cfg["paths"]["processed"])
TAB = C.path(cfg["paths"]["tables"])

spec = importlib.util.spec_from_file_location("s05", Path(__file__).resolve().parent / "05_copula_decomposition.py")
s05 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s05)
YEARS, MONTHS, WARM = s05.YEARS, s05.MONTHS, s05.WARM
EARLY, LATE = s05.EARLY, s05.LATE
REGIMES = ["Atlantic", "Meseta", "Ebro", "Mediterranean"]
VARIANTS = ("raw", "t_detrended", "t_detrended_m", "both_detrended")
TIME = YEARS + (MONTHS - 0.5) / 12.0


def detrend(y, t):
    b, a = np.polyfit(t, y, 1)
    return y - (a + b * t)


def detrend_by_month(y, t, m):
    out = np.empty_like(y)
    for mm in np.unique(m):
        s = m == mm
        out[s] = detrend(y[s], t[s])
    return out


def cell_taus(D, Ts, evaluable):
    ev = evaluable[MONTHS - 1]
    res = {v: {p: np.full(D.shape[1], np.nan) for p in ("early", "late")} for v in VARIANTS}
    slopes = {v: {p: np.full(D.shape[1], np.nan) for p in ("early", "late")} for v in ("tstar", "index")}
    for pname, (a, b) in (("early", EARLY), ("late", LATE)):
        pm = s05.period_mask(a, b)
        for c in range(D.shape[1]):
            s = pm & ev[:, c]
            d, t, tt, mm = D[s, c], Ts[s, c], TIME[s], MONTHS[s]
            ok = np.isfinite(d) & np.isfinite(t)
            d, t, tt, mm = d[ok], t[ok], tt[ok], mm[ok]
            if d.size < 20:
                continue
            td = detrend(t, tt)
            slopes["tstar"][pname][c] = 10.0 * np.polyfit(tt, t, 1)[0]      # per decade
            slopes["index"][pname][c] = 10.0 * np.polyfit(tt, d, 1)[0]
            res["raw"][pname][c] = stats.kendalltau(D[s, c], Ts[s, c])[0]
            res["t_detrended"][pname][c] = stats.kendalltau(d, td)[0]
            res["t_detrended_m"][pname][c] = stats.kendalltau(d, detrend_by_month(t, tt, mm))[0]
            res["both_detrended"][pname][c] = stats.kendalltau(detrend(d, tt), td)[0]
    return res, slopes


def main():
    lat, lon, dom, cells, P, TX, TN, spi3, spei3, pet, evaluable = s05.load()
    Ts = s05.tstar(TX)
    W = s05.region_weights(cells)
    with netCDF4.Dataset(PROC / "masks.nc") as m:
        reg = np.asarray(m["regime"][:]).reshape(-1)[cells]
        dd = np.asarray(m["dominant_district"][:]).reshape(-1)[cells]
        codes = m.district_codes.split(",")
    with netCDF4.Dataset(PROC / "copula_cells.nc") as c:
        ref = {nm: {p: np.asarray(c[f"{nm}_tau_{p}"][:], float).reshape(-1)[cells] for p in ("early", "late")}
               for nm in ("spi", "spei")}
    rows, trows, cellout, report = [], [], {}, {"variants": VARIANTS, "periods": {"early": EARLY, "late": LATE}}
    tstar_slopes = {}
    groups = {"Spain_mainland": np.ones(cells.size, bool)}
    groups.update({f"regime_{r}": reg == i for i, r in enumerate(REGIMES)})
    groups.update({code: dd == k for k, code in enumerate(codes)})
    for nm, D in (("spi", spi3), ("spei", spei3)):
        res, slopes = cell_taus(D, Ts, evaluable)
        # T* and the evaluable months are the same for both indices, so its slopes must agree
        for p in ("early", "late"):
            if p in tstar_slopes:
                assert np.allclose(tstar_slopes[p], slopes["tstar"][p], equal_nan=True), "T* slopes differ"
            tstar_slopes[p] = slopes["tstar"][p]
        series = {f"{nm.upper()}-3": slopes["index"]}
        if nm == "spi":
            series["Tstar"] = slopes["tstar"]
        for var, sl in series.items():
            for p in ("early", "late"):
                cellout[f"slope_{var}_{p}"] = sl[p]
                for rname, w in W.items():
                    ok = np.isfinite(sl[p]) & (w > 0)
                    trows.append({"region": rname, "variable": var, "period": p,
                                  "slope_per_decade": float(np.sum(sl[p][ok] * w[ok]) / w[ok].sum())})
        # the raw values must reproduce step 05
        dev = max(float(np.nanmax(np.abs(res["raw"][p] - ref[nm][p]))) for p in ("early", "late"))
        report[f"{nm}_max_abs_dev_raw_vs_step05"] = dev
        assert dev < 1e-6, f"{nm}: raw tau differs from step 05 by {dev}"      # copula_cells.nc stores float32
        for v in VARIANTS:
            dtau = res[v]["late"] - res[v]["early"]
            cellout[f"{nm}_{v}_tau_early"] = res[v]["early"]
            cellout[f"{nm}_{v}_tau_late"] = res[v]["late"]
            cellout[f"{nm}_{v}_dtau"] = dtau
            for rname, w in W.items():
                ok = np.isfinite(res[v]["early"]) & np.isfinite(res[v]["late"]) & (w > 0)
                ws = w[ok].sum()
                rec = {"region": rname, "index": f"CDH-{nm.upper()}", "variant": v,
                       "tau_early": float(np.sum(res[v]["early"][ok] * w[ok]) / ws),
                       "tau_late": float(np.sum(res[v]["late"][ok] * w[ok]) / ws)}
                rec["dtau"] = rec["tau_late"] - rec["tau_early"]
                g = groups.get(rname)
                if g is not None:
                    okc = g & np.isfinite(dtau)
                    rec["n_cells"] = int(okc.sum())
                    rec["pct_cells_weakening"] = float(100 * (dtau[okc] > 0).mean())
                rows.append(rec)
        log.info("%s done", nm)
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "coupling_detrended.csv", index=False)
    dft = pd.DataFrame(trows)
    dft.to_csv(TAB / "coupling_within_period_trends.csv", index=False)
    report["mainland_within_period_slopes_per_decade"] = {
        f"{r.variable}|{r.period}": r.slope_per_decade for r in dft[dft.region == "Spain_mainland"].itertuples()}
    np.savez_compressed(PROC / "coupling_detrended_cells.npz", cells=cells, **cellout)
    main_ = df[df.region == "Spain_mainland"].set_index(["index", "variant"])
    report["mainland"] = {f"{i}|{v}": {k: float(main_.loc[(i, v), k]) for k in ("tau_early", "tau_late", "dtau", "pct_cells_weakening")}
                          for i, v in main_.index}
    C.save_json(report, C.path("logs/05c_coupling_detrended.json"))
    for (i, v), r in main_.iterrows():
        log.info("%s %-15s tau %.3f -> %.3f (dtau %+.3f), cells weakening %.1f %%", i, v, r.tau_early, r.tau_late,
                 r.dtau, r.pct_cells_weakening)
    for k, v in report["mainland_within_period_slopes_per_decade"].items():
        log.info("mainland within-period slope %-12s %+.3f per decade", k, v)


if __name__ == "__main__":
    main()
