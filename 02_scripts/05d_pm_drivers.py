#!/usr/bin/env python3
"""Step 05d: why do Hargreaves-Samani and Penman-Monteith disagree regionally?

Two diagnostics for the Penman-Monteith cross-check of step 05b, on the same
cells (complete Penman-Monteith record, pm_cells.nc) and the same period
(period.pm_start-period.pm_end):

1. Amplification gap under each PET. CDH-SPI months are recomputed with SPI-3
   calibrated on the same period (zero-inflated gamma, centre-of-mass zero rule,
   as in step 02), so that SPI-3, SPEI-3 (Hargreaves-Samani, refitted) and SPEI-3
   (Penman-Monteith) share calibration period, cells, T80, sigma_T and
   evaluability. Gap = OLS slope of CDH-SPEI minus that of CDH-SPI (months per
   season per decade); ratio = slope CDH-SPEI / slope CDH-SPI. The CDH-SPEI slopes
   are recomputed here and checked against pm_comparison.csv.

2. Warm-season (April-September) trends of the inputs of the two PET formulas:
   mean maximum, minimum and mean temperature, diurnal temperature range (DTR),
   relative humidity, vapour pressure deficit (FAO-56: es from Tmax and Tmin,
   ea = RH/100 * es), 10 m wind speed, global radiation, and the April-September
   PET totals of both formulas. Hargreaves-Samani PET depends only on temperature
   and DTR; Penman-Monteith also responds to humidity, wind and radiation.

Outputs: 03_outputs/tables/pm_drivers.csv, logs/05d_pm_drivers.json
"""
import importlib.util
import sys
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

cfg = C.load_config()
log = C.get_logger("05d_pm_drivers")
PROC = C.path(cfg["paths"]["processed"])
TAB = C.path(cfg["paths"]["tables"])
E = C.path(cfg["paths"]["eobs_dir"])
FILES = cfg["eobs"]["files"]
Y0 = int(cfg["period"]["start"][:4])
Y1 = int(cfg["period"]["end"][:4])
PM0 = int(cfg["period"]["pm_start"][:4])
PM1 = int(cfg["period"]["pm_end"][:4])
YEARS, MONTHS = C.month_index(Y0, Y1)
WARM = cfg["compound"]["warm_season"]
CC = cfg["compound"]

spec = importlib.util.spec_from_file_location("s03", Path(__file__).resolve().parent / "03_compound_metrics.py")
s03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s03)


def read_daily(v, cells, t0, t1):
    """Daily E-OBS values of variable v for days t0..t1-1 (days since 1950-01-01)."""
    with netCDF4.Dataset(E / FILES[v]) as ds:
        var = ds["data"]
        var.set_auto_maskandscale(False)
        sc = float(getattr(var, "scale_factor", 1.0))
        of = float(getattr(var, "add_offset", 0.0))
        fv = getattr(var, "_FillValue", -9999)
        tv0 = int(ds["time"][0])
        a, b = t0 - tv0, t1 - tv0
        out = np.empty((t1 - t0, cells.size), dtype=np.float32)
        for i in range(a, b, 1500):
            j = min(b, i + 1500)
            blk = var[i:j].reshape(j - i, -1)[:, cells]
            bad = (~(blk > -9990)) if blk.dtype.kind == "f" else (blk == fv)
            x = blk.astype(np.float32) * np.float32(sc) + np.float32(of)
            x[bad] = np.nan
            out[i - a:j - a] = x
    return out


def warm_season_means(daily, midx, nmon, mon_of):
    """April-September mean of the monthly means of a daily field, per year."""
    s = np.zeros((nmon, daily.shape[1]))
    n = np.zeros((nmon, daily.shape[1]))
    ok = np.isfinite(daily)
    np.add.at(s, midx, np.where(ok, daily, 0.0))
    np.add.at(n, midx, ok)
    with np.errstate(invalid="ignore", divide="ignore"):
        mm = s / n
    yrs = np.arange(PM0, PM1 + 1)
    my = PM0 + np.arange(nmon) // 12
    warm = np.isin(mon_of, WARM)
    return np.vstack([np.nanmean(mm[(my == y) & warm], axis=0) for y in yrs])


def main():
    fl = np.load(PROC / "compound_monthly_flags.npz")
    cells = fl["cells"]
    TX80, TXsd, ev = fl["TX80"], fl["TXsd"], fl["evaluable"]
    with netCDF4.Dataset(PROC / "monthly_eobs.nc") as ds:
        nt = ds.dimensions["time"].size
        TX = np.asarray(ds["tx"][:].reshape(nt, -1)[:, cells], float)
        P = np.asarray(ds["pr"][:].reshape(nt, -1)[:, cells], float)
    with netCDF4.Dataset(PROC / "indices_pm.nc") as ds:
        S = {k: np.asarray(ds[k][:].reshape(nt, -1)[:, cells], float) for k in ("spei3_pm", "spei3_hsref", "pet_pm")}
    with netCDF4.Dataset(PROC / "indices.nc") as ds:
        pet_hs = np.asarray(ds["pet_hs"][:].reshape(nt, -1)[:, cells], float)
    with netCDF4.Dataset(PROC / "pm_cells.nc") as ds:
        complete = np.asarray(ds["pm_complete"][:]).reshape(-1)[cells] == 1
    sel = (YEARS >= PM0) & (YEARS <= PM1)
    yrs = np.arange(PM0, PM1 + 1)
    t = yrs.astype(float)

    # 1. SPI-3 calibrated on the cross-check period, and the three CDH series
    acc = C.rolling_sum(np.where(sel[:, None], P, np.nan), 3)
    spiref, _ = C.standardized_index(acc, MONTHS, "spi", sel & np.isfinite(acc).all(axis=1),
                                     clip=float(cfg["indices"]["clip_probability"]),
                                     zero_rule=cfg["indices"]["zero_rule"])
    ann = {}
    for key, D in (("spiref", spiref), ("hsref", S["spei3_hsref"]), ("pm", S["spei3_pm"])):
        comp, _, _, _ = s03.concurrent(D, TX, TX80, TXsd, CC["drought_threshold"], ev, WARM, CC["severity_d0"])
        ann[key] = np.vstack([comp[(YEARS == y) & np.isin(MONTHS, WARM)].sum(axis=0) for y in yrs])
    W = {k: np.where(complete, w, 0.0) for k, w in s03.region_weights(cells).items()}
    ref = pd.read_csv(TAB / "pm_comparison.csv").set_index("region")

    # 2. inputs of the two PET formulas (daily E-OBS), warm-season means per year
    start, end = np.datetime64(cfg["period"]["pm_start"]), np.datetime64(cfg["period"]["pm_end"])
    t0 = int((start - np.datetime64("1950-01-01")).astype(int))
    t1 = int((end - np.datetime64("1950-01-01")).astype(int)) + 1
    dates = start + np.arange(t1 - t0)
    my = dates.astype("datetime64[M]").astype(int)
    midx = my - int(start.astype("datetime64[M]").astype(int))
    nmon = int(midx.max()) + 1
    mon_of = 1 + np.arange(nmon) % 12
    dtx, dtn = read_daily("tx", cells, t0, t1), read_daily("tn", cells, t0, t1)
    drh = read_daily("hu", cells, t0, t1)
    es = (C.sat_vp(dtx) + C.sat_vp(dtn)) / 2
    fields = {"tx": dtx, "tn": dtn, "tmean": (dtx + dtn) / 2, "dtr": dtx - dtn, "rh": drh,
              "vpd": es * (1 - np.clip(drh, 0, 100) / 100)}
    warm_ann = {k: warm_season_means(v, midx, nmon, mon_of) for k, v in fields.items()}
    del dtx, dtn, drh, es, fields
    for k, v in (("wind", "fg"), ("rad", "qq")):
        warm_ann[k] = warm_season_means(read_daily(v, cells, t0, t1), midx, nmon, mon_of)
    warm_m = sel & np.isin(MONTHS, WARM)
    for k, arr in (("pet_warm_hs", pet_hs), ("pet_warm_pm", S["pet_pm"])):
        warm_ann[k] = np.vstack([np.nansum(arr[(YEARS == y) & np.isin(MONTHS, WARM)], axis=0) for y in yrs])
    assert warm_m.sum() == yrs.size * len(WARM)

    rows = []
    for r, w in W.items():
        if w.sum() <= 0:
            continue
        rec = {"region": r, "n_cells": int((w > 0).sum())}
        for key in ("spiref", "hsref", "pm"):
            s = (ann[key] * w).sum(1) / w.sum()
            rec[f"slope_{key}"] = float(C.ols_slope(s[:, None], t)[0] * 10)
            rec[f"p_{key}"] = float(C.mk_hamed_rao(s[:, None])["p"][0])
        for key in ("hsref", "pm"):
            dev = abs(rec[f"slope_{key}"] - float(ref.loc[r, f"slope_{key}"]))
            assert dev < 1e-9, f"{r} {key}: slope differs from pm_comparison.csv by {dev}"
            rec[f"gap_{key}"] = rec[f"slope_{key}"] - rec["slope_spiref"]
            rec[f"ratio_{key}"] = rec[f"slope_{key}"] / rec["slope_spiref"] if rec["slope_spiref"] > 0 else np.nan
            d = ((ann[key] - ann["spiref"]) * w).sum(1) / w.sum()
            rec[f"p_gap_{key}"] = float(C.mk_hamed_rao(d[:, None])["p"][0])
        for k, a in warm_ann.items():
            ok = np.isfinite(a).all(axis=0) & (w > 0)
            s = (a[:, ok] * w[ok]).sum(1) / w[ok].sum()
            rec[f"trend_{k}_per_decade"] = float(C.ols_slope(s[:, None], t)[0] * 10)
            rec[f"mean_{k}"] = float(s.mean())
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "pm_drivers.csv", index=False)
    rep = {"period": [PM0, PM1], "n_cells": int(complete.sum()),
           "units": {"tx": "degC", "tn": "degC", "tmean": "degC", "dtr": "degC", "rh": "%", "vpd": "kPa",
                     "wind": "m s-1 (10 m)", "rad": "W m-2", "pet_warm_hs": "mm (Apr-Sep)", "pet_warm_pm": "mm (Apr-Sep)"},
           "mainland": df[df.region == "Spain_mainland"].iloc[0].to_dict()}
    C.save_json(rep, C.path("logs/05d_pm_drivers.json"))
    for r in df.itertuples():
        if r.region.startswith(("Spain", "regime_")) or r.region == "ES100":
            log.info("%-22s SPI %.3f HS %.3f PM %.3f | gap HS %.3f PM %.3f | DTR %+.3f RH %+.2f VPD %+.3f wind %+.3f "
                     "rad %+.2f | PET warm HS %+.1f PM %+.1f", r.region, r.slope_spiref, r.slope_hsref, r.slope_pm,
                     r.gap_hsref, r.gap_pm, r.trend_dtr_per_decade, r.trend_rh_per_decade, r.trend_vpd_per_decade,
                     r.trend_wind_per_decade, r.trend_rad_per_decade, r.trend_pet_warm_hs_per_decade,
                     r.trend_pet_warm_pm_per_decade)


if __name__ == "__main__":
    main()
