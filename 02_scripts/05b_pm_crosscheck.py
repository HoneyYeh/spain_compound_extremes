#!/usr/bin/env python3
"""Step 05b: Hargreaves vs FAO-56 Penman-Monteith cross-check, 1980-2021.

Both SPEI-3 variants are fitted on the same calibration period and cells
(E-OBS radiation has large gaps over Spain after 2021; cells without
complete radiation are left out of both)
(indices_pm.nc from step 02 'pm'); CDH-SPEI months use the main T80, sigma_T
and evaluability fields from step 03, so the only difference is the PET
formulation. Outputs:
  03_outputs/tables/pm_comparison.csv   regional trends and means, both PETs
  01_processed/pm_cells.nc               cell trend maps (HS, PM)
  logs/05b_pm_report.json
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
log = C.get_logger("05b_pm_crosscheck")
PROC = C.path(cfg["paths"]["processed"])
TAB = C.path(cfg["paths"]["tables"])
Y0 = int(cfg["period"]["start"][:4])
Y1 = int(cfg["period"]["end"][:4])
PM0 = int(cfg["period"]["pm_start"][:4])
PM1 = int(cfg["period"]["pm_end"][:4])
YEARS, MONTHS = C.month_index(Y0, Y1)
WARM = cfg["compound"]["warm_season"]

spec = importlib.util.spec_from_file_location("s03", Path(__file__).resolve().parent / "03_compound_metrics.py")
s03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s03)


def main():
    pm_path = PROC / "indices_pm.nc"
    if not pm_path.exists():
        log.warning("indices_pm.nc missing; run 02_pet_spi_spei.py pm first")
        return
    fl = np.load(PROC / "compound_monthly_flags.npz")
    cells = fl["cells"]
    TX80, TXsd, ev = fl["TX80"], fl["TXsd"], fl["evaluable"]
    with netCDF4.Dataset(PROC / "monthly_eobs.nc") as ds:
        nt = ds.dimensions["time"].size
        lat = ds["latitude"][:]
        lon = ds["longitude"][:]
        TX = np.asarray(ds["tx"][:].reshape(nt, -1)[:, cells], float)
        P = np.asarray(ds["pr"][:].reshape(nt, -1)[:, cells], float)
    with netCDF4.Dataset(pm_path) as ds:
        S = {k: np.asarray(ds[k][:].reshape(nt, -1)[:, cells], float) for k in ("spei3_pm", "spei3_hsref", "pet_pm")}
    with netCDF4.Dataset(PROC / "indices.nc") as ds:
        pet_hs = np.asarray(ds["pet_hs"][:].reshape(nt, -1)[:, cells], float)
    dthr = cfg["compound"]["drought_threshold"]
    yrs = np.arange(PM0, PM1 + 1)
    sel_m = (YEARS >= PM0) & (YEARS <= PM1)
    ann = {}
    for key, D in (("hsref", S["spei3_hsref"]), ("pm", S["spei3_pm"])):
        comp, _, _, _ = s03.concurrent(D, TX, TX80, TXsd, dthr, ev, WARM, cfg["compound"]["severity_d0"])
        a = np.zeros((yrs.size, cells.size))
        for i, y in enumerate(yrs):
            m = (YEARS == y) & np.isin(MONTHS, WARM)
            a[i] = comp[m].sum(axis=0)
        ann[key] = a
    # cells with a complete Penman-Monteith SPEI-3 record (after the two leading months)
    win = np.flatnonzero(sel_m)[2:]
    complete = np.isfinite(S["spei3_pm"][win]).all(axis=0) & np.isfinite(S["spei3_hsref"][win]).all(axis=0)
    W = {k: np.where(complete, w, 0.0) for k, w in s03.region_weights(cells).items()}
    t = yrs.astype(float)
    rows = []
    # monthly agreement of the two SPEI-3 series and of PET (warm season)
    warm = sel_m & np.isin(MONTHS, WARM)
    a3, b3 = S["spei3_hsref"][warm], S["spei3_pm"][warm]
    r_cell = np.array([np.corrcoef(a3[:, j], b3[:, j])[0, 1] if np.isfinite(a3[:, j]).all() and np.isfinite(b3[:, j]).all()
                       else np.nan for j in range(cells.size)])
    pet_ratio = np.nansum(S["pet_pm"][sel_m], 0) / np.nansum(pet_hs[sel_m], 0)
    for r, w in W.items():
        if w.sum() <= 0:
            continue
        rec = {"region": r}
        for key in ("hsref", "pm"):
            s = (ann[key] * w).sum(1) / w.sum()
            mk = C.mk_hamed_rao(s[:, None])
            rec[f"slope_{key}"] = float(C.ols_slope(s[:, None], t)[0] * 10)
            rec[f"p_{key}"] = float(mk["p"][0])
            rec[f"mean_{key}"] = float(s.mean())
        hs_pet = (np.nansum(pet_hs[sel_m], 0) / yrs.size * w).sum() / w.sum()
        pm_pet = (np.nansum(S["pet_pm"][sel_m], 0) / yrs.size * w).sum() / w.sum()
        rec["pet_annual_hs_mm"] = float(hs_pet)
        rec["pet_annual_pm_mm"] = float(pm_pet)
        ok = np.isfinite(r_cell) & (w > 0)
        rec["median_r_spei3_warm"] = float(np.median(r_cell[ok])) if ok.any() else np.nan
        # PET trends (annual totals)
        for key, arr in (("hs", pet_hs), ("pm", S["pet_pm"])):
            tot = np.array([np.nansum(arr[YEARS == y], 0) for y in yrs])
            s = (tot * w).sum(1) / w.sum()
            rec[f"pet_trend_{key}_mm_per_decade"] = float(C.ols_slope(s[:, None], t)[0] * 10)
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "pm_comparison.csv", index=False)
    # cell maps
    ny, nx = lat.size, lon.size
    with netCDF4.Dataset(PROC / "pm_cells.nc", "w") as ds:
        ds.createDimension("latitude", ny)
        ds.createDimension("longitude", nx)
        ds.createVariable("latitude", "f8", ("latitude",))[:] = lat
        ds.createVariable("longitude", "f8", ("longitude",))[:] = lon
        for key in ("hsref", "pm"):
            full = np.full(ny * nx, np.nan)
            full[cells] = C.ols_slope(ann[key], t) * 10
            v = ds.createVariable(f"cdh_spei_slope_{key}", "f4", ("latitude", "longitude"), fill_value=np.float32(np.nan))
            v[:] = full.reshape(ny, nx)
            v.units = f"months per decade ({PM0}-{PM1})"
        full = np.full(ny * nx, np.nan)
        full[cells] = pet_ratio
        ds.createVariable("pet_ratio_pm_to_hs", "f4", ("latitude", "longitude"), fill_value=np.float32(np.nan))[:] = full.reshape(ny, nx)
        full = np.full(ny * nx, np.nan)
        full[cells] = r_cell
        ds.createVariable("r_spei3_warm", "f4", ("latitude", "longitude"), fill_value=np.float32(np.nan))[:] = full.reshape(ny, nx)
        full = np.full(ny * nx, np.nan)
        full[cells] = complete.astype(float)
        v = ds.createVariable("pm_complete", "f4", ("latitude", "longitude"), fill_value=np.float32(np.nan))
        v[:] = full.reshape(ny, nx)
        v.long_name = f"1 = complete Penman-Monteith SPEI-3 record {PM0}-{PM1} (cell used), 0 = incomplete (excluded)"
    dom = (s03.region_weights(cells)["Spain_mainland"] > 0) & complete
    ma, mb = C.ols_slope(ann["hsref"], t)[dom] * 10, C.ols_slope(ann["pm"], t)[dom] * 10
    rep = {"period": [PM0, PM1], "n_cells": int(dom.sum()),
           "n_domain_cells_without_complete_pm": int(((s03.region_weights(cells)["Spain_mainland"] > 0) & ~complete).sum()),
           "cell_slope_spatial_r": float(np.corrcoef(ma, mb)[0, 1]),
           "cell_sign_agreement_pct": float(100 * np.mean(np.sign(ma) == np.sign(mb))),
           "median_cell_r_spei3_warm": float(np.nanmedian(r_cell[dom])),
           "median_pet_ratio_pm_to_hs": float(np.nanmedian(pet_ratio[dom]))}
    C.save_json(rep, C.path("logs/05b_pm_report.json"))
    log.info("PM cross-check written: %s", rep)


if __name__ == "__main__":
    main()
