#!/usr/bin/env python3
"""Step 02: reference evapotranspiration and standardized drought indices.

PET   : Hargreaves-Samani (primary, temperature only, 1950-2025),
        Droogers-Allen modified Hargreaves (sensitivity),
        FAO-56 Penman-Monteith from E-OBS qq/hu/fg (1980-2021 cross-check,
        stage 'pm', run when those grids are present).
Index : SPI (zero-inflated gamma, unbiased PWM/L-moments) and SPEI
        (generalized logistic = 3-parameter log-logistic, unbiased PWM) at the
        scales in the config, fitted per calendar month on 1950-2025.
Output: 01_processed/indices.nc, logs/02_indices_report.json
"""
import sys
from pathlib import Path

import netCDF4
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

cfg = C.load_config()
log = C.get_logger("02_pet_spi_spei")
PROC = C.path(cfg["paths"]["processed"])
Y0 = int(cfg["period"]["start"][:4])
Y1 = int(cfg["period"]["end"][:4])
YEARS, MONTHS = C.month_index(Y0, Y1)
NDAYS = C.days_in_month(YEARS, MONTHS)


def domain_cells():
    """Flat indices of analysed cells: the mainland domain if masks exist,
    otherwise all QC-passing cells (development fallback)."""
    with netCDF4.Dataset(PROC / "monthly_eobs.nc") as ds:
        lat = ds["latitude"][:]
        lon = ds["longitude"][:]
        qc = ds["qc_ok"][:].astype(bool).reshape(-1)
    mpath = PROC / "masks.nc"
    if mpath.exists():
        with netCDF4.Dataset(mpath) as m:
            dom = m["domain"][:].astype(bool).reshape(-1)
        # keep the Balearic district and a margin of land cells for maps:
        # indices are computed for every QC cell, the domain is applied later
    cells = np.flatnonzero(qc)
    return lat, lon, cells


def load_monthly(names, cells):
    out = {}
    with netCDF4.Dataset(PROC / "monthly_eobs.nc") as ds:
        nt = ds.dimensions["time"].size
        for n in names:
            a = ds[n][:].reshape(nt, -1)
            out[n] = np.asarray(a[:, cells], dtype=np.float64)
    return out


def write_indices(fields: dict, lat, lon, cells, attrs: dict, fname="indices.nc"):
    ny, nx = lat.size, lon.size
    nt = len(YEARS)
    path = PROC / fname
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("time", nt)
        ds.createDimension("latitude", ny)
        ds.createDimension("longitude", nx)
        t = ds.createVariable("time", "i4", ("time",))
        t.units = f"months since {Y0}-01-01"
        t[:] = np.arange(nt)
        ds.createVariable("latitude", "f8", ("latitude",))[:] = lat
        ds.createVariable("longitude", "f8", ("longitude",))[:] = lon
        for k, arr in fields.items():
            v = ds.createVariable(k, "f4", ("time", "latitude", "longitude"), zlib=True,
                                  complevel=2, fill_value=np.float32(np.nan))
            full = np.full((arr.shape[0], ny * nx), np.nan, dtype=np.float32)
            full[:, cells] = arr
            v[:] = full.reshape(arr.shape[0], ny, nx)
            for a_k, a_v in attrs.get(k, {}).items():
                v.setncattr(a_k, a_v)
    return path


def compute_indices(P, PET_dict, calib, scales):
    fields, info = {}, {}
    clip = float(cfg["indices"]["clip_probability"])
    zr = cfg["indices"]["zero_rule"]
    for k in scales:
        accP = C.rolling_sum(P, k)
        spi, inf = C.standardized_index(accP, MONTHS, "spi", calib & np.isfinite(accP).all(axis=1),
                                        clip=clip, zero_rule=zr)
        fields[f"spi{k}"] = spi
        info[f"spi{k}"] = inf
        for pname, PET in PET_dict.items():
            accD = C.rolling_sum(P - PET, k)
            spei, inf2 = C.standardized_index(accD, MONTHS, "spei",
                                              calib & np.isfinite(accD).all(axis=1), clip=clip)
            suffix = "" if pname == "hs" else f"_{pname}"
            fields[f"spei{k}{suffix}"] = spei
            info[f"spei{k}{suffix}"] = inf2
    return fields, info


def stage_main():
    lat, lon, cells = domain_cells()
    lat2d = np.repeat(lat[:, None], lon.size, axis=1).reshape(-1)[cells]
    d = load_monthly(["pr", "tx", "tn"], cells)
    P, TX, TN = d["pr"], d["tx"], d["tn"]
    Ra = C.extraterrestrial_radiation_monthly(lat2d, MONTHS)
    pet_hs = C.pet_hargreaves(TX, TN, Ra, NDAYS)
    pet_da = C.pet_droogers_allen(TX, TN, P, Ra, NDAYS)
    cy = cfg["indices"]["calibration"]
    calib = (YEARS >= cy[0]) & (YEARS <= cy[1])
    scales = cfg["indices"]["scales"]
    fields, info = compute_indices(P, {"hs": pet_hs, "da": pet_da}, calib, scales)
    fields["pet_hs"] = pet_hs
    fields["pet_da"] = pet_da
    attrs = {"pet_hs": {"units": "mm month-1", "long_name": "Hargreaves-Samani (1985) reference ET"},
             "pet_da": {"units": "mm month-1", "long_name": "Droogers-Allen (2002) modified Hargreaves ET"}}
    for k in fields:
        if k.startswith("spi"):
            attrs[k] = {"long_name": f"SPI-{k[3:]} (zero-inflated gamma, unbiased PWM; calibration {cy[0]}-{cy[1]})"}
        if k.startswith("spei"):
            attrs[k] = {"long_name": f"SPEI ({k}) generalized logistic, unbiased PWM; calibration {cy[0]}-{cy[1]}"}
    write_indices(fields, lat, lon, cells, attrs)
    # diagnostics: zero-precipitation and fit failures in the warm season
    warm = cfg["compound"]["warm_season"]
    rep = {"n_cells": int(cells.size), "scales": scales}
    for k in scales:
        q = info[f"spi{k}"]["zero_fraction"]           # (12, cells)
        qw = q[[m - 1 for m in warm]]
        rep[f"spi{k}"] = {
            "warm_cellmonths_q_ge_0.25": int(np.nansum(qw >= 0.25)),
            "warm_cellmonths_q_ge_0.159": int(np.nansum(qw >= 0.159)),
            "warm_cellmonths_total": int(qw.size),
            "max_zero_fraction_warm": float(np.nanmax(qw)),
            "fit_failures": int((~info[f"spi{k}"]["fit_ok"]).sum()),
        }
        for kk in [x for x in info if x.startswith(f"spei{k}")]:
            rep[kk] = {"fit_failures": int((~info[kk]["fit_ok"]).sum())}
    # monthly P25 = 0 diagnostic of single-month precipitation (the baseline
    # design flaw this study avoids), reported for transparency
    p25 = np.full((12, cells.size), np.nan)
    for m in range(1, 13):
        p25[m - 1] = np.nanpercentile(P[MONTHS == m], 25, axis=0)
    rep["monthly_P25_zero_cellmonths_warm"] = int((p25[[m - 1 for m in warm]] == 0).sum())
    rep["monthly_P25_zero_cellmonths_all"] = int((p25 == 0).sum())
    C.save_json(rep, C.path("logs/02_indices_report.json"))
    log.info("indices written for %d cells", cells.size)


def stage_pm():
    """Penman-Monteith PET from daily E-OBS qq, hu, fg, tx, tn over
    period.pm_start-period.pm_end (E-OBS radiation has large gaps after 2021)."""
    files = cfg["eobs"]["files"]
    E = C.path(cfg["paths"]["eobs_dir"])
    for v in ("qq", "hu", "fg"):
        if not (E / files[v]).exists():
            log.warning("Penman-Monteith skipped: %s missing", files[v])
            return
    lat, lon, cells = domain_cells()
    ny, nx = lat.size, lon.size
    lat2d = np.repeat(lat[:, None], nx, axis=1).reshape(-1)[cells]
    with netCDF4.Dataset(C.path("01_processed/masks.nc")) as m:
        elev = m["elevation"][:].reshape(-1)[cells].astype(float)
    elev = np.where(np.isfinite(elev), elev, 0.0)
    start = np.datetime64(cfg["period"]["pm_start"])
    end = np.datetime64(cfg["period"]["pm_end"])
    t0 = int((start - np.datetime64("1950-01-01")).astype(int))
    t1 = int((end - np.datetime64("1950-01-01")).astype(int)) + 1
    dates = start + np.arange(t1 - t0)
    doy = (dates - dates.astype("datetime64[Y]")).astype(int) + 1
    my = dates.astype("datetime64[M]").astype(int)
    m0 = int(start.astype("datetime64[M]").astype(int))
    midx = my - m0
    nmon = int(midx.max()) + 1

    def read(v):
        with netCDF4.Dataset(E / files[v]) as ds:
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

    pm_month = np.zeros((nmon, cells.size))
    cnt = np.zeros((nmon, cells.size))
    TX, TN, RH, RS, U = read("tx"), read("tn"), read("hu"), read("qq"), read("fg")
    for a in range(0, t1 - t0, 3653):
        b = min(t1 - t0, a + 3653)
        et = C.pet_penman_monteith_daily(TX[a:b], TN[a:b], RH[a:b], RS[a:b], U[a:b],
                                         elev, lat2d, doy[a:b], cfg["pet"]["albedo"])
        ok = np.isfinite(et)
        np.add.at(pm_month, midx[a:b], np.where(ok, et, 0.0))
        np.add.at(cnt, midx[a:b], ok)
    nd = np.bincount(midx).astype(float)[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        pm = pm_month / cnt * nd
    pm[(nd - cnt) > cfg["qc"]["max_missing_days_per_month"]] = np.nan
    # merge into a 1950-2025 monthly array (NaN before 1980)
    full = np.full((len(YEARS), cells.size), np.nan)
    off = (int(str(start)[:4]) - Y0) * 12
    full[off:off + nmon] = pm[:len(YEARS) - off]
    d = load_monthly(["pr"], cells)
    P = d["pr"]
    sel = (YEARS >= int(str(start)[:4])) & (YEARS <= int(str(end)[:4]))
    calib = sel.copy()          # per-cell gaps are handled by the NaN-aware L-moments
    fields = {"pet_pm": full}
    for k in cfg["indices"]["scales"]:
        accD = C.rolling_sum(np.where(sel[:, None], P - full, np.nan), k)
        spei, _ = C.standardized_index(accD, MONTHS, "spei", calib,
                                       clip=float(cfg["indices"]["clip_probability"]))
        fields[f"spei{k}_pm"] = spei
        # Hargreaves SPEI refitted on the same period and cells, for a like-for-like comparison
    with netCDF4.Dataset(PROC / "indices.nc") as ds:
        nt = ds.dimensions["time"].size
        pet_hs = ds["pet_hs"][:].reshape(nt, -1)[:, cells].astype(float)
    for k in cfg["indices"]["scales"]:
        accD = C.rolling_sum(np.where(sel[:, None] & np.isfinite(full), P - pet_hs, np.nan), k)
        spei, _ = C.standardized_index(accD, MONTHS, "spei", calib,
                                       clip=float(cfg["indices"]["clip_probability"]))
        fields[f"spei{k}_hsref"] = spei
    write_indices(fields, lat, lon, cells, {"pet_pm": {"units": "mm month-1",
                  "long_name": "FAO-56 Penman-Monteith reference ET from E-OBS qq, hu, fg (period.pm_start to period.pm_end)"}},
                  fname="indices_pm.nc")
    log.info("Penman-Monteith indices written")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "main"
    if stage in ("main", "all"):
        stage_main()
    if stage in ("pm", "all"):
        stage_pm()
