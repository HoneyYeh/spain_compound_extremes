#!/usr/bin/env python3
"""Step 01: grid QC, monthly aggregation, daily heat diagnostics and masks.

Inputs  : 00_raw/eobs_v34_iberia/*.nc (Iberian subsets of E-OBS v34.0e),
          E-OBS elevation, MITECO Demarcaciones Hidrograficas PHC 2022-2027.
Outputs : 01_processed/monthly_eobs.nc   monthly P, Tmax, Tmin and daily-based
                                         heat counts (TX90p, TN90p, heatwave
                                         days, tropical nights)
          01_processed/masks.nc          district fractions, domain mask,
                                         elevation and regime of every cell
          logs/01_qc_report.json
"""
import json
import sys
import zipfile
from pathlib import Path

import netCDF4
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

cfg = C.load_config()
log = C.get_logger("01_ingest_and_qc")
EOBS = C.path(cfg["paths"]["eobs_dir"])
OUT = C.path(cfg["paths"]["processed"])
OUT.mkdir(exist_ok=True)

Y0 = int(cfg["period"]["start"][:4])
Y1 = int(cfg["period"]["end"][:4])
N_DAYS = int((np.datetime64(cfg["period"]["end"]) - np.datetime64(cfg["period"]["start"])).astype(int)) + 1
DATES = np.datetime64(cfg["period"]["start"]) + np.arange(N_DAYS)
YEARS = DATES.astype("datetime64[Y]").astype(int) + 1970
MONTHS = DATES.astype("datetime64[M]").astype(int) % 12 + 1
MIDX = (YEARS - Y0) * 12 + (MONTHS - 1)            # month index of each day
N_MON = (Y1 - Y0 + 1) * 12


def open_var(v):
    ds = netCDF4.Dataset(EOBS / cfg["eobs"]["files"][v])
    var = ds["data"]
    var.set_auto_maskandscale(False)
    scale = float(getattr(var, "scale_factor", 1.0))
    offs = float(getattr(var, "add_offset", 0.0))
    t0 = int(ds["time"][0])
    if t0 != 0:
        raise ValueError(f"{v}: time does not start at 1950-01-01")
    return ds, var, scale, offs


def read_cells(v, cells_flat):
    """Daily physical values (float32) for selected cells, 1950-01-01..end."""
    ds, var, scale, offs = open_var(v)
    ny, nx = var.shape[1:]
    fv = getattr(var, "_FillValue", -9999)
    out = np.empty((N_DAYS, cells_flat.size), dtype=np.float32)
    for a in range(0, N_DAYS, 1500):
        b = min(N_DAYS, a + 1500)
        blk = var[a:b].reshape(b - a, ny * nx)[:, cells_flat]
        if blk.dtype.kind == "f":
            bad = ~(blk > -9990)
        else:
            bad = blk == fv
        vals = blk.astype(np.float32) * np.float32(scale) + np.float32(offs)
        vals[bad] = np.nan
        out[a:b] = vals
    ds.close()
    return out


def grid_coords():
    ds = netCDF4.Dataset(EOBS / cfg["eobs"]["files"]["rr"])
    lat = ds["latitude"][:].astype(float)
    lon = ds["longitude"][:].astype(float)
    ds.close()
    return lat, lon


def doy366(dates):
    """Day of year in a 366-day calendar (29 Feb = 60 in every year)."""
    y = dates.astype("datetime64[Y]")
    d = (dates - y).astype(int) + 1
    yy = y.astype(int) + 1970
    leap = ((yy % 4 == 0) & (yy % 100 != 0)) | (yy % 400 == 0)
    return np.where(~leap & (d >= 60), d + 1, d)


def monthly_sum(x, nvalid_ok=None):
    bounds = np.flatnonzero(np.r_[True, np.diff(MIDX) != 0])
    return np.add.reduceat(x, bounds, axis=0)


def daily_heat_counts(T, pct, window, min_run):
    """Exceedance counts of calendar-day percentiles and heatwave days."""
    D = doy366(DATES)
    thr = np.full((367, T.shape[1]), np.nan, dtype=np.float32)
    for d in range(1, 367):
        dist = np.minimum(np.abs(D - d), 366 - np.abs(D - d))
        sel = dist <= window // 2
        thr[d] = np.nanpercentile(T[sel], pct, axis=0)
    W = T > thr[D]                              # NaN compares False
    exc = monthly_sum(W.astype(np.int16))
    # heatwave days: members of runs of >= min_run consecutive exceedance days
    hw = np.zeros_like(W)
    for c0 in range(0, W.shape[1], 1000):
        w = W[:, c0:c0 + 1000]
        prev = np.vstack([np.zeros((1, w.shape[1]), bool), w[:-1]])
        start = w & ~prev
        rid = np.cumsum(start, axis=0, dtype=np.int32)
        nrun = rid[-1].astype(np.int64)
        off = np.concatenate([[0], np.cumsum(nrun)[:-1]])
        ids = (rid + off[None, :])
        lengths = np.bincount(ids[w], minlength=int(nrun.sum()) + 1)
        hwb = np.zeros_like(w)
        hwb[w] = lengths[ids[w]] >= min_run
        hw[:, c0:c0 + 1000] = hwb
    hwd = monthly_sum(hw.astype(np.int16))
    return exc, hwd, thr


def data_coverage(ny, nx):
    """Fraction of days with a value, per cell, for rr, tx and tn."""
    cov = {}
    for v in ("rr", "tx", "tn"):
        ds, var, _, _ = open_var(v)
        cnt = np.zeros(ny * nx, dtype=np.int64)
        for a in range(0, N_DAYS, 2000):
            b = min(N_DAYS, a + 2000)
            blk = var[a:b].reshape(b - a, ny * nx)
            cnt += ((blk > -9990) if blk.dtype.kind == "f" else (blk != -9999)).sum(axis=0)
        ds.close()
        cov[v] = cnt / N_DAYS
    return cov


def stage_monthly():
    lat, lon = grid_coords()
    ny, nx = lat.size, lon.size
    cov = data_coverage(ny, nx)
    any_data = np.maximum.reduce([cov[v] for v in cov]) > 0
    thr = cfg["qc"]["min_valid_daily_fraction"]
    ok = (cov["rr"] >= thr) & (cov["tx"] >= thr) & (cov["tn"] >= thr)
    cells = np.flatnonzero(ok)
    log.info("cells with data %d, passing coverage %d", any_data.sum(), ok.sum())

    ndays_m = monthly_sum(np.ones(N_DAYS, dtype=np.int32))
    res = {}
    nvalid = {}
    for v in ("rr", "tx", "tn"):
        x = read_cells(v, cells)
        valid = np.isfinite(x)
        nv = monthly_sum(valid.astype(np.int32))
        s = monthly_sum(np.where(valid, x, 0.0).astype(np.float64))
        with np.errstate(invalid="ignore", divide="ignore"):
            if v == "rr":
                m = s * (ndays_m[:, None] / nv)
            else:
                m = s / nv
        miss = ndays_m[:, None] - nv
        m[miss > cfg["qc"]["max_missing_days_per_month"]] = np.nan
        res[v] = m.astype(np.float32)
        nvalid[v] = nv
        if v in ("tx", "tn"):
            exc, hwd, _ = daily_heat_counts(
                x, cfg["compound"]["heat_daily_percentile"],
                cfg["compound"]["heat_window_days"],
                cfg["compound"]["heatwave_min_days"])
            res[f"{v}90p"] = exc.astype(np.float32)
            if v == "tx":
                res["hwd"] = hwd.astype(np.float32)
            else:
                res["tr20"] = monthly_sum((x >= cfg["compound"]["tropical_night_c"]).astype(np.int16)).astype(np.float32)
                res["hwn"] = hwd.astype(np.float32)
        del x, valid
        log.info("monthly %s done", v)
    empty_month = np.zeros(cells.size, bool)
    for v in ("rr", "tx", "tn"):
        empty_month |= (nvalid[v] == 0).any(axis=0)
    incomplete = np.zeros(cells.size, bool)
    for v in ("rr", "tx", "tn"):
        incomplete |= ~np.isfinite(res[v]).all(axis=0)
    keep = ~empty_month & ~incomplete
    log.info("cells removed for empty or incomplete months: %d", (~keep).sum())

    # write
    path = OUT / "monthly_eobs.nc"
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("time", N_MON)
        ds.createDimension("latitude", ny)
        ds.createDimension("longitude", nx)
        t = ds.createVariable("time", "i4", ("time",))
        t.units = f"months since {Y0}-01-01"
        t[:] = np.arange(N_MON)
        la = ds.createVariable("latitude", "f8", ("latitude",))
        la[:] = lat
        lo = ds.createVariable("longitude", "f8", ("longitude",))
        lo[:] = lon
        meta = {"rr": ("pr", "mm month-1", "monthly precipitation"),
                "tx": ("tx", "degC", "monthly mean daily maximum temperature"),
                "tn": ("tn", "degC", "monthly mean daily minimum temperature"),
                "tx90p": ("tx90p", "days", "days with Tmax above the calendar-day 90th percentile (5-day window, 1950-2025)"),
                "tn90p": ("tn90p", "days", "days with Tmin above the calendar-day 90th percentile (5-day window, 1950-2025)"),
                "hwd": ("hwd", "days", "days in runs of >=3 days with Tmax above the calendar-day 90th percentile"),
                "hwn": ("hwn", "days", "days in runs of >=3 days with Tmin above the calendar-day 90th percentile"),
                "tr20": ("tr20", "days", "tropical nights (Tmin >= 20 degC)")}
        for k, (name, units, ln) in meta.items():
            v = ds.createVariable(name, "f4", ("time", "latitude", "longitude"), zlib=True,
                                  complevel=2, fill_value=np.float32(np.nan))
            full = np.full((N_MON, ny * nx), np.nan, dtype=np.float32)
            full[:, cells[keep]] = res[k][:, keep]
            v[:] = full.reshape(N_MON, ny, nx)
            v.units = units
            v.long_name = ln
        q = ds.createVariable("qc_ok", "i1", ("latitude", "longitude"))
        qok = np.zeros(ny * nx, np.int8)
        qok[cells[keep]] = 1
        q[:] = qok.reshape(ny, nx)
        h = ds.createVariable("has_data", "i1", ("latitude", "longitude"))
        h[:] = any_data.reshape(ny, nx).astype(np.int8)
        h.long_name = "1 = E-OBS reports values in this cell (land in the E-OBS land-sea mask)"
        ds.source = "E-OBS v34.0e ensemble mean (Cornes et al., 2018), Iberian subset"
    report = {"n_days": int(N_DAYS), "n_months": int(N_MON),
              "cells_with_data": int(any_data.sum()),
              "cells_pass_coverage": int(ok.sum()),
              "cells_removed_empty_or_incomplete_month": int((~keep).sum()),
              "cells_retained": int(keep.sum()),
              "coverage_min_retained": {v: float(cov[v][cells[keep]].min()) for v in cov}}
    return report


# --------------------------------------------------------------------------
# masks
# --------------------------------------------------------------------------
def load_districts():
    import geopandas as gpd
    z = C.path(cfg["paths"]["boundaries_zip"])
    if not z.exists():
        raise FileNotFoundError(f"MITECO boundaries missing: {z}")
    gdf = gpd.read_file(f"zip://{z}")
    return gdf


def find_code_column(gdf):
    for c in gdf.columns:
        if c.lower() in ("coddemarc", "cod_demar", "codigo", "code", "cod_dh", "euribercd", "cod_ddhh", "rbd_code"):
            return c
    for c in gdf.columns:
        if c != "geometry" and gdf[c].astype(str).str.match(r"^ES\d{3}$").all():
            return c
    raise KeyError(f"no district code column in {list(gdf.columns)}")


def find_name_column(gdf):
    for c in gdf.columns:
        if c.lower() in ("nombre", "nom_demar", "name", "nom_dh", "nom_ddhh"):
            return c
    return None


def load_coastal_waters(crs):
    """MITECO surface water bodies, PHC 2022-2027 (masas-agua-supp2022-27):
    the coastal water bodies only (TipoZonEsp = coastalWaterBody, identical to
    Categoria = 'Costera'). Transitional waters (estuaries) and lakes stay part
    of the land territory, as in MITECO's AreaRBDExc (district area excluding
    coastal waters). Returns (GeoSeries in `crs`, description) or (None, reason)."""
    import geopandas as gpd
    zp = C.path(cfg["paths"]["water_bodies_zip"])
    if not zp.exists():
        return None, {"status": f"missing {zp.name}"}
    with zipfile.ZipFile(zp) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".shp")]
    for n in sorted(names):
        g = gpd.read_file(f"zip://{zp}!{n}")
        if "TipoZonEsp" in g.columns:
            m = g["TipoZonEsp"].astype(str).str.strip() == "coastalWaterBody"
            rule = "TipoZonEsp == 'coastalWaterBody'"
        elif "Categoria" in g.columns:
            m = g["Categoria"].astype(str).str.strip().str.lower() == "costera"
            rule = "Categoria == 'Costera'"
        else:
            continue
        if not m.any():
            continue
        cw = g[m].copy()
        attr = (cw.groupby("CodDemarc")["Area"].sum().round(3).to_dict()
                if {"CodDemarc", "Area"} <= set(cw.columns) else {})
        info = {"status": "ok", "source": zp.name, "layer": n, "rule": rule, "features": int(m.sum()),
                "source_crs": str(g.crs), "attribute_area_km2_by_district": attr}
        return cw.to_crs(crs).geometry, info
    return None, {"status": "no coastal water bodies found", "layers": names}


def polygonal(g):
    """Polygonal part of an overlay result as one (Multi)Polygon."""
    import shapely
    from shapely.geometry import MultiPolygon
    parts = [q for q in shapely.get_parts(g) if q.geom_type in ("Polygon", "MultiPolygon")]
    polys = []
    for q in parts:
        polys.extend(list(q.geoms) if q.geom_type == "MultiPolygon" else [q])
    return MultiPolygon(polys) if polys else MultiPolygon()


def cell_fractions(geoms, cg, cell_area):
    """Fraction of every grid cell covered by each geometry (equal-area CRS)."""
    frac = np.zeros((len(geoms), len(cg)), dtype=np.float64)
    tree = cg.sindex
    for k, geom in enumerate(geoms):
        if geom is None or geom.is_empty:
            continue
        idx = tree.query(geom, predicate="intersects")
        inter = cg.iloc[idx].intersection(geom).area.values / 1e6
        frac[k, idx] = inter / cell_area[idx]
    return np.clip(frac, 0, 1)


def stage_masks():
    import geopandas as gpd
    import shapely
    from shapely.geometry import box

    lat, lon = grid_coords()
    ny, nx = lat.size, lon.size
    with netCDF4.Dataset(OUT / "monthly_eobs.nc") as ds:
        qc_ok = ds["qc_ok"][:].astype(bool)
        has_data = ds["has_data"][:].astype(bool) if "has_data" in ds.variables else None
    if has_data is None:                       # monthly file from an older run
        cov = data_coverage(ny, nx)
        has_data = (np.maximum.reduce([cov[v] for v in cov]) > 0).reshape(ny, nx)
    gdf = load_districts()
    code_col = find_code_column(gdf)
    name_col = find_name_column(gdf)
    gdf = gdf.rename(columns={code_col: "code"})
    gdf["name"] = gdf[name_col] if name_col else gdf["code"]
    gdf = gdf.dissolve(by="code", as_index=False, aggfunc="first")
    crs_ea = cfg["domain"]["equal_area_crs"]
    gea = gdf.to_crs(crs_ea)
    gea["area_km2"] = gea.geometry.area / 1e6
    excl = set(cfg["domain"]["exclude_districts"])
    main = gea[~gea["code"].isin(excl)].reset_index(drop=True)
    # land polygons: district minus the MITECO coastal water bodies
    cw, cw_info = load_coastal_waters(crs_ea)
    if cw is not None:
        cw_union = shapely.union_all(shapely.make_valid(cw.values))
        water = [polygonal(shapely.intersection(shapely.make_valid(g), cw_union)) for g in main.geometry]
        land = [polygonal(shapely.difference(shapely.make_valid(g), cw_union)) for g in main.geometry]
    else:
        water = [None] * len(main)
        land = list(main.geometry)
    # cell polygons
    half = 0.05
    cells = [box(lon[j] - half, lat[i] - half, lon[j] + half, lat[i] + half) for i in range(ny) for j in range(nx)]
    cg = gpd.GeoSeries(cells, crs="EPSG:4326").to_crs(crs_ea)
    cell_area = cg.area.values / 1e6
    frac_tot = cell_fractions(list(main.geometry), cg, cell_area)
    frac = cell_fractions(land, cg, cell_area) if cw is not None else frac_tot
    valid = qc_ok.reshape(-1)
    hd = has_data.reshape(-1)
    A = cell_area[None, :]
    # earlier check: district polygon (with coastal waters) inside valid cells vs AreaRBDExc
    geom_area = (frac_tot * A).sum(axis=1)
    grid_area = (frac_tot * A * valid[None, :]).sum(axis=1)
    poly_area = main["area_km2"].values
    off_total = main["AreaRBD"].astype(float).values if "AreaRBD" in main else poly_area
    off_land = main["AreaRBDExc"].astype(float).values if "AreaRBDExc" in main else poly_area
    rel_geom = geom_area / off_total - 1
    rel = grid_area / off_land - 1
    # weights are the land area of each district in each cell (never rescaled)
    dom_frac = frac.sum(axis=0)
    domain = (dom_frac > 0) & valid
    dominant = np.where(dom_frac > 0, np.argmax(frac, axis=0), -1)
    # elevation
    with netCDF4.Dataset(C.path(cfg["paths"]["eobs_elev"])) as e:
        vname = [k for k in e.variables if e[k].ndim == 2][0]
        elat = e["latitude"][:]
        elon = e["longitude"][:]
        iy = int(np.argmin(np.abs(elat - lat[0])))
        ix = int(np.argmin(np.abs(elon - lon[0])))
        elev = np.asarray(e[vname][iy:iy + ny, ix:ix + nx], dtype=float)
        if not np.allclose(elat[iy:iy + ny], lat, atol=1e-4):
            raise ValueError("elevation grid mismatch")
    elev = np.where(elev < -1000, np.nan, elev)
    bands = cfg["domain"]["elevation_bands_m"]
    eband = np.digitize(elev, bands).reshape(-1)        # 0 <500, 1 500-1000, 2 >1000
    regimes = cfg["domain"]["regimes"]
    code_to_reg = {c: r for r, cs in regimes.items() for c in cs}
    reg_names = list(regimes)
    reg_idx = np.full(ny * nx, -1)
    for k, c in enumerate(main["code"]):
        if c in code_to_reg:
            reg_idx[dominant == k] = reg_names.index(code_to_reg[c])
    with netCDF4.Dataset(OUT / "masks.nc", "w") as ds:
        ds.createDimension("district", len(main))
        ds.createDimension("latitude", ny)
        ds.createDimension("longitude", nx)
        ds.createVariable("latitude", "f8", ("latitude",))[:] = lat
        ds.createVariable("longitude", "f8", ("longitude",))[:] = lon
        f = ds.createVariable("district_fraction", "f4", ("district", "latitude", "longitude"), zlib=True)
        f[:] = frac.reshape(len(main), ny, nx)
        f.long_name = ("fraction of the cell covered by district land (district polygon minus MITECO coastal "
                       "water bodies)" if cw is not None else "fraction of the cell covered by the district polygon")
        ft = ds.createVariable("district_fraction_incl_coastal_waters", "f4", ("district", "latitude", "longitude"),
                               zlib=True)
        ft[:] = frac_tot.reshape(len(main), ny, nx)
        ds.createVariable("cell_area_km2", "f8", ("latitude", "longitude"))[:] = cell_area.reshape(ny, nx)
        ds.createVariable("domain", "i1", ("latitude", "longitude"))[:] = domain.reshape(ny, nx).astype(np.int8)
        ds.createVariable("dominant_district", "i2", ("latitude", "longitude"))[:] = dominant.reshape(ny, nx)
        ds.createVariable("elevation", "f4", ("latitude", "longitude"))[:] = elev
        ds.createVariable("elevation_band", "i1", ("latitude", "longitude"))[:] = eband.reshape(ny, nx)
        ds.createVariable("regime", "i1", ("latitude", "longitude"))[:] = reg_idx.reshape(ny, nx)
        ds.district_codes = ",".join(main["code"])
        ds.district_names = "|".join(main["name"].astype(str))
        ds.regime_names = ",".join(reg_names)
        ds.elevation_bands = "<500 m, 500-1000 m, >1000 m"
        ds.weights = "district_fraction x cell_area_km2 = land area of the district in the cell (not rescaled)"
    dist = []
    for k, (c, n) in enumerate(zip(main["code"], main["name"])):
        rec = {"code": c, "name": str(n), "polygon_area_km2": float(poly_area[k]),
               "official_total_km2": float(off_total[k]), "official_land_km2": float(off_land[k]),
               "grid_all_cells_km2": float(geom_area[k]), "rel_diff_geometry": float(rel_geom[k]),
               "grid_valid_cells_km2": float(grid_area[k]), "rel_diff_land": float(rel[k]),
               "grid_eobs_sea_cells_km2": float((frac_tot[k] * cell_area)[~hd].sum()),
               "grid_qcfail_cells_km2": float((frac_tot[k] * cell_area)[hd & ~valid].sum()),
               "n_cells_dominant": int((dominant == k).sum()), "regime": code_to_reg.get(c)}
        if cw is not None:
            la = float(land[k].area / 1e6)
            fl = frac[k] * cell_area
            rec.update({
                "coastal_water_km2": float(water[k].area / 1e6), "land_polygon_km2": la,
                "rel_diff_land_polygon": la / float(off_land[k]) - 1,
                "land_all_cells_km2": float(fl.sum()),
                "land_valid_cells_km2": float(fl[valid].sum()),
                "land_coverage_valid": float(fl[valid].sum() / la),
                "land_nodata_cells_km2": float(fl[~hd].sum()),
                "land_qcfail_cells_km2": float(fl[hd & ~valid].sum()),
                "water_valid_cells_km2": float(((frac_tot[k] - frac[k]) * cell_area)[valid].sum())})
        dist.append(rec)
    gea[["code", "name", "area_km2", "geometry"]].to_file(OUT / "districts_all.gpkg", driver="GPKG")
    out = main[["code", "name", "area_km2"]].copy()
    tot = gpd.GeoDataFrame(out, geometry=main.geometry.values, crs=crs_ea)
    tot.to_crs("EPSG:4326").to_file(OUT / "districts_mainland_incl_coastal_waters.gpkg", driver="GPKG")
    lnd = gpd.GeoDataFrame(out.assign(area_km2=[g.area / 1e6 for g in land]), geometry=land, crs=crs_ea)
    lnd.to_crs("EPSG:4326").to_file(OUT / "districts_mainland.gpkg", driver="GPKG")
    return {"districts": dist, "domain_cells": int(domain.sum()),
            "domain_cells_with_coastal_water_polygons": int(((frac_tot.sum(axis=0) > 0) & valid).sum()),
            "coastal_waters": cw_info, "excluded_districts": sorted(excl),
            "all_district_codes": list(gea["code"])}


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    rep_path = C.path("logs/01_qc_report.json")
    rep = json.loads(rep_path.read_text()) if rep_path.exists() else {}
    if stage in ("all", "monthly"):
        rep["monthly"] = stage_monthly()
    if stage in ("all", "masks"):
        rep["masks"] = stage_masks()
    C.save_json(rep, rep_path)
    log.info("done")
