#!/usr/bin/env python3
"""Step 03: compound dry-hot event classes, severity and regional series.

Classes (per cell and year, warm season April-September unless stated):
  CDH-SPI   months with SPI-3 <= -1 and monthly mean Tmax > T80
  CDH-SPEI  months with SPEI-3 <= -1 and Tmax > T80
  Pre-CDH   SPI-6 (or SPEI-6) at April <= -0.84 followed by JJA mean Tmax
            > T80(JJA) or JJA TX90p > its 80th percentile (binary per year)
  CDH-Tmin  months with SPEI-3 <= -1 and monthly mean Tmin > T80(Tmin)
Severity  S = max(0, -D - d0) * max(0, (T - T_thr)/sigma_T), summed per year.
Cell-months in which SPI-3 cannot reach -1 because >= 15.9% of the
calibration 3-month totals are zero are not evaluable and are excluded from
every concurrent class, so SPI- and SPEI-based counts cover the same months.

Outputs: 01_processed/compound_annual.nc   (index, year, lat, lon)
         01_processed/compound_monthly_flags.npz (event flags for step 05)
         03_outputs/tables/regional_annual_series.csv
         logs/03_compound_report.json
"""
import sys
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

cfg = C.load_config()
log = C.get_logger("03_compound_metrics")
PROC = C.path(cfg["paths"]["processed"])
TAB = C.path(cfg["paths"]["tables"])
TAB.mkdir(parents=True, exist_ok=True)
Y0 = int(cfg["period"]["start"][:4])
Y1 = int(cfg["period"]["end"][:4])
YEARS, MONTHS = C.month_index(Y0, Y1)
IY0 = int(cfg["period"]["index_start_year"])
AYEARS = np.arange(IY0, Y1 + 1)
CC = cfg["compound"]


def load():
    with netCDF4.Dataset(PROC / "monthly_eobs.nc") as ds:
        qc = ds["qc_ok"][:].astype(bool).reshape(-1)
        lat = ds["latitude"][:]
        lon = ds["longitude"][:]
        cells = np.flatnonzero(qc)
        nt = ds.dimensions["time"].size
        mon = {k: np.asarray(ds[k][:].reshape(nt, -1)[:, cells], dtype=np.float64)
               for k in ("pr", "tx", "tn", "tx90p", "tn90p", "hwd", "hwn", "tr20")}
    with netCDF4.Dataset(PROC / "indices.nc") as ds:
        idx = {k: np.asarray(ds[k][:].reshape(nt, -1)[:, cells], dtype=np.float64)
               for k in ds.variables if k.startswith(("spi", "spei"))}
    return lat, lon, cells, mon, idx


def calendar_stats(x, q):
    thr = np.full((12, x.shape[1]), np.nan)
    sd = np.full((12, x.shape[1]), np.nan)
    for m in range(1, 13):
        xm = x[MONTHS == m]
        thr[m - 1] = np.nanpercentile(xm, q, axis=0)
        sd[m - 1] = np.nanstd(xm, axis=0, ddof=1)
    return thr, sd


def zero_fraction_3m(P):
    acc = C.rolling_sum(P, 3)
    q = np.full((12, P.shape[1]), np.nan)
    for m in range(1, 13):
        xm = acc[MONTHS == m]
        q[m - 1] = (xm == 0).sum(axis=0) / np.isfinite(xm).sum(axis=0)
    return q


def annual_from_monthly(flag, months_sel):
    """Sum a monthly (t, cells) array over the selected calendar months of
    each year, for years IY0..Y1."""
    out = np.zeros((AYEARS.size, flag.shape[1]))
    for i, y in enumerate(AYEARS):
        sel = (YEARS == y) & np.isin(MONTHS, months_sel)
        out[i] = np.nansum(flag[sel], axis=0)
    return out


def concurrent(D, T, Tthr, Tsd, dthr, evaluable, months_sel, d0=1.0):
    thr_t = Tthr[MONTHS - 1]
    sd_t = Tsd[MONTHS - 1]
    ev = evaluable[MONTHS - 1]
    hot = T > thr_t
    dry = D <= dthr
    comp = hot & dry & ev
    sev = np.where(comp, np.maximum(0, -D - d0) * np.maximum(0, (T - thr_t) / sd_t), 0.0)
    return comp, sev, hot & ev, dry & ev


def percentile_drought(D, q):
    out = np.zeros_like(D, dtype=bool)
    for m in range(1, 13):
        sel = MONTHS == m
        thr = np.nanpercentile(D[sel], q, axis=0)
        out[sel] = D[sel] <= thr[None, :]
    return out


def main():
    lat, lon, cells, mon, idx = load()
    P, TX, TN = mon["pr"], mon["tx"], mon["tn"]
    tq, tqs = CC["t_percentile"], CC["t_percentile_strict"]
    TX80, TXsd = calendar_stats(TX, tq)
    TX90, _ = calendar_stats(TX, tqs)
    TN80, TNsd = calendar_stats(TN, tq)
    q3 = zero_fraction_3m(P)
    evaluable = ~(q3 >= 0.159)                         # (12, cells)
    warm = CC["warm_season"]
    d0 = CC["severity_d0"]
    dthr = CC["drought_threshold"]
    res, monthly = {}, {}

    def put(name, comp, sev=None, months_sel=warm):
        res[name] = annual_from_monthly(comp.astype(float), months_sel)
        if sev is not None:
            res[name + "_sev"] = annual_from_monthly(sev, months_sel)

    # main classes
    c_spi, s_spi, hot, dry_spi = concurrent(idx["spi3"], TX, TX80, TXsd, dthr, evaluable, warm, d0)
    c_spei, s_spei, _, dry_spei = concurrent(idx["spei3"], TX, TX80, TXsd, dthr, evaluable, warm, d0)
    put("cdh_spi", c_spi, s_spi)
    put("cdh_spei", c_spei, s_spei)
    put("hot_months", hot)
    put("dry_months_spi", dry_spi)
    put("dry_months_spei", dry_spei)
    monthly["cdh_spi"] = c_spi
    monthly["cdh_spei"] = c_spei
    # nocturnal class
    c_tn, s_tn, hot_tn, _ = concurrent(idx["spei3"], TN, TN80, TNsd, dthr, evaluable, warm, d0)
    put("cdh_tmin", c_tn, s_tn)
    put("hot_months_tmin", hot_tn)
    res["tr20_in_cdh_tmin"] = annual_from_monthly(np.where(c_tn, mon["tr20"], 0.0), warm)
    tr_clim = np.vstack([np.nanmean(mon["tr20"][MONTHS == m], axis=0) for m in range(1, 13)])
    res["tr20_anom_in_dry"] = annual_from_monthly(
        np.where(dry_spei, mon["tr20"] - tr_clim[MONTHS - 1], 0.0), warm)
    res["tr20_warm"] = annual_from_monthly(mon["tr20"], warm)
    # daily heat inside drought months (SPEI-3 <= -1)
    for k in ("tx90p", "tn90p", "hwd", "hwn"):
        res[f"{k}_in_drought"] = annual_from_monthly(np.where(dry_spei, mon[k], 0.0), warm)
        res[f"{k}_warm"] = annual_from_monthly(mon[k], warm)
    # PET sensitivity (Droogers-Allen)
    c_da, s_da, _, _ = concurrent(idx["spei3_da"], TX, TX80, TXsd, dthr, evaluable, warm, d0)
    put("cdh_spei_da", c_da, s_da)
    # threshold sensitivity
    for nm, D in (("spi", idx["spi3"]), ("spei", idx["spei3"])):
        c, s, _, _ = concurrent(D, TX, TX90, TXsd, CC["drought_threshold_strict"], evaluable, warm, d0)
        put(f"cdh_{nm}_strict", c)
        drp = percentile_drought(D, CC["drought_percentile"])
        c2 = (TX > TX80[MONTHS - 1]) & drp & evaluable[MONTHS - 1]
        put(f"cdh_{nm}_p20", c2)
    # season sensitivity
    for sname, months_sel in CC["season_sensitivity"].items():
        put(f"cdh_spi_{sname}", c_spi, None, months_sel)
        put(f"cdh_spei_{sname}", c_spei, None, months_sel)
    # preconditioned class
    pm = CC["precond_month"]
    summer = CC["summer"]
    jja_tx = np.vstack([np.nanmean(TX[(YEARS == y) & np.isin(MONTHS, summer)], axis=0) for y in AYEARS])
    jja_x90 = np.vstack([np.nansum(mon["tx90p"][(YEARS == y) & np.isin(MONTHS, summer)], axis=0) for y in AYEARS])
    jja_tn = np.vstack([np.nanmean(TN[(YEARS == y) & np.isin(MONTHS, summer)], axis=0) for y in AYEARS])
    hot_summer = (jja_tx > np.nanpercentile(jja_tx, tq, axis=0)) | (jja_x90 > np.nanpercentile(jja_x90, tq, axis=0))
    hot_summer_tn = jja_tn > np.nanpercentile(jja_tn, tq, axis=0)
    for scale in (6, 7):
        for nm in ("spi", "spei"):
            Dapr = np.vstack([idx[f"{nm}{scale}"][(YEARS == y) & (MONTHS == pm)][0] for y in AYEARS])
            pre = Dapr <= CC["precond_threshold"]
            res[f"pre_cdh_{nm}{scale}"] = (pre & hot_summer).astype(float)
            res[f"pre_cdh_{nm}{scale}_tmin"] = (pre & hot_summer_tn).astype(float)
            res[f"precond_dry_{nm}{scale}"] = pre.astype(float)
    res["hot_summer"] = hot_summer.astype(float)
    res["jja_tx"] = jja_tx
    res["jja_tn"] = jja_tn
    # warm-season means of the drivers
    for k, arr in (("tx", TX), ("tn", TN), ("pr", P)):
        f = np.vstack([np.nanmean(arr[(YEARS == y) & np.isin(MONTHS, warm)], axis=0) for y in AYEARS])
        res[f"{k}_warm_mean"] = f
    res["dtr_warm_mean"] = res["tx_warm_mean"] - res["tn_warm_mean"]

    # ---------------- write cell series
    ny, nx = lat.size, lon.size
    with netCDF4.Dataset(PROC / "compound_annual.nc", "w") as ds:
        ds.createDimension("year", AYEARS.size)
        ds.createDimension("latitude", ny)
        ds.createDimension("longitude", nx)
        ds.createVariable("year", "i4", ("year",))[:] = AYEARS
        ds.createVariable("latitude", "f8", ("latitude",))[:] = lat
        ds.createVariable("longitude", "f8", ("longitude",))[:] = lon
        for k, arr in res.items():
            v = ds.createVariable(k, "f4", ("year", "latitude", "longitude"), zlib=True,
                                  complevel=2, fill_value=np.float32(np.nan))
            full = np.full((AYEARS.size, ny * nx), np.nan, dtype=np.float32)
            full[:, cells] = arr
            v[:] = full.reshape(AYEARS.size, ny, nx)
        ev = ds.createVariable("evaluable_aug", "i1", ("latitude", "longitude"))
        full = np.ones(ny * nx, np.int8)
        full[cells] = evaluable[7].astype(np.int8)
        ev[:] = full.reshape(ny, nx)
    np.savez_compressed(PROC / "compound_monthly_flags.npz", cells=cells,
                        TX80=TX80, TXsd=TXsd, TN80=TN80, evaluable=evaluable)

    # ---------------- regional aggregation
    regions = region_weights(cells)
    rows = []
    for rname, w in regions.items():
        ws = w.sum()
        for k, arr in res.items():
            vals = (arr * w[None, :]).sum(axis=1) / ws
            for y, v in zip(AYEARS, vals):
                rows.append((rname, k, int(y), float(v)))
    df = pd.DataFrame(rows, columns=["region", "index", "year", "value"])
    df.to_csv(TAB / "regional_annual_series.csv", index=False)

    with netCDF4.Dataset(PROC / "masks.nc") as m:
        dom = m["domain"][:].astype(bool).reshape(-1)[cells]
    in_dom_ev = evaluable[:, dom]
    rep = {"n_cells_qc": int(cells.size), "n_cells_domain": int(dom.sum()),
           "non_evaluable_cellmonths_domain_warm": int((~in_dom_ev[[m - 1 for m in warm]]).sum()),
           "warm_cellmonths_domain": int(dom.sum() * len(warm)),
           "non_evaluable_by_month_domain": {int(m): int((~in_dom_ev[m - 1]).sum()) for m in warm},
           "remaining_P25_zero_in_evaluable_spi3": int(((q3[:, dom] >= 0.25) & in_dom_ev).sum()),
           "regions": list(regions)}
    C.save_json(rep, C.path("logs/03_compound_report.json"))
    log.info("compound metrics written: %d indices, %d regions", len(res), len(regions))


def region_weights(cells):
    """Area weights (km2 of each cell that belongs to the region) for every
    aggregation unit: districts, regimes, elevation bands and the domain."""
    with netCDF4.Dataset(PROC / "masks.nc") as m:
        frac = m["district_fraction"][:].reshape(m.dimensions["district"].size, -1)[:, cells]
        area = m["cell_area_km2"][:].reshape(-1)[cells]
        dom = m["domain"][:].astype(bool).reshape(-1)[cells]
        band = m["elevation_band"][:].reshape(-1)[cells]
        codes = m.district_codes.split(",")
    frac = np.where(dom[None, :], frac, 0.0)
    w = {}
    w["Spain_mainland"] = frac.sum(axis=0) * area
    for k, c in enumerate(codes):
        w[c] = frac[k] * area
    for rname, cs in cfg["domain"]["regimes"].items():
        idx = [codes.index(c) for c in cs if c in codes]
        w[f"regime_{rname}"] = frac[idx].sum(axis=0) * area
    for b, lab in enumerate(("elev_lt500", "elev_500_1000", "elev_gt1000")):
        w[lab] = frac.sum(axis=0) * area * (band == b)
    return {k: np.asarray(v, dtype=float) for k, v in w.items()}


if __name__ == "__main__":
    main()
