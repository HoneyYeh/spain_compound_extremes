#!/usr/bin/env python3
"""Step 06: multi-product observational validation and E-OBS uncertainty.

Benchmarks are regridded to the E-OBS 0.1 deg grid and aggregated monthly:
  ROCIO_IBEB (AEMET, 0.05 deg rotated grid; P v2, Tmax/Tmin v1; 1951-2022):
      mean of the ROCIO cells whose centres fall in each E-OBS cell.
  Iberia01 (0.1 deg, offset by half a cell; 1971-2015): mean of the four
      Iberia01 cells around each E-OBS centre.
  ECA&D non-blended Spanish stations (when present in 00_raw/stations).
For every benchmark the indices are recomputed for both products over the
common period, so distributions are fitted on identical years. Metrics:
r, anomaly r (lags -1, 0, +1), bias, RMSE, KGE; POD/FAR/HSS for dry, hot and
compound months; trend sign agreement and spatial slope correlation.
E-OBS ensemble spread: yearly mean spread over the domain and a Monte Carlo
propagation of the spread into district compound-month trends.
"""
import glob
import io
import json
import gzip
import sys
import tarfile
import warnings
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
cfg = C.load_config()
log = C.get_logger("06_obs_validation")
PROC = C.path(cfg["paths"]["processed"])
VAL = C.path(cfg["paths"]["validation"])
VAL.mkdir(exist_ok=True)
TAB = C.path(cfg["paths"]["tables"])
Y0 = int(cfg["period"]["start"][:4])
Y1 = int(cfg["period"]["end"][:4])
CC = cfg["compound"]
WARM = CC["warm_season"]
RNG = np.random.default_rng(cfg["project"]["seed"])


def grid():
    with netCDF4.Dataset(PROC / "masks.nc") as m:
        lat = m["latitude"][:]
        lon = m["longitude"][:]
        dom = m["domain"][:].astype(bool)
        frac = m["district_fraction"][:]
        area = m["cell_area_km2"][:]
        codes = m.district_codes.split(",")
    return lat, lon, dom, frac, area, codes


# ----------------------------------------------------------------- benchmarks
def build_rocio(lat, lon):
    out = VAL / "rocio_monthly_eobsgrid.nc"
    if out.exists():
        return out
    ny, nx = lat.size, lon.size
    years = np.arange(1951, 2023)
    nm = years.size * 12
    fields = {"pr": np.full((nm, ny, nx), np.nan, np.float32),
              "tx": np.full((nm, ny, nx), np.nan, np.float32),
              "tn": np.full((nm, ny, nx), np.nan, np.float32)}
    spec = {"pr": ("v2_pcp", "precipitation"), "tx": ("v1_tmax", "maxtemp"), "tn": ("v1_tmin", "mintemp")}
    idx_map = None
    for key, (tag, vname) in spec.items():
        tars = sorted(glob.glob(str(C.path(cfg["paths"]["rocio_dir"]) / f"Serie_AEMET_{tag}_*_netcdf.tar.gz")))
        for tf in tars:
            with tarfile.open(tf) as t:
                for mem in sorted([m for m in t.getmembers() if m.name.endswith(".nc")], key=lambda m: m.name):
                    ds = netCDF4.Dataset("mem", memory=t.extractfile(mem).read())
                    if idx_map is None:
                        rl = np.asarray(ds["lat"][:], float)
                        ro = np.asarray(ds["lon"][:], float)
                        iy = np.rint((rl - lat[0]) / 0.1).astype(int)
                        ix = np.rint((ro - lon[0]) / 0.1).astype(int)
                        inside = (iy >= 0) & (iy < ny) & (ix >= 0) & (ix < nx)
                        idx_map = (iy, ix, inside)
                    iy, ix, inside = idx_map
                    yr = int(mem.name.split("sfcan")[1][:4])
                    x = np.asarray(ds[vname][:, 0], np.float32)
                    x[~(x > -9990)] = np.nan
                    ds.close()
                    dates = np.datetime64(f"{yr}-01-01") + np.arange(x.shape[0])
                    mon = dates.astype("datetime64[M]").astype(int) % 12
                    for m in range(12):
                        sel = mon == m
                        xm = x[sel]
                        if key == "pr":
                            agg = np.nansum(xm, axis=0) * (sel.sum() / np.maximum(np.isfinite(xm).sum(axis=0), 1))
                            agg[np.isfinite(xm).sum(axis=0) < sel.sum() - 3] = np.nan
                        else:
                            agg = np.nanmean(xm, axis=0)
                        ok = inside & np.isfinite(agg)
                        s = np.zeros((ny, nx))
                        c = np.zeros((ny, nx))
                        np.add.at(s, (iy[ok], ix[ok]), agg[ok])
                        np.add.at(c, (iy[ok], ix[ok]), 1)
                        with np.errstate(invalid="ignore"):
                            fld = np.where(c >= 2, s / c, np.nan)
                        fields[key][(yr - 1951) * 12 + m] = fld
            log.info("ROCIO %s %s done", key, Path(tf).name)
    write_monthly(out, fields, lat, lon, 1951, "ROCIO_IBEB (AEMET) regridded to E-OBS 0.1 deg")
    return out


def build_iberia01(lat, lon):
    out = VAL / "iberia01_monthly_eobsgrid.nc"
    if out.exists():
        return out
    d = C.path(cfg["paths"]["iberia01_dir"])
    ny, nx = lat.size, lon.size
    years = np.arange(1971, 2016)
    fields = {}
    for key, (fname, vname) in {"pr": ("pr", "pr"), "tx": ("tasmax", "tasmax"), "tn": ("tasmin", "tasmin")}.items():
        with netCDF4.Dataset(d / f"Iberia01_v1.0_DD_010reg_aa3d_{fname}.nc") as ds:
            ilat = ds["lat"][:]
            ilon = ds["lon"][:]
            t = ds["time"][:]
            dates = np.datetime64("1950-01-01") + t.astype(int)
            mon = dates.astype("datetime64[M]").astype(int)
            m0 = int(np.datetime64("1971-01").astype(int))
            var = ds[vname]
            arr = np.full((years.size * 12, ilat.size, ilon.size), np.nan, np.float32)
            for k in range(years.size * 12):
                sel = np.flatnonzero(mon == m0 + k)
                # netCDF4 masks missing_value (-9999); np.asarray would expose the
                # raw fill, so fill the mask with NaN explicitly.
                x = np.ma.filled(np.ma.asarray(var[sel[0]:sel[-1] + 1], dtype=np.float32), np.nan)
                x[(x <= -9990) | (np.abs(x) > 1e5)] = np.nan
                nval = np.isfinite(x).sum(axis=0)
                if key == "pr":
                    agg = np.nansum(x, axis=0) * (sel.size / np.maximum(nval, 1))
                else:
                    agg = np.nanmean(x, axis=0)
                agg[nval < sel.size - 3] = np.nan
                arr[k] = agg
        # four Iberia01 cells around each E-OBS centre
        fld = np.full((arr.shape[0], ny, nx), np.nan, np.float32)
        for i, la in enumerate(lat):
            a = np.flatnonzero(np.abs(ilat - (la - 0.05)) < 0.02)
            b = np.flatnonzero(np.abs(ilat - (la + 0.05)) < 0.02)
            if not a.size or not b.size:
                continue
            for j, lo in enumerate(lon):
                c = np.flatnonzero(np.abs(ilon - (lo - 0.05)) < 0.02)
                e = np.flatnonzero(np.abs(ilon - (lo + 0.05)) < 0.02)
                if not c.size or not e.size:
                    continue
                blk = arr[:, [a[0], b[0]]][:, :, [c[0], e[0]]].reshape(arr.shape[0], 4)
                n = np.isfinite(blk).sum(axis=1)
                fld[:, i, j] = np.where(n >= 2, np.nanmean(blk, axis=1), np.nan)
        fields[key] = fld
        log.info("Iberia01 %s done", key)
    write_monthly(out, fields, lat, lon, 1971, "Iberia01 v1.0 regridded to E-OBS 0.1 deg")
    return out


def write_monthly(path, fields, lat, lon, y0, note):
    nm = next(iter(fields.values())).shape[0]
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("time", nm)
        ds.createDimension("latitude", lat.size)
        ds.createDimension("longitude", lon.size)
        ds.createVariable("time", "i4", ("time",))[:] = np.arange(nm)
        ds["time"].units = f"months since {y0}-01-01"
        ds.createVariable("latitude", "f8", ("latitude",))[:] = lat
        ds.createVariable("longitude", "f8", ("longitude",))[:] = lon
        for k, v in fields.items():
            ds.createVariable(k, "f4", ("time", "latitude", "longitude"), zlib=True, complevel=2,
                              fill_value=np.float32(np.nan))[:] = v
        ds.note = note


def read_monthly(path, cells):
    with netCDF4.Dataset(path) as ds:
        nm = ds.dimensions["time"].size
        y0 = int(ds["time"].units.split("since ")[1][:4])
        out = {k: np.asarray(ds[k][:].reshape(nm, -1)[:, cells], float) for k in ("pr", "tx", "tn")}
    return out, y0


# ----------------------------------------------------------------- indices
def indices_for(P, TX, TN, years, months, lat_cells):
    nd = C.days_in_month(years, months)
    Ra = C.extraterrestrial_radiation_monthly(lat_cells, months)
    pet = C.pet_hargreaves(TX, TN, Ra, nd)
    calib = np.ones(len(years), bool)
    acc = C.rolling_sum(P, 3)
    spi, inf = C.standardized_index(acc, months, "spi", calib & np.isfinite(acc).all(axis=1))
    accd = C.rolling_sum(P - pet, 3)
    spei, _ = C.standardized_index(accd, months, "spei", calib & np.isfinite(accd).all(axis=1))
    q = inf["zero_fraction"]
    evaluable = ~(q >= 0.159)
    thr = np.vstack([np.nanpercentile(TX[months == m], CC["t_percentile"], axis=0) for m in range(1, 13)])
    hot = TX > thr[months - 1]
    ev = evaluable[months - 1]
    warm = np.isin(months, WARM)[:, None]
    flags = {"dry_spi": (spi <= -1) & ev & warm, "dry_spei": (spei <= -1) & ev & warm,
             "hot": hot & warm, "cdh_spi": (spi <= -1) & hot & ev & warm,
             "cdh_spei": (spei <= -1) & hot & ev & warm}
    return spi, spei, flags, ev & warm


def annual(arr, years, months, how="sum"):
    ys = np.unique(years)
    out = np.zeros((ys.size, arr.shape[1]))
    for i, y in enumerate(ys):
        sel = (years == y) & np.isin(months, WARM)
        out[i] = np.nansum(arr[sel], axis=0) if how == "sum" else np.nanmean(arr[sel], axis=0)
    return ys, out


def anomalies(x, months):
    a = x.copy()
    for m in range(1, 13):
        sel = months == m
        a[sel] = x[sel] - np.nanmean(x[sel], axis=0)
    return a


def _anom_corr(a, b, months):
    aa, bb = anomalies(a, months), anomalies(b, months)
    aa = aa - np.nanmean(aa, 0)
    bb = bb - np.nanmean(bb, 0)
    return np.nansum(aa * bb, 0) / np.sqrt(np.nansum(aa * aa, 0) * np.nansum(bb * bb, 0))


def screen_benchmark(name, B, E, by0, by1, cells, dom, arbiter_path, rmin=0.6):
    """Flag benchmark cells with gross defects: monthly anomaly correlation
    below `rmin` with E-OBS AND with an arbiter product (ROCIO_IBEB) over the
    common years. Cells without arbiter data are never flagged, so the screen
    cannot remove disagreement with E-OBS alone."""
    A, ay0 = read_monthly(arbiter_path, cells)
    a0 = (by0 - ay0) * 12
    na = A["pr"].shape[0]
    nb = B["pr"].shape[0]
    n = min(nb, na - a0)
    years, months = C.month_index(by0, by0 + n // 12 - 1)
    flag = np.zeros(cells.size, bool)
    bits = np.zeros(cells.size, int)
    rec = {"benchmark": name, "arbiter": "ROCIO_IBEB", "r_min": rmin, "period": f"{by0}-{by0 + n // 12 - 1}"}
    for j, k in enumerate(("pr", "tx", "tn")):
        b, e, a = B[k][:n], E[k][:n], A[k][a0:a0 + n]
        r_be = _anom_corr(b, e, months)
        r_ba = _anom_corr(b, a, months)
        avail = np.isfinite(a).sum(0) > 0.9 * n
        fk = avail & (r_be < rmin) & (r_ba < rmin)
        rec[f"{k}_flagged_cells"] = int(fk.sum())
        flag |= fk
        bits |= fk.astype(int) << j
    rec["any_flagged_cells"] = int(flag.sum())
    full = np.full(dom.size, np.nan)
    full[cells] = flag.astype(float)
    np.save(VAL / f"screen_map_{name}.npy", full.reshape(dom.shape))
    full = np.full(dom.size, np.nan)
    full[cells] = bits.astype(float)          # 1 = P, 2 = Tmax, 4 = Tmin (sums for several)
    np.save(VAL / f"screen_bits_{name}.npy", full.reshape(dom.shape))
    return flag, rec


def compare_grids(name, bench_path, lat, lon, dom, frac, area, codes, arbiter_path=None):
    cells = np.flatnonzero(dom.reshape(-1))
    B, by0 = read_monthly(bench_path, cells)
    nmb = B["pr"].shape[0]
    by1 = by0 + nmb // 12 - 1
    with netCDF4.Dataset(PROC / "monthly_eobs.nc") as ds:
        nt = ds.dimensions["time"].size
        i0 = (by0 - Y0) * 12
        E = {k: np.asarray(ds[k][:].reshape(nt, -1)[i0:i0 + nmb, cells], float) for k in ("pr", "tx", "tn")}
    ok = np.all([np.isfinite(B[k]).all(axis=0) for k in B], axis=0)
    screen = None
    if arbiter_path is not None:
        flag, screen = screen_benchmark(name, B, E, by0, by1, cells, dom, arbiter_path)
        ok &= ~flag
        log.info("%s: %d cells flagged as benchmark defects and excluded", name, int(flag.sum()))
    years, months = C.month_index(by0, by1)
    lat_cells = np.repeat(lat[:, None], lon.size, axis=1).reshape(-1)[cells]
    rows = []
    # continuous metrics (cell-wise, then medians)
    for k in ("pr", "tx", "tn"):
        e, b = E[k][:, ok], B[k][:, ok]
        kg, r = C.kge(e, b)
        ea, ba = anomalies(e, months), anomalies(b, months)
        ra = np.array([np.corrcoef(ea[:, c], ba[:, c])[0, 1] for c in range(ea.shape[1])])
        rl = {}
        for lag in (-1, 1):
            if lag < 0:
                rl[lag] = np.array([np.corrcoef(ea[1:, c], ba[:-1, c])[0, 1] for c in range(ea.shape[1])])
            else:
                rl[lag] = np.array([np.corrcoef(ea[:-1, c], ba[1:, c])[0, 1] for c in range(ea.shape[1])])
        bias = (np.nanmean(e, 0) / np.nanmean(b, 0) - 1) * 100 if k == "pr" else np.nanmean(e - b, 0)
        rmse = np.sqrt(np.nanmean((e - b) ** 2, 0))
        rows.append({"benchmark": name, "variable": k, "period": f"{by0}-{by1}", "n_cells": int(ok.sum()),
                     "median_r": float(np.nanmedian(r)), "median_anom_r": float(np.nanmedian(ra)),
                     "median_anom_r_lag_m1": float(np.nanmedian(rl[-1])), "median_anom_r_lag_p1": float(np.nanmedian(rl[1])),
                     "median_bias": float(np.nanmedian(bias)), "bias_units": "%" if k == "pr" else "degC",
                     "median_rmse": float(np.nanmedian(rmse)), "median_kge": float(np.nanmedian(kg)),
                     "min_lag0_minus_maxlag1": float(np.nanmin(ra - np.maximum(rl[-1], rl[1]))),
                     "n_cells_lag0_not_max": int(np.sum(ra <= np.maximum(rl[-1], rl[1]))),
                     "n_cells_lagdiff_lt_0p2": int(np.sum(ra - np.maximum(rl[-1], rl[1]) < 0.2))})
    cont = pd.DataFrame(rows)
    # indices on the common period for both products
    lc = lat_cells[ok]
    se, pe, fe, eve = indices_for(E["pr"][:, ok], E["tx"][:, ok], E["tn"][:, ok], years, months, lc)
    sb, pb, fb, evb = indices_for(B["pr"][:, ok], B["tx"][:, ok], B["tn"][:, ok], years, months, lc)
    both = eve & evb
    cat = []
    for k in ("dry_spi", "dry_spei", "hot", "cdh_spi", "cdh_spei"):
        pod, far, hss = C.categorical_skill(fe[k][both], fb[k][both])
        podc, farc, hssc = C.categorical_skill(np.where(both, fe[k], False), np.where(both, fb[k], False), axis=0)
        cat.append({"benchmark": name, "event": k, "period": f"{by0}-{by1}", "POD": float(pod), "FAR": float(far),
                    "HSS": float(hss), "median_cell_HSS": float(np.nanmedian(hssc)),
                    "freq_eobs": float(fe[k][both].mean()), "freq_bench": float(fb[k][both].mean())})
        if k in ("cdh_spei", "dry_spi", "hot"):
            full = np.full(dom.size, np.nan)
            sub = np.full(cells.size, np.nan)
            sub[ok] = hssc
            full[cells] = sub
            np.save(VAL / f"hss_map_{name}_{k}.npy", full.reshape(dom.shape))
    catdf = pd.DataFrame(cat)
    # trend agreement per cell and per district
    tr = []
    w_all = (frac.reshape(frac.shape[0], -1)[:, cells][:, ok]) * area.reshape(-1)[cells][ok][None, :]
    for k, how in (("pr", "mean"), ("tx", "mean"), ("tn", "mean"), ("cdh_spi", "sum"), ("cdh_spei", "sum")):
        if k in ("pr", "tx", "tn"):
            ys, ae = annual(E[k][:, ok], years, months, "mean")
            _, ab = annual(B[k][:, ok], years, months, "mean")
        else:
            ys, ae = annual(fe[k].astype(float), years, months)
            _, ab = annual(fb[k].astype(float), years, months)
        for s0 in sorted({by0, 1971, 1981, 1991} & set(range(by0, by1 - 19))):
            sel = ys >= s0
            t = ys[sel].astype(float)
            be = C.ols_slope(ae[sel], t) * 10
            bb = C.ols_slope(ab[sel], t) * 10
            good = np.isfinite(be) & np.isfinite(bb)
            rec = {"benchmark": name, "variable": k, "period": f"{s0}-{by1}",
                   "sign_agreement_pct": float(100 * np.mean(np.sign(be[good]) == np.sign(bb[good]))),
                   "spatial_slope_corr": float(np.corrcoef(be[good], bb[good])[0, 1]),
                   "domain_mean_slope_eobs": float(np.nansum(be * w_all.sum(0)) / w_all.sum()),
                   "domain_mean_slope_bench": float(np.nansum(bb * w_all.sum(0)) / w_all.sum())}
            # district trends of the district-mean series
            for d_i, code in enumerate(codes):
                wd = w_all[d_i]
                if wd.sum() <= 0:
                    continue
                se_d = (ae[sel] * wd).sum(1) / wd.sum()
                sb_d = (ab[sel] * wd).sum(1) / wd.sum()
                rec[f"{code}_eobs"] = float(C.ols_slope(se_d[:, None], t)[0] * 10)
                rec[f"{code}_bench"] = float(C.ols_slope(sb_d[:, None], t)[0] * 10)
            tr.append(rec)
            if s0 == by0:
                full_e = np.full(dom.size, np.nan)
                full_b = np.full(dom.size, np.nan)
                sub_e = np.full(cells.size, np.nan)
                sub_b = np.full(cells.size, np.nan)
                sub_e[ok] = be
                sub_b[ok] = bb
                full_e[cells] = sub_e
                full_b[cells] = sub_b
                np.save(VAL / f"slope_map_{name}_{k}_eobs.npy", full_e.reshape(dom.shape))
                np.save(VAL / f"slope_map_{name}_{k}_bench.npy", full_b.reshape(dom.shape))
    trdf = pd.DataFrame(tr)
    if screen is not None:
        cont["n_cells_screened_out"] = screen["any_flagged_cells"]
        pd.DataFrame([screen]).to_csv(VAL / f"benchmark_screening_{name}.csv", index=False)
    return cont, catdf, trdf


# ----------------------------------------------------------------- stations
def parse_ecad_series(txt, el):
    """ECA&D series file -> (STAID, daily Series in mm or degC).
    Values are in 0.1 units; Q flag 0 = valid, -9999 = missing."""
    lines = txt.splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip().startswith(("STAID", "SOUID")))
    hdr = [s.strip() for s in lines[start].split(",")]
    rows = []
    for l in lines[start + 1:]:
        f = [s.strip() for s in l.split(",")]
        if len(f) != len(hdr):
            continue
        rows.append(f)
    df = pd.DataFrame(rows, columns=hdr)
    vcol = [c for c in hdr if c not in ("STAID", "SOUID", "DATE") and not c.startswith("Q_")][0]
    qcol = [c for c in hdr if c.startswith("Q_")][0]
    staid = df["STAID"].iloc[0] if "STAID" in df else None
    df["date"] = pd.to_datetime(df["DATE"], format="%Y%m%d", errors="coerce")
    df["val"] = pd.to_numeric(df[vcol], errors="coerce")
    df["q"] = pd.to_numeric(df[qcol], errors="coerce")
    df.loc[(df["val"] == -9999) | (df["q"] != 0), "val"] = np.nan
    df["val"] = df["val"] / 10.0
    return staid, df.dropna(subset=["date"]).set_index("date")["val"]


def dms(s):
    s = s.strip()
    sign = -1 if s.startswith("-") else 1
    p = s.lstrip("+-").split(":")
    return sign * (float(p[0]) + float(p[1]) / 60 + float(p[2]) / 3600)


def load_station_series():
    d = C.path(cfg["paths"]["stations_dir"])
    bundles = {el: d / f"ecad_nonblend_{el}_spain_long.json.gz" for el in ("rr", "tx", "tn")}
    if not all(p.exists() for p in bundles.values()):
        return None, None
    series, meta = {}, {}
    for el, p in bundles.items():
        b = json.loads(gzip.decompress(p.read_bytes()))
        for src in b["selectedSources"]:
            txt = b["files"].get(src["SOUID"]) if isinstance(b["files"], dict) else None
            if not txt:
                continue
            staid, s = parse_ecad_series(txt, el)
            if staid is None:
                continue
            key = (staid, el)
            prev = series.get(key)
            if prev is None or s.notna().sum() > prev.notna().sum():
                series[key] = s
                meta[staid] = {"name": src.get("SOUNAME", ""), "lat": dms(src["LAT"]),
                               "lon": dms(src["LON"]), "elev": float(src.get("HGHT", "nan") or "nan")}
    return series, meta


def monthly_from_daily(s, k, years):
    """Daily station series -> monthly total (P) or mean (T); months with more
    than 10 % missing days are NaN (same rule as the E-OBS QC, <= 3 days)."""
    s = s[f"{Y0}-01-01":f"{Y1}-12-31"]
    g = s.groupby([s.index.year, s.index.month])
    cnt = g.count()
    agg = g.sum() if k == "pr" else g.mean()
    nd = pd.Series(C.days_in_month(np.array([a for a, _ in cnt.index]), np.array([b for _, b in cnt.index])),
                   index=cnt.index)
    agg[cnt < 0.9 * nd] = np.nan
    if k == "pr":
        agg = agg / cnt * nd
    arr = np.full(len(years), np.nan)
    for (yy, mm), v in agg.items():
        if Y0 <= yy <= Y1:
            arr[(yy - Y0) * 12 + mm - 1] = v
    return arr


def _cc(a, b, nmin=24):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() >= nmin else np.nan


def _season_series(x, years, months, how, min_months=6, anom=False):
    """Apr-Sep annual mean (how='mean') or count scaled to six months
    (how='sum') from a monthly series; NaN when fewer than `min_months`
    warm-season months are present. With anom=True the calendar-month
    climatology is removed first, so missing months do not alias the
    seasonal cycle into the annual value."""
    if anom:
        x = anomalies(x[:, None], months)[:, 0]
    ys = np.arange(Y0, Y1 + 1)
    out = np.full(ys.size, np.nan)
    for i, y in enumerate(ys):
        v = x[(years == y) & np.isin(months, WARM)]
        nv = int(np.isfinite(v).sum())
        if nv >= min_months:
            out[i] = np.nanmean(v) if how == "mean" else np.nansum(v) * len(WARM) / nv
    return ys, out


def _slope(ys, a, b, s0, s1, min_frac=None):
    """OLS trends per decade of two aligned annual series; NaN unless at least
    `min_frac` (default: validation.station_trend_min_season_fraction) of the
    window's years have both values (the trend-eligibility rule)."""
    if min_frac is None:
        min_frac = cfg["validation"]["station_trend_min_season_fraction"]
    sel = (ys >= s0) & (ys <= s1)
    good = sel & np.isfinite(a) & np.isfinite(b)
    if good.sum() < min_frac * sel.sum():
        return np.nan, np.nan
    return (float(np.polyfit(ys[good], a[good], 1)[0] * 10), float(np.polyfit(ys[good], b[good], 1)[0] * 10))


def stations(lat, lon, dom):
    """Grid-to-station checks against ECA&D non-blended Spanish series.

    Monthly anomaly correlation at lags -1/0/+1 (calendar alignment), Apr-Sep
    trends 1951-2025 and 1981-2025 for P, Tmax, Tmin, SPI-3, SPEI-3 and CDH
    counts, and a Pettitt screen of the station-minus-grid difference series.
    The E-OBS series is masked to the months the station reports, so both
    products are standardized on identical samples. Note that most of these
    stations also enter E-OBS, so this is a check of gridding and dating, not
    an independent benchmark."""
    series, meta = load_station_series()
    if series is None:
        log.warning("station bundles missing; station validation skipped")
        return None
    with netCDF4.Dataset(PROC / "monthly_eobs.nc") as ds:
        nt = ds.dimensions["time"].size
        E = {k: np.asarray(ds[k][:].reshape(nt, -1), float) for k in ("pr", "tx", "tn")}
    years, months = C.month_index(Y0, Y1)
    v = cfg["validation"]
    rows = []
    for staid, m in meta.items():
        iy = int(round((m["lat"] - lat[0]) / 0.1))
        ix = int(round((m["lon"] - lon[0]) / 0.1))
        if not (0 <= iy < lat.size and 0 <= ix < lon.size) or not dom[iy, ix]:
            continue
        cell = iy * lon.size + ix
        rec = {"staid": staid, **m, "cell_lat": float(lat[iy]), "cell_lon": float(lon[ix])}
        mon = {}
        for el, k in (("rr", "pr"), ("tx", "tx"), ("tn", "tn")):
            s = series.get((staid, el))
            if s is None:
                continue
            first, last = s.dropna().index.min(), s.dropna().index.max()
            rec[f"{k}_first_year"] = int(first.year) if pd.notna(first) else np.nan
            rec[f"{k}_last_year"] = int(last.year) if pd.notna(last) else np.nan
            arr = monthly_from_daily(s, k, years)
            mon[k] = arr
            rec[f"{k}_completeness_1951_2025"] = float(np.isfinite(arr[years >= 1951]).mean())
            e = np.where(np.isfinite(arr), E[k][:, cell], np.nan)
            if np.isfinite(arr).sum() < 120:
                continue
            ea, sa = anomalies(e[:, None], months)[:, 0], anomalies(arr[:, None], months)[:, 0]
            rec[f"{k}_anom_r_lag0"] = _cc(ea, sa)
            rec[f"{k}_anom_r_lagm1"] = _cc(ea[1:], sa[:-1])
            rec[f"{k}_anom_r_lagp1"] = _cc(ea[:-1], sa[1:])
            mmin = v["station_season_min_months"]
            ys, st_a = _season_series(arr, years, months, "mean", min_months=mmin, anom=True)
            _, eo_a = _season_series(e, years, months, "mean", min_months=mmin, anom=True)
            for s0 in (1951, 1981):
                a, b = _slope(ys, st_a, eo_a, s0, Y1)
                rec[f"{k}_slope_station_{s0}"], rec[f"{k}_slope_eobs_{s0}"] = a, b
            # homogeneity screen of the station-minus-grid difference series
            dif = st_a - eo_a
            g = np.isfinite(dif) & (ys >= 1951)
            if g.sum() >= 30:
                tau, _, p = C.pettitt(dif[g])
                dg = dif[g]
                shift = float(dg[tau + 1:].mean() - dg[:tau + 1].mean())
                clim = float(np.nanmean(arr[np.isin(months, WARM)]))
                thr = 0.15 * clim if k == "pr" else 0.5
                rec[f"{k}_pettitt_p"] = float(p)
                rec[f"{k}_pettitt_year"] = int(ys[g][tau + 1])
                rec[f"{k}_break_shift"] = shift
                rec[f"{k}_inhomogeneous"] = bool((p < 0.01) and (abs(shift) > thr))
        # indices where all three variables are available
        if all(k in mon for k in ("pr", "tx", "tn")):
            ok = np.isfinite(mon["pr"]) & np.isfinite(mon["tx"]) & np.isfinite(mon["tn"])
            if ok[years >= 1951].mean() >= 0.5:
                S = {k: np.where(ok, mon[k], np.nan)[:, None] for k in mon}
                G = {k: np.where(ok, E[k][:, cell], np.nan)[:, None] for k in mon}
                la = np.array([m["lat"]])
                spi_s, spei_s, fl_s, ev_s = indices_for(S["pr"], S["tx"], S["tn"], years, months, la)
                spi_e, spei_e, fl_e, ev_e = indices_for(G["pr"], G["tx"], G["tn"], years, months, la)
                rec["spi3_r"] = _cc(spi_s[:, 0], spi_e[:, 0])
                rec["spei3_r"] = _cc(spei_s[:, 0], spei_e[:, 0])
                both = (ev_s & ev_e)[:, 0] & np.isfinite(spei_s[:, 0]) & np.isfinite(spei_e[:, 0])
                for nm in ("cdh_spi", "cdh_spei"):
                    _, _, hss = C.categorical_skill(fl_e[nm][both, 0], fl_s[nm][both, 0])
                    rec[f"{nm}_hss"] = float(hss)
                for nm, src_s, src_e, how in (("spi3", spi_s, spi_e, "mean"), ("spei3", spei_s, spei_e, "mean"),
                                              ("cdh_spi", None, None, "sum"), ("cdh_spei", None, None, "sum")):
                    if src_s is None:
                        # non-evaluable months count as no event (as on the grid);
                        # only months without data are missing
                        xs = np.where(np.isfinite(spei_s[:, 0]), fl_s[nm][:, 0].astype(float), np.nan)
                        xe = np.where(np.isfinite(spei_e[:, 0]), fl_e[nm][:, 0].astype(float), np.nan)
                    else:
                        xs, xe = src_s[:, 0], src_e[:, 0]
                    mm = 5 if how == "sum" else 4
                    ys, a = _season_series(xs, years, months, how, min_months=mm)
                    _, b = _season_series(xe, years, months, how, min_months=mm)
                    for s0 in (1951, 1981):
                        sa_, sb_ = _slope(ys, a, b, s0, Y1)
                        rec[f"{nm}_slope_station_{s0}"], rec[f"{nm}_slope_eobs_{s0}"] = sa_, sb_
                        # relaxed completeness (>= 2/3 of years) because 3-month windows
                        # amplify gaps in the station P records
                        sa_, sb_ = _slope(ys, a, b, s0, Y1, min_frac=2 / 3)
                        rec[f"{nm}_relaxed_slope_station_{s0}"], rec[f"{nm}_relaxed_slope_eobs_{s0}"] = sa_, sb_
        rows.append(rec)
    df = pd.DataFrame(rows)
    # eligibility for the long-term anchor (protocol: >= 30 stations spanning 1951-2025)
    for k in ("pr", "tx", "tn"):
        c = df.get(f"{k}_completeness_1951_2025")
        if c is None:
            continue
        df[f"{k}_longterm"] = ((df[f"{k}_first_year"] <= v["station_start_max"]) &
                               (df[f"{k}_last_year"] >= v["station_end_min"]) &
                               (c >= v["station_min_completeness"]))
    df["all3_longterm"] = df[["pr_longterm", "tx_longterm", "tn_longterm"]].all(axis=1)
    for k in ("pr", "tx", "tn"):
        if f"{k}_inhomogeneous" in df:
            df[f"{k}_longterm_homogeneous"] = df[f"{k}_longterm"] & ~df[f"{k}_inhomogeneous"].fillna(False).astype(bool)
    daily = station_daily_lags(df, series, lat, lon)
    if daily is not None:
        df = df.merge(daily, on="staid", how="left")
    df.to_csv(VAL / "station_matchups.csv", index=False)
    return df


def station_daily_lags(df, series, lat, lon):
    """Daily calendar-alignment check: correlation of within-month daily
    deviations (daily value minus that month's mean) between each station and
    its E-OBS cell at lags -1, 0 and +1 day."""
    E = C.path(cfg["paths"]["eobs_dir"])
    n = int((np.datetime64(f"{Y1}-12-31") - np.datetime64(f"{Y0}-01-01")).astype(int)) + 1
    dates = pd.date_range(f"{Y0}-01-01", periods=n, freq="D")
    cells = {r.staid: (int(round((r.cell_lat - lat[0]) / 0.1)), int(round((r.cell_lon - lon[0]) / 0.1)))
             for r in df.itertuples()}
    out = {s: {"staid": s} for s in cells}
    for el, k in (("rr", "pr"), ("tx", "tx"), ("tn", "tn")):
        f = E / cfg["eobs"]["files"][el]
        if not f.exists():
            return None
        with netCDF4.Dataset(f) as ds:
            var = ds["data"]
            var.set_auto_maskandscale(False)
            sc = float(getattr(var, "scale_factor", 1.0))
            of = float(getattr(var, "add_offset", 0.0))
            fv = getattr(var, "_FillValue", -9999)
            t0 = int(ds["time"][0])
            iy = np.array([c[0] for c in cells.values()])
            ix = np.array([c[1] for c in cells.values()])
            vals = np.full((n, len(cells)), np.nan)
            for a in range(0, n, 2000):
                b = min(n, a + 2000)
                blk = var[a - t0:b - t0][:, iy, ix]
                bad = (~(blk > -9990)) if blk.dtype.kind == "f" else (blk == fv)
                x = blk.astype(float) * sc + of
                x[bad] = np.nan
                vals[a:b] = x
        for j, s in enumerate(cells):
            st = series.get((s, el))
            if st is None:
                continue
            st = st.reindex(dates)
            e = pd.Series(vals[:, j], index=dates).where(st.notna())
            st = st.where(e.notna())
            if st.notna().sum() < 3650:
                continue
            key = [dates.year, dates.month]
            dev_s = (st - st.groupby(key).transform("mean")).values
            dev_e = (e - e.groupby(key).transform("mean")).values
            out[s][f"{k}_daily_r_lag0"] = _cc(dev_e, dev_s, 3650)
            out[s][f"{k}_daily_r_lagm1"] = _cc(dev_e[1:], dev_s[:-1], 3650)
            out[s][f"{k}_daily_r_lagp1"] = _cc(dev_e[:-1], dev_s[1:], 3650)
        log.info("daily lag check %s done", k)
    return pd.DataFrame(list(out.values()))


# ----------------------------------------------------------------- spread
def spread_analysis(lat, lon, dom, frac, area, codes):
    """Monthly sums of the daily E-OBS interpolation sigma (sigma = 5-95 %
    ensemble range / 3.29) and of sigma squared, per domain cell, for P, Tmax
    and Tmin; plus the yearly domain-mean spread time series."""
    cells = np.flatnonzero(dom.reshape(-1))
    E = C.path(cfg["paths"]["eobs_dir"])
    yrs = np.arange(Y0, Y1 + 1)
    ts = {}
    stats_ = {}
    for v in ("rr", "tx", "tn"):
        f = E / cfg["eobs"]["files"][f"{v}_spread"]
        if not f.exists():
            return None, None
        with netCDF4.Dataset(f) as ds:
            var = ds["data"]
            var.set_auto_maskandscale(False)
            sc = float(getattr(var, "scale_factor", 1.0))
            of = float(getattr(var, "add_offset", 0.0))
            fv = getattr(var, "_FillValue", -9999)
            n = int((np.datetime64(f"{Y1}-12-31") - np.datetime64("1950-01-01")).astype(int)) + 1
            dates = np.datetime64("1950-01-01") + np.arange(n)
            midx = (dates.astype("datetime64[Y]").astype(int) + 1970 - Y0) * 12 + dates.astype("datetime64[M]").astype(int) % 12
            s1 = np.zeros((len(yrs) * 12, cells.size))
            s2 = np.zeros((len(yrs) * 12, cells.size))
            cnt = np.zeros((len(yrs) * 12, cells.size))
            for a in range(0, n, 2000):
                b = min(n, a + 2000)
                blk = var[a:b].reshape(b - a, -1)[:, cells]
                bad = (~(blk > -9990)) if blk.dtype.kind == "f" else (blk == fv)
                x = blk.astype(float) * sc + of
                x[bad] = np.nan
                sig = x / 3.29
                np.add.at(s1, midx[a:b], np.nan_to_num(sig))
                np.add.at(s2, midx[a:b], np.nan_to_num(sig) ** 2)
                np.add.at(cnt, midx[a:b], np.isfinite(sig))
        stats_[v] = {"sum_sigma": s1, "sum_sigma2": s2, "n": cnt}
        daily_mean_spread = 3.29 * s1 / np.maximum(cnt, 1)
        w = frac.reshape(frac.shape[0], -1)[:, cells].sum(0) * area.reshape(-1)[cells]
        ts[v] = [float(np.nansum(daily_mean_spread[(yrs == y).repeat(12)].mean(0) * w) / w.sum()) for y in yrs]
    pd.DataFrame({"year": yrs, "rr_spread_mm_day": ts["rr"], "tx_spread_degC": ts["tx"],
                  "tn_spread_degC": ts["tn"]}).to_csv(VAL / "eobs_spread_timeseries.csv", index=False)
    return stats_, cells


def spread_montecarlo(sp, cells, lat, lon, frac, area, codes, nreal=100, stride=3):
    """Propagate the E-OBS interpolation uncertainty into compound-month trends.

    Monthly P, Tmax and Tmin are perturbed with Gaussian errors whose monthly
    sigma comes from the daily ensemble spread under two error models:
      independent_days (primary): daily errors independent in time, as the
          E-OBS ensemble members are drawn day by day; sigma_P(month) =
          sqrt(sum sigma_d^2), sigma_T(month) = sqrt(sum sigma_d^2) / n_days;
      correlated_days (upper bound): the same error on every day of a month;
          sigma_P = sum sigma_d, sigma_T = mean sigma_d.
    In both, errors are fully correlated in space (conservative for district
    means) and Tmax/Tmin share the draw. Indices, thresholds and compound
    months are recomputed for each realization on a 1-in-`stride` subsample of
    domain cells; trends use OLS (count indices)."""
    sub = np.arange(0, cells.size, stride)
    cs = cells[sub]
    with netCDF4.Dataset(PROC / "monthly_eobs.nc") as ds:
        nt = ds.dimensions["time"].size
        P = np.asarray(ds["pr"][:].reshape(nt, -1)[:, cs], float)
        TX = np.asarray(ds["tx"][:].reshape(nt, -1)[:, cs], float)
        TN = np.asarray(ds["tn"][:].reshape(nt, -1)[:, cs], float)
    years, months = C.month_index(Y0, Y1)
    nd = C.days_in_month(years, months)[:, None]
    sig = {}
    for v in ("rr", "tx", "tn"):
        s1, s2, cn = (sp[v][k][:, sub] for k in ("sum_sigma", "sum_sigma2", "n"))
        scale = nd / np.maximum(cn, 1)                      # fill the rare missing days
        if v == "rr":
            sig[(v, "independent_days")] = np.sqrt(s2 * scale)
            sig[(v, "correlated_days")] = s1 * scale
        else:
            sig[(v, "independent_days")] = np.sqrt(s2 * scale) / nd
            sig[(v, "correlated_days")] = s1 / np.maximum(cn, 1)
    lat_cells = np.repeat(lat[:, None], lon.size, axis=1).reshape(-1)[cs]
    W = frac.reshape(frac.shape[0], -1)[:, cs] * area.reshape(-1)[cs][None, :]
    regs = {"Spain_mainland": W.sum(0)}
    for k, c in enumerate(codes):
        regs[c] = W[k]
    for rname, cl in cfg["domain"]["regimes"].items():
        regs[f"regime_{rname}"] = W[[codes.index(c) for c in cl if c in codes]].sum(0)
    y0i = cfg["period"]["index_start_year"]
    t = np.arange(y0i, Y1 + 1).astype(float)

    def trends(Pp, Tp, TNp):
        _, _, fl, _ = indices_for(Pp, Tp, TNp, years, months, lat_cells)
        out = {}
        for nm in ("spi", "spei"):
            ys, a = annual(fl[f"cdh_{nm}"].astype(float), years, months)
            a = a[ys >= y0i]
            for r, w in regs.items():
                if w.sum() > 0:
                    out[(r, nm)] = float(C.ols_slope(((a * w).sum(1) / w.sum())[:, None], t)[0] * 10)
        return out

    base = trends(P, TX, TN)
    res = {(m, r, nm): [] for m in ("independent_days", "correlated_days") for r in regs for nm in ("spi", "spei")}
    for i in range(nreal):
        eP = RNG.standard_normal(nt)[:, None]
        eT = RNG.standard_normal(nt)[:, None]
        for model in ("independent_days", "correlated_days"):
            Pp = np.maximum(P + eP * sig[("rr", model)], 0)
            tr = trends(Pp, TX + eT * sig[("tx", model)], TN + eT * sig[("tn", model)])
            for (r, nm), val in tr.items():
                res[(model, r, nm)].append(val)
        if (i + 1) % 20 == 0:
            log.info("spread Monte Carlo: %d/%d realizations", i + 1, nreal)
    rows = []
    for (model, r, nm), vals in res.items():
        vals = np.array(vals)
        if vals.size:
            b = base.get((r, nm))
            rows.append({"error_model": model, "region": r, "index": f"CDH-{nm.upper()}", "slope_subsample": b,
                         "p05": float(np.percentile(vals, 5)), "p50": float(np.percentile(vals, 50)),
                         "p95": float(np.percentile(vals, 95)), "frac_positive": float(np.mean(vals > 0)),
                         "median_attenuation_pct": float(100 * (1 - np.median(vals) / b)) if b else np.nan,
                         "n_real": int(vals.size), "cell_stride": stride})
    return pd.DataFrame(rows)


def main():
    lat, lon, dom, frac, area, codes = grid()
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("all", "grids"):
        summary = {"continuous": [], "categorical": [], "trend": []}
        rp = build_rocio(lat, lon)
        benches = [("ROCIO_IBEB", rp, None)]
        if (C.path(cfg["paths"]["iberia01_dir"]) / "Iberia01_v1.0_DD_010reg_aa3d_pr.nc").exists():
            benches.append(("Iberia01", build_iberia01(lat, lon), rp))
        for name, p, arb in benches:
            cont, cat, tr = compare_grids(name, p, lat, lon, dom, frac, area, codes, arbiter_path=arb)
            summary["continuous"].append(cont)
            summary["categorical"].append(cat)
            summary["trend"].append(tr)
            log.info("validation against %s done", name)
        pd.concat(summary["continuous"]).to_csv(VAL / "validation_continuous.csv", index=False)
        pd.concat(summary["categorical"]).to_csv(VAL / "validation_categorical.csv", index=False)
        pd.concat(summary["trend"]).to_csv(VAL / "validation_trends.csv", index=False)
    if stage in ("all", "stations"):
        st = stations(lat, lon, dom)
        log.info("station matchups: %s", None if st is None else len(st))
    if stage in ("all", "spread"):
        sp, cells = spread_analysis(lat, lon, dom, frac, area, codes)
        if sp is not None:
            mc = spread_montecarlo(sp, cells, lat, lon, frac, area, codes)
            mc.to_csv(VAL / "eobs_spread_trend_uncertainty.csv", index=False)
            log.info("spread propagation done")


if __name__ == "__main__":
    main()
