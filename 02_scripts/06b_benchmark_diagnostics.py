#!/usr/bin/env python3
"""Step 06b: diagnostics requested at the Phase 1 audit gate.

D1  ROCIO_IBEB Tmax (and Tmin) Apr-Sep trends at the locations of the
    ECA&D stations that carry a 1951-2025 Tmax trend in step 06, taken at the
    nearest native 0.05 deg ROCIO grid point and compared with the station
    and its E-OBS cell over the common period 1951-2022. All three series
    are masked to the same months (the months the station reports), as in
    step 06, so the trends use identical samples.
D2  Evaporative amplification (CDH-SPEI trend relative to CDH-SPI) in
    ROCIO_IBEB and Iberia01 against E-OBS on identical cells and years, plus
    a 2 x 2 factorial for ROCIO_IBEB that swaps the precipitation and the
    temperature source to show which input drives any difference.
D3  Cells excluded from the Penman-Monteith cross-check (incomplete E-OBS
    inputs) and Iberia01 cells screened out as benchmark defects: shares by
    district, regime, elevation band and coast, and the input responsible.
The exact temporal span of every ROCIO_IBEB variable is read from the files.

Outputs: 04_validation/diag_*.csv, logs/06b_diagnostics_report.json and
03_outputs/tables/PHASE1_DIAGNOSTICS.md.
"""
import glob
import importlib.util
import json
import sys
import tarfile
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

cfg = C.load_config()
log = C.get_logger("06b_benchmark_diagnostics")
PROC = C.path(cfg["paths"]["processed"])
VAL = C.path(cfg["paths"]["validation"])
TAB = C.path(cfg["paths"]["tables"])
Y0 = int(cfg["period"]["start"][:4])
Y1 = int(cfg["period"]["end"][:4])
TR = cfg["trends"]
REGIMES = list(cfg["domain"]["regimes"])

_spec = importlib.util.spec_from_file_location("s06", Path(__file__).resolve().parent / "06_obs_validation.py")
s06 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s06)

ROCIO_SPEC = {"pr": ("v2_pcp", "precipitation"), "tx": ("v1_tmax", "maxtemp"), "tn": ("v1_tmin", "mintemp")}


# ----------------------------------------------------------------- helpers
def block_idx(n, nboot, block, seed):
    """Moving-block resampling indices, shared by every series of a period so
    that confidence intervals of different products are directly comparable."""
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(nboot, nb))
    return (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(nboot, -1)[:, :n]


def boot_slopes(t, y, idx):
    """OLS slope per decade and its residual block-bootstrap replicates."""
    X = np.column_stack([np.ones(t.size), t - t.mean()])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    fit = X @ beta
    res = y - fit
    yb = fit[None, :] + res[idx]
    tc = t - t.mean()
    return beta[1] * 10, (yb * tc[None, :]).sum(1) / (tc ** 2).sum() * 10


def haversine_km(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = (np.sin((lat2 - lat1) * p / 2) ** 2 +
         np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def _members(tf):
    with tarfile.open(tf) as t:
        for mem in sorted([m for m in t.getmembers() if m.name.endswith(".nc")], key=lambda m: m.name):
            yield netCDF4.Dataset("mem", memory=t.extractfile(mem).read())


def _dates(ds):
    tv = ds["time"]
    base = np.datetime64(tv.units.split("since ")[1][:10])
    return base + np.floor(np.asarray(tv[:], float)).astype(int)


# ----------------------------------------------------------------- D1
def rocio_points_and_span(st_lat, st_lon):
    """Native ROCIO_IBEB monthly Tmax/Tmin at the grid point nearest to each
    station (1951-2022), and the exact daily span of all three variables."""
    span = {}
    out = {}
    pts = None
    for key, (tag, vname) in ROCIO_SPEC.items():
        tars = sorted(glob.glob(str(C.path(cfg["paths"]["rocio_dir"]) / f"Serie_AEMET_{tag}_*_netcdf.tar.gz")))
        all_dates = []
        version = None
        mon = {}
        for tf in tars:
            for ds in _members(tf):
                d = _dates(ds)
                all_dates.append(d)
                version = getattr(ds, "version", version)
                if key in ("tx", "tn"):
                    if pts is None:
                        rl = np.asarray(ds["lat"][:], float)
                        ro = np.asarray(ds["lon"][:], float)
                        valid = np.asarray(ds[vname][0, 0], float) > -9990
                        vy, vx = np.nonzero(valid)
                        dist = haversine_km(st_lat[:, None], st_lon[:, None], rl[vy, vx][None, :], ro[vy, vx][None, :])
                        j = dist.argmin(axis=1)
                        pts = {"iy": vy[j], "ix": vx[j], "dist_km": dist[np.arange(j.size), j],
                               "lat": rl[vy[j], vx[j]], "lon": ro[vy[j], vx[j]]}
                    x = np.asarray(ds[vname][:, 0], np.float32)[:, pts["iy"], pts["ix"]].astype(float)
                    x[~(x > -9990)] = np.nan
                    ym = d.astype("datetime64[M]")
                    for m in np.unique(ym):
                        sel = ym == m
                        xm = x[sel]
                        nv = np.isfinite(xm).sum(0)
                        mon[str(m)] = np.where(nv >= sel.sum() - cfg["qc"]["max_missing_days_per_month"],
                                               np.nanmean(xm, 0), np.nan)
                ds.close()
            log.info("ROCIO %s %s read", key, Path(tf).name)
        dd = np.sort(np.concatenate(all_dates))
        expected = int((dd[-1] - dd[0]).astype(int)) + 1
        span[key] = {"product_version_attribute": version, "first_day": str(dd[0]), "last_day": str(dd[-1]),
                     "n_days": int(dd.size), "n_days_expected": expected,
                     "n_duplicate_days": int(dd.size - np.unique(dd).size),
                     "n_missing_days": int(expected - np.unique(dd).size), "n_files": len(tars)}
        if key in ("tx", "tn"):
            years, months = C.month_index(Y0, Y1)
            arr = np.full((years.size, st_lat.size), np.nan)
            for i, (yy, mm) in enumerate(zip(years, months)):
                v = mon.get(f"{yy:04d}-{mm:02d}")
                if v is not None:
                    arr[i] = v
            out[key] = arr
    return out, pts, span


def seasonal_anomaly(x, years, months, mask):
    """Apr-Sep mean of monthly anomalies (climatology from the masked months),
    NaN when fewer than four warm-season months are available."""
    x = np.where(mask, x, np.nan)
    _, s = s06._season_series(x, years, months, "mean", min_months=4, anom=True)
    return s


def d1_station_trends():
    st = pd.read_csv(VAL / "station_matchups.csv", dtype={"staid": str})
    series, meta = s06.load_station_series()
    years, months = C.month_index(Y0, Y1)
    with netCDF4.Dataset(PROC / "monthly_eobs.nc") as ds:
        nt = ds.dimensions["time"].size
        lat = np.asarray(ds["latitude"][:], float)
        lon = np.asarray(ds["longitude"][:], float)
        E = {k: np.asarray(ds[k][:].reshape(nt, -1), float) for k in ("tx", "tn")}
    sel = {k: st[st[f"{k}_slope_station_1951"].notna()].copy() for k in ("tx", "tn")}
    ids = sorted(set(sel["tx"].staid) | set(sel["tn"].staid))
    info = st.set_index("staid").loc[ids]
    # the ROCIO extraction reads ~1.9 GB of archives; its result is cached and
    # reused only for the identical station list
    cache = VAL / "diag_rocio_points.npz"
    R = None
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if [str(s) for s in z["ids"]] == ids:
            R = {"tx": z["tx"], "tn": z["tn"]}
            pts = {k: z[f"pts_{k}"] for k in ("iy", "ix", "dist_km", "lat", "lon")}
            span = json.loads(str(z["span"]))
    if R is None:
        R, pts, span = rocio_points_and_span(info["lat"].values.astype(float), info["lon"].values.astype(float))
        np.savez_compressed(cache, ids=np.array(ids), tx=R["tx"], tn=R["tn"], span=json.dumps(span),
                            **{f"pts_{k}": v for k, v in pts.items()})
    ys = np.arange(Y0, Y1 + 1)
    c0, c1 = 1951, 2022
    insel = (ys >= c0) & (ys <= c1)
    rows = []
    diffs = {k: {"rocio": [], "eobs": []} for k in ("tx", "tn")}
    for j, sid in enumerate(ids):
        r = info.loc[sid]
        iy = int(round((r.cell_lat - lat[0]) / 0.1))
        ix = int(round((r.cell_lon - lon[0]) / 0.1))
        cell = iy * lon.size + ix
        rec = {"staid": sid, "name": r["name"], "lat": r.lat, "lon": r.lon, "elev": r.elev,
               "rocio_lat": float(pts["lat"][j]), "rocio_lon": float(pts["lon"][j]),
               "rocio_dist_km": float(pts["dist_km"][j]),
               "eobs_dist_km": float(haversine_km(r.lat, r.lon, r.cell_lat, r.cell_lon))}
        for k in ("tx", "tn"):
            if sid not in set(sel[k].staid):
                continue
            s = series.get((sid, k))
            xs = s06.monthly_from_daily(s, k, years)
            xe = E[k][:, cell]
            xr = R[k][:, j]
            mask = np.isfinite(xs) & np.isfinite(xe) & np.isfinite(xr) & (years >= c0) & (years <= c1)
            a = seasonal_anomaly(xs, years, months, mask)
            b = seasonal_anomaly(xe, years, months, mask)
            c = seasonal_anomaly(xr, years, months, mask)
            good = insel & np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
            rec[f"{k}_n_years"] = int(good.sum())
            # monthly anomaly correlation on the common months: a check that
            # the extracted ROCIO point is the right place and calendar
            am = s06.anomalies(np.where(mask, xs, np.nan)[:, None], months)[:, 0]
            rec[f"{k}_anom_r_rocio"] = s06._cc(am, s06.anomalies(np.where(mask, xr, np.nan)[:, None], months)[:, 0])
            rec[f"{k}_anom_r_eobs"] = s06._cc(am, s06.anomalies(np.where(mask, xe, np.nan)[:, None], months)[:, 0])
            if good.sum() < (2 / 3) * insel.sum():
                continue
            t = ys[good].astype(float)
            rec[f"{k}_meets_80pct_years"] = bool(good.sum() >= 0.8 * insel.sum())
            for lab, v in (("station", a), ("eobs", b), ("rocio", c)):
                rec[f"{k}_slope_{lab}"] = float(np.polyfit(t, v[good], 1)[0] * 10)
            if rec[f"{k}_meets_80pct_years"]:
                diffs[k]["rocio"].append(np.where(good, c - a, np.nan))
                diffs[k]["eobs"].append(np.where(good, b - a, np.nan))
            # unmasked ROCIO point trend, all months 1951-2022, for the effect of masking
            cu = seasonal_anomaly(xr, years, months, np.isfinite(xr))
            gu = insel & np.isfinite(cu)
            rec[f"{k}_slope_rocio_unmasked"] = float(np.polyfit(ys[gu].astype(float), cu[gu], 1)[0] * 10)
            rec[f"{k}_longterm_homogeneous"] = bool(r.get(f"{k}_longterm_homogeneous", False) is True or
                                                     str(r.get(f"{k}_longterm_homogeneous")) == "True")
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(VAL / "diag_rocio_station_trends.csv", index=False)
    summ = {"common_period": [c0, c1], "point_rule": "nearest valid native ROCIO_IBEB 0.05 deg grid point; E-OBS cell containing the station",
            "masking": "station, E-OBS and ROCIO restricted to the same months (station-valid, 1951-2022); Apr-Sep means of monthly anomalies (>= 4 months); years kept when all three exist; primary set: trend-eligible stations, >= 80 % of the 72 Apr-Sep seasons (the step-06 rule); 'all_relaxed' keeps stations with >= 2/3 of the seasons",
            "median_rocio_distance_km": float(df["rocio_dist_km"].median()),
            "max_rocio_distance_km": float(df["rocio_dist_km"].max()),
            "median_eobs_centre_distance_km": float(df["eobs_dist_km"].median())}
    # year-by-year median difference to the station (stations of the primary set)
    dser = {"year": ys[insel]}
    for k in ("tx", "tn"):
        for lab in ("rocio", "eobs"):
            arr = np.array(diffs[k][lab])
            med = np.nanmedian(arr, axis=0)[insel] if arr.size else np.full(insel.sum(), np.nan)
            dser[f"{k}_median_{lab}_minus_station"] = med
            g = np.isfinite(med)
            tau, _, p = C.pettitt(med[g])
            summ[f"{k}.median_{lab}_minus_station_series"] = {
                "slope_per_decade": float(np.polyfit(ys[insel][g], med[g], 1)[0] * 10),
                "mean_1951_1980": float(np.nanmean(med[ys[insel] <= 1980])),
                "mean_1993_2022": float(np.nanmean(med[ys[insel] >= 1993])),
                "pettitt_year": int(ys[insel][g][tau + 1]), "pettitt_p": float(p)}
    pd.DataFrame(dser).to_csv(VAL / "diag_rocio_station_difference_series.csv", index=False)
    for k in ("tx", "tn"):
        summ[f"{k}.median_monthly_anom_r_station_rocio"] = float(df[f"{k}_anom_r_rocio"].median())
        summ[f"{k}.median_monthly_anom_r_station_eobs"] = float(df[f"{k}_anom_r_eobs"].median())
        d = df.dropna(subset=[f"{k}_slope_station", f"{k}_slope_eobs", f"{k}_slope_rocio"])
        prim = d[d[f"{k}_meets_80pct_years"] == True]  # noqa: E712
        for subset, dd in (("all", prim), ("all_relaxed", d),
                           ("homogeneous_longterm", prim[prim[f"{k}_longterm_homogeneous"] == True])):  # noqa: E712
            if len(dd) < 3:
                continue
            S, E_, R_ = dd[f"{k}_slope_station"], dd[f"{k}_slope_eobs"], dd[f"{k}_slope_rocio"]
            rec = {"n_stations": int(len(dd)), "n_selected_for_1951_2025_trend": int(len(sel[k])),
                   "median_station": float(S.median()), "median_eobs": float(E_.median()), "median_rocio": float(R_.median()),
                   "mean_station": float(S.mean()), "mean_eobs": float(E_.mean()), "mean_rocio": float(R_.mean()),
                   "median_rocio_unmasked": float(dd[f"{k}_slope_rocio_unmasked"].median())}
            for lab, x, y in (("eobs_minus_station", E_, S), ("rocio_minus_station", R_, S), ("eobs_minus_rocio", E_, R_)):
                diff = (x - y).values
                rec[f"median_{lab}"] = float(np.median(diff))
                rec[f"wilcoxon_p_{lab}"] = float(stats.wilcoxon(diff).pvalue)
            rec["sign_agreement_pct_eobs_station"] = float(100 * np.mean(np.sign(E_) == np.sign(S)))
            rec["sign_agreement_pct_rocio_station"] = float(100 * np.mean(np.sign(R_) == np.sign(S)))
            rec["r_station_eobs"] = float(np.corrcoef(S, E_)[0, 1])
            rec["r_station_rocio"] = float(np.corrcoef(S, R_)[0, 1])
            rec["pct_rocio_below_station"] = float(100 * np.mean(R_ < S))
            rec["pct_eobs_below_station"] = float(100 * np.mean(E_ < S))
            summ[f"{k}.{subset}"] = rec
    return summ, span


# ----------------------------------------------------------------- D2
def regional_weights(frac, area, cells, ok, codes):
    frac = np.ma.filled(np.ma.asarray(frac, dtype=float), 0.0)
    area = np.ma.filled(np.ma.asarray(area, dtype=float), 0.0)
    w_all = frac.reshape(frac.shape[0], -1)[:, cells][:, ok] * area.reshape(-1)[cells][ok][None, :]
    regs = {"Spain_mainland": w_all.sum(0)}
    for r, cl in cfg["domain"]["regimes"].items():
        regs[f"regime_{r}"] = w_all[[codes.index(c) for c in cl if c in codes]].sum(0)
    return regs


def d2_amplification(benches=None, out_name="diag_amplification_benchmarks.csv"):
    """Amplification gap and ratio in each benchmark and in E-OBS on the same cells.

    The default run uses the screened Iberia01 cells. The sensitivity run with
    benches=[("Iberia01", ..., None)] keeps every Iberia01 cell with data (no
    screen) and is written to its own file, so the figures and tables built from
    the default run are unchanged."""
    lat, lon, dom, frac, area, codes = s06.grid()
    cells = np.flatnonzero(dom.reshape(-1))
    lat_cells = np.repeat(lat[:, None], lon.size, axis=1).reshape(-1)[cells]
    rows = []
    if benches is None:
        benches = [("ROCIO_IBEB", VAL / "rocio_monthly_eobsgrid.nc", None),
                   ("Iberia01", VAL / "iberia01_monthly_eobsgrid.nc", VAL / "screen_map_Iberia01.npy")]
    for name, path, screen in benches:
        if not path.exists():
            continue
        B, by0 = s06.read_monthly(path, cells)
        nmb = B["pr"].shape[0]
        by1 = by0 + nmb // 12 - 1
        with netCDF4.Dataset(PROC / "monthly_eobs.nc") as ds:
            nt = ds.dimensions["time"].size
            i0 = (by0 - Y0) * 12
            E = {k: np.asarray(ds[k][:].reshape(nt, -1)[i0:i0 + nmb, cells], float) for k in ("pr", "tx", "tn")}
        ok = np.all([np.isfinite(B[k]).all(axis=0) for k in B], axis=0)
        if screen is not None and screen.exists():
            ok &= ~(np.load(screen).reshape(-1)[cells] == 1)
        years, months = C.month_index(by0, by1)
        lc = lat_cells[ok]
        regs = regional_weights(frac, area, cells, ok, codes)
        variants = {"E-OBS": (E["pr"], E["tx"], E["tn"]), name: (B["pr"], B["tx"], B["tn"])}
        if name == "ROCIO_IBEB":
            variants["P E-OBS + T ROCIO_IBEB"] = (E["pr"], B["tx"], B["tn"])
            variants["P ROCIO_IBEB + T E-OBS"] = (B["pr"], E["tx"], E["tn"])
        t = np.arange(by0, by1 + 1).astype(float)
        idx = block_idx(t.size, TR["bootstrap_n"], TR["bootstrap_block_years"], cfg["project"]["seed"])
        nd = C.days_in_month(years, months)
        Ra = C.extraterrestrial_radiation_monthly(lc, months)
        warm = np.isin(months, cfg["compound"]["warm_season"])
        ref_gap = {}
        for vname, (P, TX, TN) in variants.items():
            P, TX, TN = P[:, ok], TX[:, ok], TN[:, ok]
            _, _, fl, _ = s06.indices_for(P, TX, TN, years, months, lc)
            pet = C.pet_hargreaves(TX, TN, Ra, nd)
            ann = {}
            for k in ("cdh_spi", "cdh_spei", "hot", "dry_spi", "dry_spei"):
                _, ann[k] = s06.annual(fl[k].astype(float), years, months)
            yrs = np.unique(years)
            ann["pet_warm"] = np.array([pet[(years == y) & warm].sum(0) for y in yrs])
            ann["pr_warm"] = np.array([P[(years == y) & warm].sum(0) for y in yrs])
            ann["tx_warm"] = np.array([TX[(years == y) & warm].mean(0) for y in yrs])
            ann["tn_warm"] = np.array([TN[(years == y) & warm].mean(0) for y in yrs])
            for reg, w in regs.items():
                if w.sum() <= 0:
                    continue
                ser = {k: (a * w).sum(1) / w.sum() for k, a in ann.items()}
                sa, ba = boot_slopes(t, ser["cdh_spi"], idx)
                sb, bb = boot_slopes(t, ser["cdh_spei"], idx)
                gap_b = bb - ba
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio_b = bb / ba
                okr = ba > 0
                mkd = C.mk_hamed_rao((ser["cdh_spei"] - ser["cdh_spi"])[:, None])
                rec = {"benchmark_pair": name, "product": vname, "period": f"{by0}-{by1}", "region": reg,
                       "n_cells": int(ok.sum()),
                       "slope_cdh_spi": sa, "slope_cdh_spei": sb, "ratio_spei_to_spi": sb / sa if sa else np.nan,
                       "ratio_ci_lo": float(np.percentile(ratio_b[okr], 2.5)) if okr.mean() > 0.95 else np.nan,
                       "ratio_ci_hi": float(np.percentile(ratio_b[okr], 97.5)) if okr.mean() > 0.95 else np.nan,
                       "pct_boot_spi_slope_le_0": float(100 * (1 - okr.mean())),
                       "gap": sb - sa, "gap_ci_lo": float(np.percentile(gap_b, 2.5)),
                       "gap_ci_hi": float(np.percentile(gap_b, 97.5)), "p_mk_gap": float(mkd["p"][0]),
                       "mean_cdh_spi": float(ser["cdh_spi"].mean()), "mean_cdh_spei": float(ser["cdh_spei"].mean())}
                for k in ("hot", "dry_spi", "dry_spei", "pet_warm", "pr_warm", "tx_warm", "tn_warm"):
                    rec[f"slope_{k}"] = float(C.ols_slope(ser[k][:, None], t)[0] * 10)
                # paired difference to E-OBS (same resamples, so the bootstrap
                # keeps the year-to-year correlation between the products)
                if vname == "E-OBS":
                    ref_gap[reg] = (sb - sa, gap_b)
                elif reg in ref_gap:
                    g0, g0b = ref_gap[reg]
                    rec["gap_minus_eobs"] = (sb - sa) - g0
                    rec["gap_minus_eobs_ci_lo"] = float(np.percentile(gap_b - g0b, 2.5))
                    rec["gap_minus_eobs_ci_hi"] = float(np.percentile(gap_b - g0b, 97.5))
                rows.append(rec)
            log.info("amplification %s / %s done", name, vname)
    df = pd.DataFrame(rows)
    df.to_csv(VAL / out_name, index=False)
    return df


# ----------------------------------------------------------------- D3
def d3_excluded_cells():
    with netCDF4.Dataset(PROC / "masks.nc") as m:
        dom = m["domain"][:].astype(bool)
        elev = np.asarray(m["elevation"][:], float)
        reg = np.asarray(m["regime"][:])
        dd = np.asarray(m["dominant_district"][:])
        codes = m.district_codes.split(",")
        area = np.asarray(m["cell_area_km2"][:], float)
        lat = np.asarray(m["latitude"][:], float)
        lon = np.asarray(m["longitude"][:], float)
    with netCDF4.Dataset(PROC / "monthly_eobs.nc") as ds:
        if "has_data" in ds.variables:          # E-OBS land-sea mask (cells with any value)
            land = np.asarray(ds["has_data"][:]).astype(bool)
        else:
            land = np.isfinite(np.asarray(ds["tx"][:], float)).any(axis=0)
    pad = np.pad(land, 1, constant_values=False)
    sea_nb = np.zeros_like(land)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            if a or b:
                sea_nb |= ~pad[1 + a:1 + a + land.shape[0], 1 + b:1 + b + land.shape[1]]
    coastal = dom & sea_nb
    with netCDF4.Dataset(PROC / "pm_cells.nc") as ds:
        pmc = np.asarray(ds["pm_complete"][:], float)
    pm_excl = dom & (pmc == 0)
    reasons = pm_reasons(dom, lat, lon)
    bits_p = VAL / "screen_bits_Iberia01.npy"
    ib_bits = np.load(bits_p) if bits_p.exists() else np.where(np.load(VAL / "screen_map_Iberia01.npy") == 1, 8, 0)
    ib_bits = np.where(dom, np.nan_to_num(ib_bits), 0).astype(int)
    ib_excl = ib_bits > 0
    band = np.where(elev < 500, "<500 m", np.where(elev < 1000, "500-1000 m", ">=1000 m"))
    regname = np.array(REGIMES)[np.clip(reg.astype(int), 0, len(REGIMES) - 1)]
    distname = np.array(codes)[np.clip(dd.astype(int), 0, len(codes) - 1)]
    cells = pd.DataFrame({"lat": np.repeat(lat, lon.size), "lon": np.tile(lon, lat.size),
                          "domain": dom.ravel(), "district": distname.ravel(), "regime": regname.ravel(),
                          "elev_band": band.ravel(), "elevation_m": elev.ravel(), "coastal": coastal.ravel(),
                          "area_km2": area.ravel(), "pm_excluded": pm_excl.ravel(),
                          "pm_reason_bits": reasons["bits"].ravel(),
                          "pm_failing_months_qq": reasons["qq"].ravel(), "pm_failing_months_hu": reasons["hu"].ravel(),
                          "pm_failing_months_fg": reasons["fg"].ravel(), "pm_failing_months_txtn": reasons["txtn"].ravel(),
                          "pm_failing_months_any": reasons["any"].ravel(),
                          "iberia01_screen_bits": ib_bits.ravel(), "iberia01_excluded": ib_excl.ravel()})
    cells = cells[cells.domain].drop(columns="domain")
    cells.to_csv(VAL / "diag_excluded_cells.csv", index=False)
    ndom = len(cells)
    adom = cells.area_km2.sum()
    out = {"n_domain_cells": int(ndom), "domain_area_km2": float(adom),
           "coastal_definition": "domain cell with at least one of its 8 neighbours outside the E-OBS land-sea mask",
           "pct_domain_cells_coastal": float(100 * cells.coastal.mean())}
    tables = []
    for flag, lab in (("pm_excluded", "Penman-Monteith"), ("iberia01_excluded", "Iberia01")):
        x = cells[cells[flag]]
        out[lab] = {"n_cells": int(len(x)), "pct_domain_cells": float(100 * len(x) / ndom),
                    "pct_domain_area": float(100 * x.area_km2.sum() / adom),
                    "pct_coastal": float(100 * x.coastal.mean()) if len(x) else np.nan,
                    "median_elevation_m": float(x.elevation_m.median()) if len(x) else np.nan}
        for col in ("regime", "district", "elev_band"):
            g = cells.groupby(col)
            t = pd.DataFrame({"n_domain": g.size(), "n_excluded": g[flag].sum()})
            t["pct_of_group"] = 100 * t.n_excluded / t.n_domain
            t["pct_of_excluded"] = 100 * t.n_excluded / max(len(x), 1)
            t = t.reset_index().rename(columns={col: "group"})
            t.insert(0, "grouping", col)
            t.insert(0, "exclusion", lab)
            tables.append(t)
    pm = cells[cells.pm_excluded]
    b = pm.pm_reason_bits
    out["Penman-Monteith"]["reason_counts"] = {
        "radiation_qq_only": int((b == 1).sum()), "humidity_hu_only": int((b == 2).sum()),
        "wind_fg_only": int((b == 4).sum()), "temperature_only": int((b == 8).sum()),
        "several_inputs": int(((b > 0) & ~np.isin(b, [1, 2, 4, 8])).sum()),
        "no_single_input_over_threshold": int((b == 0).sum()),
        "with_any_qq_failing_month": int(((b & 1) > 0).sum()), "with_any_hu_failing_month": int(((b & 2) > 0).sum()),
        "with_any_fg_failing_month": int(((b & 4) > 0).sum())}
    out["Penman-Monteith"]["median_failing_months_qq"] = float(pm.pm_failing_months_qq.median()) if len(pm) else np.nan
    out["Penman-Monteith"]["median_failing_months_any"] = float(pm.pm_failing_months_any.median()) if len(pm) else np.nan
    out["Penman-Monteith"]["failing_month_rule"] = (f"a month fails when more than {cfg['qc']['max_missing_days_per_month']} "
                                                    "days lack a value of that input; a cell is excluded when any month "
                                                    f"of {cfg['period']['pm_start'][:4]}-{cfg['period']['pm_end'][:4]} fails "
                                                    "(after the two leading months of SPEI-3)")
    ib = cells[cells.iberia01_excluded].iberia01_screen_bits
    out["Iberia01"]["variable_counts"] = {"P_only": int((ib == 1).sum()), "Tmax_only": int((ib == 2).sum()),
                                          "Tmin_only": int((ib == 4).sum()),
                                          "several": int(((ib > 0) & ~np.isin(ib, [1, 2, 4])).sum())}
    tab = pd.concat(tables, ignore_index=True)
    tab.to_csv(VAL / "diag_excluded_cells_summary.csv", index=False)
    return out, tab


def pm_reasons(dom, lat, lon):
    """Per cell, number of months (pm_start-pm_end) in which each Penman-Monteith
    input lacks more than the allowed number of days, and a bit code of the
    inputs with at least one failing month (1 qq, 2 hu, 4 fg, 8 tx/tn)."""
    E = C.path(cfg["paths"]["eobs_dir"])
    files = cfg["eobs"]["files"]
    start = np.datetime64(cfg["period"]["pm_start"])
    end = np.datetime64(cfg["period"]["pm_end"])
    t0 = int((start - np.datetime64("1950-01-01")).astype(int))
    t1 = int((end - np.datetime64("1950-01-01")).astype(int)) + 1
    dates = start + np.arange(t1 - t0)
    midx = dates.astype("datetime64[M]").astype(int) - int(start.astype("datetime64[M]").astype(int))
    nmon = int(midx.max()) + 1
    cells = np.flatnonzero(dom.reshape(-1))
    miss = {}
    for v in ("qq", "hu", "fg", "tx", "tn"):
        cnt = np.zeros((nmon, cells.size))
        with netCDF4.Dataset(E / files[v]) as ds:
            var = ds["data"]
            var.set_auto_maskandscale(False)
            fv = getattr(var, "_FillValue", -9999)
            tv0 = int(ds["time"][0])
            a, b = t0 - tv0, t1 - tv0
            for i in range(a, b, 1500):
                j = min(b, i + 1500)
                blk = var[i:j].reshape(j - i, -1)[:, cells]
                bad = (~(blk > -9990)) if blk.dtype.kind == "f" else (blk == fv)
                np.add.at(cnt, midx[i - a:j - a], bad)
        miss[v] = cnt
        log.info("PM input completeness %s read", v)
    lim = cfg["qc"]["max_missing_days_per_month"]
    # union of missing days is what removes a month; compute it exactly
    fail = {k: (miss[k] > lim) for k in ("qq", "hu", "fg")}
    fail["txtn"] = (miss["tx"] > lim) | (miss["tn"] > lim)
    out = {}
    shape = dom.shape
    for k, f in fail.items():
        full = np.zeros(dom.size)
        full[cells] = f[2:].sum(0)            # skip the two leading months of SPEI-3
        out[k] = full.reshape(shape).astype(int)
    bits = np.zeros(dom.size, int)
    for j, k in enumerate(("qq", "hu", "fg", "txtn")):
        bits[cells] |= (fail[k][2:].any(0)).astype(int) << j
    out["bits"] = bits.reshape(shape)
    out["any"] = (out["qq"] + out["hu"] + out["fg"] + out["txtn"])
    return out


# ----------------------------------------------------------------- report
def fmt(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def write_markdown(rep, amp, tab):
    L = ["# Phase 1 diagnostics (requested at the audit gate)", "",
         "Generated by `02_scripts/06b_benchmark_diagnostics.py`; every number below is read from "
         "`logs/06b_diagnostics_report.json` and `04_validation/diag_*.csv`.", ""]
    sp = rep["rocio_span"]
    L += ["## ROCIO_IBEB temporal span (read from the files)", "",
          "| Variable | Files | Version attribute | First day | Last day | Days | Missing days |",
          "|---|---:|---|---|---|---:|---:|"]
    for k, lab in (("pr", "Precipitation"), ("tx", "Tmax"), ("tn", "Tmin")):
        s = sp[k]
        L.append(f"| {lab} | {s['n_files']} | {s['product_version_attribute']} | {s['first_day']} | {s['last_day']} | "
                 f"{s['n_days']} | {s['n_missing_days']} |")
    L += ["", "Precipitation day D is the 07-07 accumulation starting on day D (AEMET README).", ""]
    d1 = rep["d1"]
    L += ["## D1. Tmax and Tmin trends at the trend-eligible station locations, 1951-2022", "",
          f"Rule: {d1['point_rule']}. {d1['masking']}. Median distance station to ROCIO point "
          f"{fmt(d1['median_rocio_distance_km'], 1)} km (max {fmt(d1['max_rocio_distance_km'], 1)} km); "
          f"station to E-OBS cell centre {fmt(d1['median_eobs_centre_distance_km'], 1)} km.", "",
          "| Variable | Stations | Station median | E-OBS median | ROCIO median | E-OBS - station (p) | ROCIO - station (p) | E-OBS - ROCIO (p) | r(station, E-OBS) | r(station, ROCIO) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, lab in (("tx", "Tmax"), ("tn", "Tmin")):
        for sub, slab in (("all", ", trend-eligible 1951-2022 (>= 80 % of seasons)"),
                          ("all_relaxed", ", >= 2/3 of seasons"),
                          ("homogeneous_longterm", ", homogeneous long-term anchors")):
            r = d1.get(f"{k}.{sub}")
            if not r:
                continue
            L.append(f"| {lab}{slab} | {r['n_stations']} | {fmt(r['median_station'])} | {fmt(r['median_eobs'])} | "
                     f"{fmt(r['median_rocio'])} | {fmt(r['median_eobs_minus_station'])} ({fmt(r['wilcoxon_p_eobs_minus_station'], 3)}) | "
                     f"{fmt(r['median_rocio_minus_station'])} ({fmt(r['wilcoxon_p_rocio_minus_station'], 3)}) | "
                     f"{fmt(r['median_eobs_minus_rocio'])} ({fmt(r['wilcoxon_p_eobs_minus_rocio'], 3)}) | "
                     f"{fmt(r['r_station_eobs'], 2)} | {fmt(r['r_station_rocio'], 2)} |")
    L += ["", "Trends in °C per decade (OLS of Apr-Sep anomaly means); p from the Wilcoxon signed-rank test of the paired "
          "differences; r = correlation of the station trends with the gridded trends across stations.", ""]
    for k, lab in (("tx", "Tmax"), ("tn", "Tmin")):
        a = d1[f"{k}.median_rocio_minus_station_series"]
        b = d1[f"{k}.median_eobs_minus_station_series"]
        L.append(f"- {lab}: median monthly anomaly correlation with the station {fmt(d1[f'{k}.median_monthly_anom_r_station_rocio'], 3)} "
                 f"(ROCIO point) and {fmt(d1[f'{k}.median_monthly_anom_r_station_eobs'], 3)} (E-OBS cell). Median ROCIO-minus-station "
                 f"Apr-Sep anomaly: {fmt(a['mean_1951_1980'], 2)} °C in 1951-1980 and {fmt(a['mean_1993_2022'], 2)} °C in 1993-2022 "
                 f"(slope {fmt(a['slope_per_decade'])} °C per decade, Pettitt change {a['pettitt_year']}, p = {fmt(a['pettitt_p'], 4)}); "
                 f"E-OBS-minus-station: {fmt(b['mean_1951_1980'], 2)} and {fmt(b['mean_1993_2022'], 2)} °C "
                 f"(slope {fmt(b['slope_per_decade'])}, p = {fmt(b['pettitt_p'], 4)}).")
    L += ["", "## D2. Evaporative amplification in the benchmarks (mainland, identical cells and years)", "",
          "| Pair | Product | Period | Cells | CDH-SPI | CDH-SPEI | Ratio [95% CI] | Gap [95% CI] | p (MK, gap) | Gap minus E-OBS [95% CI] | Tmax | PET Apr-Sep (mm) |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    m = amp[amp.region == "Spain_mainland"]
    for _, r in m.iterrows():
        gm = ("-" if not np.isfinite(r.get("gap_minus_eobs", np.nan)) else
              f"{fmt(r.gap_minus_eobs)} [{fmt(r.gap_minus_eobs_ci_lo)}, {fmt(r.gap_minus_eobs_ci_hi)}]")
        L.append(f"| {r.benchmark_pair} | {r['product']} | {r.period} | {r.n_cells} | {fmt(r.slope_cdh_spi)} | {fmt(r.slope_cdh_spei)} | "
                 f"{fmt(r.ratio_spei_to_spi, 2)} [{fmt(r.ratio_ci_lo, 2)}, {fmt(r.ratio_ci_hi, 2)}] | "
                 f"{fmt(r.gap)} [{fmt(r.gap_ci_lo)}, {fmt(r.gap_ci_hi)}] | {fmt(r.p_mk_gap, 4)} | {gm} | "
                 f"{fmt(r.slope_tx_warm)} | {fmt(r.slope_pet_warm, 1)} |")
    L += ["", "Slopes per decade (CDH in months per Apr-Sep season, Tmax in °C, PET in mm). Ratio and gap CIs: moving-block "
          f"bootstrap of residuals ({TR['bootstrap_n']} resamples, {TR['bootstrap_block_years']}-year blocks), the same "
          "resamples for every product of a period, so 'gap minus E-OBS' is a paired comparison. Indices are recomputed "
          "for each product on the common period, so the E-OBS rows differ slightly from the 1951-2025 headline.", ""]
    rg = amp[amp.region.str.startswith("regime_") & amp["product"].isin(["E-OBS", "ROCIO_IBEB", "Iberia01"])]
    if len(rg):
        L += ["Regimes:", "", "| Pair | Product | Regime | CDH-SPI | CDH-SPEI | Ratio | Gap [95% CI] |", "|---|---|---|---:|---:|---:|---:|"]
        for _, r in rg.iterrows():
            L.append(f"| {r.benchmark_pair} | {r['product']} | {r.region.replace('regime_', '')} | {fmt(r.slope_cdh_spi)} | "
                     f"{fmt(r.slope_cdh_spei)} | {fmt(r.ratio_spei_to_spi, 2)} | {fmt(r.gap)} [{fmt(r.gap_ci_lo)}, {fmt(r.gap_ci_hi)}] |")
        L.append("")
    d3 = rep["d3"]
    L += ["## D3. Excluded cells", "",
          f"Domain: {d3['n_domain_cells']} cells; {fmt(d3['pct_domain_cells_coastal'], 1)} % coastal ({d3['coastal_definition']}).", "",
          "| Exclusion | Cells | % of domain cells | % of domain area | % coastal | Median elevation (m) |",
          "|---|---:|---:|---:|---:|---:|"]
    for lab in ("Penman-Monteith", "Iberia01"):
        r = d3[lab]
        L.append(f"| {lab} | {r['n_cells']} | {fmt(r['pct_domain_cells'], 1)} | {fmt(r['pct_domain_area'], 1)} | "
                 f"{fmt(r['pct_coastal'], 1)} | {fmt(r['median_elevation_m'], 0)} |")
    rc = d3["Penman-Monteith"]["reason_counts"]
    L += ["", f"Penman-Monteith exclusions by input ({d3['Penman-Monteith']['failing_month_rule']}): "
          + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in rc.items()) + ".",
          "Iberia01 screened cells by variable: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in d3["Iberia01"]["variable_counts"].items()) + ".", ""]
    for lab in ("Penman-Monteith", "Iberia01"):
        t = tab[(tab.exclusion == lab) & (tab.grouping.isin(["regime", "elev_band"]))]
        L += [f"{lab} exclusions by regime and elevation band:", "",
              "| Grouping | Group | Domain cells | Excluded | % of group | % of excluded |", "|---|---|---:|---:|---:|---:|"]
        for _, r in t.iterrows():
            L.append(f"| {r.grouping} | {r.group} | {r.n_domain} | {r.n_excluded} | {fmt(r.pct_of_group, 1)} | {fmt(r.pct_of_excluded, 1)} |")
        L.append("")
    L.append("District breakdown: `04_validation/diag_excluded_cells_summary.csv`; per-cell table: `04_validation/diag_excluded_cells.csv`; map: Figure S11.")
    (TAB / "PHASE1_DIAGNOSTICS.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    d1, span = d1_station_trends()
    log.info("D1 done")
    amp = d2_amplification()
    amp_u = d2_amplification([("Iberia01", VAL / "iberia01_monthly_eobsgrid.nc", None)],
                             "diag_amplification_iberia01_unscreened.csv")
    log.info("D2 done (with the unscreened Iberia01 sensitivity run)")
    d3, tab = d3_excluded_cells()
    log.info("D3 done")
    rep = {"rocio_span": span, "d1": d1,
           "d2": amp[amp.region == "Spain_mainland"].to_dict(orient="records"),
           "d2_iberia01_unscreened": amp_u[amp_u.region.isin(["Spain_mainland"] + [f"regime_{r}" for r in
                                                                                  cfg["domain"]["regimes"]])
                                           ].to_dict(orient="records"),
           "d3": d3}
    C.save_json(rep, C.path("logs/06b_diagnostics_report.json"))
    write_markdown(rep, amp, tab)
    log.info("diagnostics written")


if __name__ == "__main__":
    main()
