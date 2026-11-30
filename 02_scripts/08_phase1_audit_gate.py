#!/usr/bin/env python3
"""Step 08: Phase 1 -> Phase 2 audit gate.

Re-computes or re-reads every quantity needed for the six protocol
assertions and writes 03_outputs/tables/PHASE1_AUDIT_REPORT.md. Exit code 0
only when every assertion passes; any failure blocks Phase 2.

  1. no NaN/Inf in masked mainland outputs (gridded files over domain cells,
     regional tables, metrics_master.json)
  2. land area of every district within +/-1 % of the MITECO official
     terrestrial area (AreaRBDExc), tested on the MITECO land polygons
     (district minus coastal water bodies); the land coverage of valid E-OBS
     cells is reported beside it, separately, and E-OBS weights are not rescaled
  3. no summer P25 = 0 artefact in the SPI/SPEI definitions (recomputed here
     from monthly P, independent of step 03)
  4. copula decomposition closes to < 1e-6 in every district and index
  5. lag-0 anomaly correlation >> lag +/-1 in every station-to-grid
     consistency check (monthly: lag 0 is the maximum and exceeds both lags by
     >= 0.2; daily: lag 0 is the maximum and exceeds both lags by >= 0.1).
     Most of these stations also enter E-OBS, so this tests gridding and dating,
     not independent skill; cross-product validation uses ROCIO_IBEB and Iberia01
  6. all main and SI figures present as PDF + SVG + PNG, readable, and
     visually inspected (logs/figure_inspection.json; the PNG hash recorded
     at inspection must match the current file and no open issue may remain)
"""
import hashlib
import json
import math
import sys
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

cfg = C.load_config()
log = C.get_logger("08_phase1_audit_gate")
PROC = C.path(cfg["paths"]["processed"])
TAB = C.path(cfg["paths"]["tables"])
FIG = C.path(cfg["paths"]["figures"])
VAL = C.path(cfg["paths"]["validation"])
Y0 = int(cfg["period"]["start"][:4])
Y1 = int(cfg["period"]["end"][:4])
MAIN_FIGS = ["Fig1_study_domain", "Fig2_cdh_spi_vs_spei", "Fig3_evaporative_gap",
             "Fig4_preconditioning_day_night", "Fig5_driver_decomposition", "Fig6_observational_audit"]
SI_FIGS = ["FigS1_hot_dry_months", "FigS2_warm_season_climate", "FigS3_precip_and_tropical_nights",
           "FigS4_nocturnal_and_heatwaves", "FigS5_precond_and_pet_sensitivity", "FigS6_zero_precip_mask",
           "FigS7_threshold_sensitivity", "FigS8_copula_components_spi", "FigS9_district_series",
           "FigS10_validation_skill", "FigS11_excluded_cells", "FigS12_benchmark_diagnostics"]


def domain():
    with netCDF4.Dataset(PROC / "masks.nc") as m:
        return m["domain"][:].astype(bool)


# ------------------------------------------------------------------ 1
def a1_no_nan(dom):
    """Leading months of an accumulation (k-1 for SPI-k/SPEI-k) and the
    pre-1980 part of the Penman-Monteith file are undefined by construction
    and are excluded; everything else over domain cells must be finite."""
    out = {"files": {}, "tables": {}}
    lead = {"spi3": 2, "spei3": 2, "spei3_da": 2, "spi6": 5, "spei6": 5, "spei6_da": 5,
            "spi7": 6, "spei7": 6, "spei7_da": 6}
    bad_total = 0
    # Penman-Monteith cross-check: defined only over period.pm_start-pm_end and only
    # where E-OBS radiation is complete; those cells are excluded by design and counted
    pm_ok = None
    pp = PROC / "indices_pm.nc"
    if pp.exists():
        with netCDF4.Dataset(pp) as ds:
            i0 = (int(cfg["period"]["pm_start"][:4]) - Y0) * 12
            i1 = (int(cfg["period"]["pm_end"][:4]) - Y0 + 1) * 12
            pet = np.ma.filled(np.ma.asarray(ds["pet_pm"][i0:i1], dtype=float), np.nan)
        pm_ok = np.isfinite(pet).all(axis=0) & dom
        out["pm_cells_excluded_incomplete_radiation"] = int((dom & ~pm_ok).sum())
    for f in ("monthly_eobs.nc", "indices.nc", "compound_annual.nc", "cell_trends.nc", "copula_cells.nc",
              "indices_pm.nc", "pm_cells.nc"):
        p = PROC / f
        if not p.exists():
            out["files"][f] = "missing"
            if f not in ("indices_pm.nc", "pm_cells.nc"):
                bad_total += 1
            continue
        res = {}
        with netCDF4.Dataset(p) as ds:
            for k, v in ds.variables.items():
                if v.ndim < 2 or v.shape[-2:] != dom.shape:
                    continue
                if k in ("qc_ok", "domain"):
                    continue
                x = np.ma.filled(np.ma.asarray(v[:], dtype=float), np.nan)
                x = x[..., pm_ok if f in ("indices_pm.nc", "pm_cells.nc") else dom]
                if f == "indices_pm.nc":
                    i0 = (int(cfg["period"]["pm_start"][:4]) - Y0) * 12
                    i1 = (int(cfg["period"]["pm_end"][:4]) - Y0 + 1) * 12
                    if k.startswith("spei"):
                        i0 += int(k[4]) - 1          # spei3_pm -> 2 leading months, etc.
                    x = x[i0:i1]
                elif k in lead and x.ndim == 2:
                    x = x[lead[k]:]
                n_bad = int((~np.isfinite(x)).sum())
                if n_bad:
                    res[k] = n_bad
                    bad_total += n_bad
        out["files"][f] = res or "ok"
    # quantities that do not exist for an index by construction (the P/PET split
    # and the PET counterfactuals are defined for SPEI only)
    na_by_design = {"copula_decomposition.csv": ["dP", "dPET"],
                    "counterfactual_trends.csv": ["slope_noPET", "p_noPET", "slope_noTPPET", "p_noTPPET", "contrib_PET"]}
    for f in ("regional_trends.csv", "amplification_gap.csv", "copula_decomposition.csv", "counterfactual_trends.csv",
              "regional_annual_series.csv"):
        d = pd.read_csv(TAB / f)
        if f in na_by_design:
            spi = d["index"] == "CDH-SPI"
            if d.loc[spi, na_by_design[f]].notna().any().any():
                bad_total += 1                    # SPI rows must not carry SPEI-only values
            d.loc[spi, na_by_design[f]] = 0.0
        num = d.select_dtypes("number")
        # change-point / GAM diagnostics may legitimately be undefined for an all-zero series
        allowed = [c for c in num.columns if c.startswith(("pettitt", "gam_", "p_slope_change", "slope_change",
                                                           "poisson", "p_poisson", "ratio_"))]
        core = num.drop(columns=allowed)
        n_bad = int((~np.isfinite(core.to_numpy(float))).sum())
        out["tables"][f] = n_bad
        bad_total += n_bad
    mm = TAB / "metrics_master.json"
    if mm.exists():
        txt = mm.read_text()
        n_bad = txt.count("NaN") + txt.count("Infinity")
        out["tables"]["metrics_master.json"] = n_bad
        bad_total += n_bad
    else:
        out["tables"]["metrics_master.json"] = "missing"
        bad_total += 1
    return bad_total == 0, out


# ------------------------------------------------------------------ 2
def a2_land_area():
    """(a) MITECO land polygons (district minus coastal water bodies) against
    AreaRBDExc: the assertion. (b) land area of each district inside valid
    E-OBS cells, i.e. what the area weights actually cover: reported, never
    rescaled. The previous grid-based offset is decomposed into coastal water
    inside valid cells (+) and land inside cells without valid E-OBS data (-)."""
    rep = json.loads(C.path("logs/01_qc_report.json").read_text())["masks"]
    dist = rep["districts"]
    if "land_polygon_km2" not in dist[0]:
        # without the coastal-water polygons only the earlier check is possible; its offset is split into
        # the polygon area inside valid E-OBS cells and inside cells the E-OBS land-sea mask treats as sea
        rows = []
        for d in dist:
            w = d["official_total_km2"] - d["official_land_km2"]
            rows.append({"code": d["code"], "AreaRBD_km2": f"{d['official_total_km2']:.1f}",
                         "AreaRBDExc_km2": f"{d['official_land_km2']:.1f}", "coastal_waters_official_km2": f"{w:.1f}",
                         "polygon_in_valid_cells_km2": f"{d['grid_valid_cells_km2']:.1f}",
                         "polygon_in_eobs_sea_cells_km2": f"{d.get('grid_eobs_sea_cells_km2', float('nan')):.1f}",
                         "polygon_in_qc_failed_cells_km2": f"{d.get('grid_qcfail_cells_km2', float('nan')):.1f}",
                         "polygon_closure_pct": f"{100 * d['rel_diff_geometry']:+.1e}",
                         "offset_km2": f"{d['grid_valid_cells_km2'] - d['official_land_km2']:+.1f}",
                         "offset_pct": f"{100 * d['rel_diff_land']:+.3f}", "pass": abs(d["rel_diff_land"]) <= 0.01})
        df = pd.DataFrame(rows)
        return bool(df["pass"].all()), df, None
    ra, rb = [], []
    for d in dist:
        rel = d["land_polygon_km2"] / d["official_land_km2"] - 1
        ra.append({"code": d["code"], "name": d["name"], "AreaRBD_km2": f"{d['official_total_km2']:.2f}",
                   "AreaRBDExc_km2": f"{d['official_land_km2']:.2f}",
                   "coastal_water_removed_km2": f"{d['coastal_water_km2']:.2f}",
                   "land_polygon_km2": f"{d['land_polygon_km2']:.2f}", "closure_pct": f"{100 * rel:+.4f}",
                   "pass": abs(rel) <= 0.01})
        old = d["grid_valid_cells_km2"] / d["official_land_km2"] - 1
        rb.append({"code": d["code"], "land_polygon_km2": f"{d['land_polygon_km2']:.1f}",
                   "land_in_valid_eobs_km2": f"{d['land_valid_cells_km2']:.1f}",
                   "coverage_pct": f"{100 * d['land_coverage_valid']:.2f}",
                   "land_in_eobs_sea_cells_km2": f"{d['land_nodata_cells_km2']:.1f}",
                   "land_in_qc_failed_cells_km2": f"{d['land_qcfail_cells_km2']:.1f}",
                   "previous_offset_pct": f"{100 * old:+.3f}",
                   "coastal_water_in_valid_cells_km2": f"{d['water_valid_cells_km2']:.1f}"})
    da, db = pd.DataFrame(ra), pd.DataFrame(rb)
    return bool(da["pass"].all()), da, db


# ------------------------------------------------------------------ 3
def a3_zero_precip(dom):
    """Recompute 3-month warm-season totals from monthly P and check that every
    cell-month treated as evaluable has P25 > 0 and a zero fraction below
    Phi(-1) = 0.1587, so SPI-3 <= -1 is attainable at its nominal frequency.
    April 6- and 7-month totals (Pre-CDH) are checked the same way. SPEI uses
    P - PET, which has no point mass at zero; its fits must all succeed."""
    with netCDF4.Dataset(PROC / "monthly_eobs.nc") as ds:
        nt = ds.dimensions["time"].size
        P = np.asarray(ds["pr"][:].reshape(nt, -1), float)
    fl = np.load(PROC / "compound_monthly_flags.npz")
    cells = fl["cells"]
    ev = fl["evaluable"]                          # (12, cells)
    P = P[:, cells]
    years, months = C.month_index(Y0, Y1)
    indom = dom.reshape(-1)[cells]
    out = {}
    ok = True
    for k, mlist in ((3, cfg["compound"]["warm_season"]), (6, [cfg["compound"]["precond_month"]]),
                     (7, [cfg["compound"]["precond_month"]])):
        acc = C.rolling_sum(P, k)
        n_p25_zero_eval = 0
        n_q_eval = 0
        n_p25_zero_any = 0
        for m in mlist:
            x = acc[months == m]
            x = x[np.isfinite(x).all(axis=1)]
            p25 = np.percentile(x, 25, axis=0)
            q = (x == 0).mean(axis=0)
            evm = ev[m - 1] if k == 3 else np.ones(cells.size, bool)
            n_p25_zero_any += int(((p25 == 0) & indom).sum())
            n_p25_zero_eval += int(((p25 == 0) & evm & indom).sum())
            n_q_eval += int(((q >= 0.1587) & evm & indom).sum())
        out[f"P{k}"] = {"months": mlist, "cellmonths_P25_zero_all": n_p25_zero_any,
                        "cellmonths_P25_zero_evaluable": n_p25_zero_eval,
                        "cellmonths_q_ge_0.1587_evaluable": n_q_eval}
        ok &= (n_p25_zero_eval == 0) and (n_q_eval == 0)
    with netCDF4.Dataset(PROC / "indices.nc") as ds:
        nt = ds.dimensions["time"].size
        for k in ("spei3", "spei6", "spei7"):
            s = np.asarray(ds[k][:].reshape(nt, -1)[:, cells], float)[int(k[-1]) - 1:]
            n_nan = int((~np.isfinite(s[:, indom])).sum())
            out[f"{k}_undefined_values"] = n_nan
            ok &= n_nan == 0
    rep = json.loads(C.path("logs/03_compound_report.json").read_text())
    out["step03_remaining_P25_zero_in_evaluable_spi3"] = rep.get("remaining_P25_zero_in_evaluable_spi3")
    out["step03_non_evaluable_cellmonths_warm"] = rep.get("non_evaluable_cellmonths_domain_warm")
    return bool(ok), out


# ------------------------------------------------------------------ 4
def a4_closure():
    tol = cfg["copula"]["closure_tolerance"]
    d = pd.read_csv(TAB / "copula_decomposition.csv")
    res = (d["dD"] + d["dT"] + d["dC"] + d["I"] - d["total"]).abs()
    sp = d[d["index"] == "CDH-SPEI"]
    res_dp = (sp["dP"] + sp["dPET"] - sp["dD"]).abs()
    chk = pd.read_csv(TAB / "copula_closure_check.csv")
    regions = sorted(set(d.region))
    out = {"n_rows": int(len(d)), "regions": len(regions), "max_abs_residual_recomputed": float(res.max()),
           "max_abs_residual_cellwise_check": float(chk["abs_residual"].max()),
           "max_abs_residual_dP_plus_dPET_vs_dD": float(res_dp.max()), "tolerance": tol}
    ok = (res.max() < tol) and (chk["abs_residual"].max() < tol) and bool(chk["pass"].all()) and (res_dp.max() < tol)
    return bool(ok), out


# ------------------------------------------------------------------ 5
def a5_lags():
    st = pd.read_csv(VAL / "station_matchups.csv")
    rows = []
    ok = True
    for k in ("pr", "tx", "tn"):
        m0, mm, mp = st[f"{k}_anom_r_lag0"], st[f"{k}_anom_r_lagm1"], st[f"{k}_anom_r_lagp1"]
        g = m0.notna()
        dm = (m0 - np.maximum(mm, mp))[g]
        d0, dmn, dpl = st[f"{k}_daily_r_lag0"], st[f"{k}_daily_r_lagm1"], st[f"{k}_daily_r_lagp1"]
        gd = d0.notna()
        dd = (d0 - np.maximum(dmn, dpl))[gd]
        r = {"variable": k, "stations_monthly": int(g.sum()), "monthly_lag0_median": float(m0[g].median()),
             "monthly_maxlag1_median": float(np.maximum(mm, mp)[g].median()), "monthly_min_margin": float(dm.min()),
             "monthly_fail": int((dm < 0.2).sum()), "stations_daily": int(gd.sum()),
             "daily_lag0_median": float(d0[gd].median()), "daily_maxlag1_median": float(np.maximum(dmn, dpl)[gd].median()),
             "daily_min_margin": float(dd.min()), "daily_fail": int((dd < 0.1).sum())}
        ok &= r["monthly_fail"] == 0 and r["daily_fail"] == 0 and r["stations_monthly"] > 0 and r["stations_daily"] > 0
        rows.append(r)
    vc = pd.read_csv(VAL / "validation_continuous.csv")
    grid = vc[["benchmark", "variable", "n_cells", "median_anom_r", "median_anom_r_lag_m1", "median_anom_r_lag_p1",
               "min_lag0_minus_maxlag1", "n_cells_lag0_not_max", "n_cells_lagdiff_lt_0p2"]
              + (["n_cells_screened_out"] if "n_cells_screened_out" in vc else [])]
    return bool(ok), pd.DataFrame(rows), grid


# ------------------------------------------------------------------ 6
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def a6_figures():
    insp_p = C.path("logs/figure_inspection.json")
    insp = json.loads(insp_p.read_text())["figures"] if insp_p.exists() else {}
    rows = []
    ok = True
    for name in MAIN_FIGS + SI_FIGS:
        r = {"figure": name}
        for ext in ("pdf", "svg", "png"):
            p = FIG / f"{name}.{ext}"
            good = p.exists() and p.stat().st_size > 1000
            if good and ext == "pdf":
                b = p.read_bytes()
                good = b[:5] == b"%PDF-" and b"%%EOF" in b[-1024:]
            if good and ext == "svg":
                try:
                    ET.parse(p)
                except ET.ParseError:
                    good = False
            if good and ext == "png":
                from PIL import Image
                with Image.open(p) as im:
                    dpi = im.info.get("dpi", (0, 0))[0]
                    r["png_px"] = f"{im.width}x{im.height}"
                    r["png_dpi"] = round(float(dpi))
                    good = round(float(dpi)) >= 299
            r[ext] = bool(good)
        i = insp.get(name)
        r["inspected"] = bool(i) and i.get("sha256_png") == (sha(FIG / f"{name}.png") if (FIG / f"{name}.png").exists() else None)
        r["open_issues"] = len(i.get("issues", [])) if i else None
        r["pass"] = r["pdf"] and r["svg"] and r["png"] and r["inspected"] and r["open_issues"] == 0
        ok &= r["pass"]
        rows.append(r)
    return bool(ok), pd.DataFrame(rows)


# ------------------------------------------------------------------ extra (informative)
def fdr_recheck():
    d = pd.read_csv(TAB / "regional_trends.csv")
    worst = 0.0
    for per, g in d.groupby("period"):
        q = C.bh_fdr(g["p_mk"].to_numpy(float))
        worst = max(worst, float(np.nanmax(np.abs(q - g["q_fdr"].to_numpy(float)))))
    t2 = pd.read_csv(TAB / "Table2_district_trends.csv") if (TAB / "Table2_district_trends.csv").exists() else None
    return {"max_abs_q_difference_recomputed": worst, "table2_present": t2 is not None}


def station_anchor():
    """Station tiers, from the same function that feeds Fig. 6, Table 1 and metrics_master."""
    st = pd.read_csv(VAL / "station_matchups.csv")
    p = C.path("logs/06b_diagnostics_report.json")
    d1 = json.loads(p.read_text())["d1"] if p.exists() else None
    return {"required_min_long_term": cfg["validation"]["min_stations"], **C.station_tiers(st, cfg, d1)}


def section_station_tiers():
    t = station_anchor()
    dfn = t["_definitions"]
    rows = [("Matched", f"{dfn['matched']} ({t['matched']} stations); columns: {dfn['with_series']}",
             *(t[k]["with_series"] for k in ("pr", "tx", "tn"))),
            ("Monthly anomaly r", dfn["monthly_r"], *(t[k]["monthly_r"] for k in ("pr", "tx", "tn"))),
            ("Long-term anchor", dfn["long_term_anchor"], *(t[k]["long_term_anchor"] for k in ("pr", "tx", "tn"))),
            ("Long-term anchor, homogeneous", dfn["long_term_anchor_homogeneous"],
             *(t[k]["long_term_anchor_homogeneous"] for k in ("pr", "tx", "tn"))),
            ("Trend-eligible 1951-2025", dfn["trend_eligible"], *(t[k]["trend_eligible_1951_2025"] for k in ("pr", "tx", "tn"))),
            ("Trend-eligible 1981-2025", "as above, 1981-2025 window", *(t[k]["trend_eligible_1981_2025"] for k in ("pr", "tx", "tn"))),
            ("Trend-eligible 1951-2022", "as above, ROCIO_IBEB common window (diagnostic D1)", "-",
             t["tx"].get("trend_eligible_1951_2022", "n/a"), t["tn"].get("trend_eligible_1951_2022", "n/a")),
            ("CDH skill", dfn["cdh_skill"], t["cdh_skill"], t["cdh_skill"], t["cdh_skill"])]
    L = ["## Station tiers (one definition for Fig. 6, Table 1, this report and the manuscript)", "",
         "| Tier | Definition | P | Tmax | Tmin |", "|---|---|---:|---:|---:|"]
    L += [f"| {a} | {b} | {c} | {d} | {e} |" for a, b, c, d, e in rows]
    L += ["", f"All long-term anchors are trend-eligible for 1951-2025 (anchors without a 1951-2025 trend: "
              f"P {t['pr']['long_term_anchors_not_trend_eligible']}, Tmax {t['tx']['long_term_anchors_not_trend_eligible']}, "
              f"Tmin {t['tn']['long_term_anchors_not_trend_eligible']}). Stations with all three variables as long-term "
              f"anchors: {t['long_term_anchor_all_three']}. Thresholds are read from `config/analysis_config.yml` "
              "(validation block); step 08 recomputes the long-term flag from the record span and completeness and "
              "stops on any mismatch.", ""]
    return L


def md_table(df):
    """Floats to 4 significant digits; pre-formatted strings are kept as text."""
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{v:.4g}")
    return out.to_markdown(index=False, disable_numparse=True)


def f3(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def section_land(res2):
    ok, da, db = res2
    L = ["## 2. District land areas", ""]
    if db is None:
        L += ["The MITECO coastal water bodies are not in 00_raw yet, so land polygons cannot be formed and the check "
              "below is the earlier one: district polygon (land plus coastal waters) inside valid E-OBS cells against "
              "AreaRBDExc.", "", md_table(da), "",
              "The polygons close on AreaRBD (polygon_closure_pct) and no district area lies in QC-failed cells, so "
              "AreaRBD = (area in valid cells) + (area in E-OBS sea cells) and, with AreaRBDExc = AreaRBD minus the "
              "coastal waters, offset = (coastal water inside valid E-OBS cells) - (land inside E-OBS sea cells). A "
              "negative offset therefore means that more district land falls in cells the 0.1-degree E-OBS land-sea "
              "mask treats as sea than coastal water falls in E-OBS land cells: it comes from the E-OBS coastline, not "
              "from the polygons. Splitting the two terms needs the coastal-water polygons.", ""]
        return L
    L += ["(a) Assertion: MITECO land polygons (district polygon minus the MITECO coastal water bodies, areas in "
          "EPSG:3035) against the official terrestrial area AreaRBDExc.", "", md_table(da), "",
          "(b) Reported, not asserted: land of each district that falls inside valid E-OBS cells (the area the "
          "regional weights cover; weights are never rescaled). Land outside valid cells is split into cells the "
          "E-OBS land-sea mask treats as sea (no data) and cells removed by the completeness QC. "
          "previous_offset_pct is the earlier check (district polygon including coastal waters, valid cells, vs "
          "AreaRBDExc); it equals coastal water inside valid cells minus land outside valid cells.", "",
          md_table(db), ""]
    cov = db.assign(c=db["coverage_pct"].astype(float))
    low = cov[cov.c < 99.5]
    if len(low):
        L.append("Districts with less than 99.5 % land coverage: " + ", ".join(
            f"{r.code} {r.coverage_pct} % ({r.land_in_eobs_sea_cells_km2} km² in E-OBS sea cells, "
            f"{r.land_in_qc_failed_cells_km2} km² in QC-failed cells)" for r in low.itertuples()) + ".")
        L.append("")
    return L


def section_diagnostics():
    p = C.path("logs/06b_diagnostics_report.json")
    if not p.exists():
        return ["## Diagnostics requested at the gate", "", "logs/06b_diagnostics_report.json missing.", ""]
    r = json.loads(p.read_text())
    L = ["## Diagnostics requested at the gate (2026-11-30)", "",
         "Full tables: `PHASE1_DIAGNOSTICS.md`; figures S11 and S12; data in `04_validation/diag_*.csv`.", ""]
    d1 = r["d1"]
    t = d1["tx.all"]
    tr = d1.get("tx.all_relaxed", {})
    th = d1.get("tx.homogeneous_longterm", {})
    s = d1["tx.median_rocio_minus_station_series"]
    n42 = station_anchor()["tx"]["trend_eligible_1951_2025"]
    L += ["### (i) ROCIO_IBEB Tmax trend at the trend-eligible station locations, 1951-2022", "",
          f"Of the {n42} trend-eligible Tmax stations for 1951-2025, {t['n_stations']} are also trend-eligible for "
          f"1951-2022 (at least 80 % of the 72 Apr-Sep seasons; all {tr.get('n_stations', 'n/a')} with at least two "
          f"thirds). Apr-Sep Tmax trend, median over stations "
          f"(°C per decade): station {f3(t['median_station'])}, E-OBS cell {f3(t['median_eobs'])}, ROCIO_IBEB point "
          f"{f3(t['median_rocio'])}. Paired differences: E-OBS minus station {f3(t['median_eobs_minus_station'])} "
          f"(Wilcoxon p = {f3(t['wilcoxon_p_eobs_minus_station'])}), ROCIO_IBEB minus station "
          f"{f3(t['median_rocio_minus_station'])} (p = {t['wilcoxon_p_rocio_minus_station']:.1e}). "
          f"Homogeneous long-term anchors (n = {th.get('n_stations', 'n/a')}): station {f3(th.get('median_station'))}, "
          f"E-OBS {f3(th.get('median_eobs'))}, ROCIO_IBEB {f3(th.get('median_rocio'))}. "
          f"The ROCIO_IBEB point series track the stations month to month (median anomaly r = "
          f"{f3(d1['tx.median_monthly_anom_r_station_rocio'])}), but their difference to the stations drifts from "
          f"{f3(s['mean_1951_1980'], 2)} °C (1951-1980) to {f3(s['mean_1993_2022'], 2)} °C (1993-2022), "
          f"Pettitt change {s['pettitt_year']}.", ""]
    d2 = {(x["benchmark_pair"], x["product"]): x for x in r["d2"]}
    L += ["### (ii) Evaporative amplification in the benchmarks (mainland, identical cells and years)", "",
          "| Product | Period | CDH-SPI | CDH-SPEI | Ratio [95% CI] | Gap [95% CI] | Gap minus E-OBS [95% CI] |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for key in (("ROCIO_IBEB", "E-OBS"), ("ROCIO_IBEB", "ROCIO_IBEB"), ("ROCIO_IBEB", "P E-OBS + T ROCIO_IBEB"),
                ("ROCIO_IBEB", "P ROCIO_IBEB + T E-OBS"), ("Iberia01", "E-OBS"), ("Iberia01", "Iberia01")):
        x = d2.get(key)
        if x:
            gm = (f"{f3(x['gap_minus_eobs'])} [{f3(x['gap_minus_eobs_ci_lo'])}, {f3(x['gap_minus_eobs_ci_hi'])}]"
                  if x.get("gap_minus_eobs") is not None and np.isfinite(x.get("gap_minus_eobs", np.nan)) else "-")
            L.append(f"| {x['product']} | {x['period']} | {f3(x['slope_cdh_spi'])} | {f3(x['slope_cdh_spei'])} | "
                     f"{f3(x['ratio_spei_to_spi'], 2)} [{f3(x['ratio_ci_lo'], 2)}, {f3(x['ratio_ci_hi'], 2)}] | "
                     f"{f3(x['gap'])} [{f3(x['gap_ci_lo'])}, {f3(x['gap_ci_hi'])}] | {gm} |")
    L += ["", "Trends in months per Apr-Sep season per decade; 95 % CIs from a moving-block bootstrap of residuals "
          "(the same resamples for all products of a period, so the gap difference is paired).", ""]
    e, ro = d2.get(("ROCIO_IBEB", "E-OBS")), d2.get(("ROCIO_IBEB", "ROCIO_IBEB"))
    pt, tp = d2.get(("ROCIO_IBEB", "P E-OBS + T ROCIO_IBEB")), d2.get(("ROCIO_IBEB", "P ROCIO_IBEB + T E-OBS"))
    if e and ro and pt and tp:
        L += [f"Factorial check: with E-OBS precipitation and ROCIO_IBEB temperature the gap is {f3(pt['gap'])} "
              f"(ROCIO_IBEB alone {f3(ro['gap'])}); with ROCIO_IBEB precipitation and E-OBS temperature it is "
              f"{f3(tp['gap'])} (E-OBS alone {f3(e['gap'])}). Apr-Sep Tmax trend on these cells: E-OBS "
              f"{f3(e['slope_tx_warm'])}, ROCIO_IBEB {f3(ro['slope_tx_warm'])} °C per decade; Hargreaves PET "
              f"{f3(e['slope_pet_warm'], 1)} and {f3(ro['slope_pet_warm'], 1)} mm per decade.", ""]
    d3 = r["d3"]
    pm, ib = d3["Penman-Monteith"], d3["Iberia01"]
    L += ["### Excluded cells", "",
          f"Penman-Monteith check: {pm['n_cells']} of {d3['n_domain_cells']} domain cells ({f3(pm['pct_domain_cells'], 1)} %; "
          f"{f3(pm['pct_domain_area'], 1)} % of the area) lack a complete input record; "
          f"{pm['reason_counts']['with_any_qq_failing_month']} of them have months with radiation (qq) gaps and "
          f"{pm['reason_counts']['radiation_qq_only']} have gaps in radiation only. Iberia01: {ib['n_cells']} cells "
          f"({f3(ib['pct_domain_cells'], 1)} %) screened out (" + ", ".join(
              f"{k.replace('_', ' ')} {v}" for k, v in ib["variable_counts"].items()) + "). Breakdown by district, regime "
          "and elevation band in `PHASE1_DIAGNOSTICS.md`.", ""]
    return L


def section_weight_change():
    """Headline metrics before and after the switch of the regional area
    weights from district polygons (land plus coastal waters) to district land
    (PI decision of 2026-11-30). The earlier values were saved, unchanged, in
    logs/reference_polygon_weights/ before the switch."""
    ref = C.path("logs/reference_polygon_weights")
    if not ref.exists():
        return []
    rt0, rt1 = pd.read_csv(ref / "regional_trends.csv"), pd.read_csv(TAB / "regional_trends.csv")
    ag0, ag1 = pd.read_csv(ref / "amplification_gap.csv"), pd.read_csv(TAB / "amplification_gap.csv")
    cp0, cp1 = pd.read_csv(ref / "copula_decomposition.csv"), pd.read_csv(TAB / "copula_decomposition.csv")
    pm0, pm1 = pd.read_csv(ref / "pm_comparison.csv"), pd.read_csv(TAB / "pm_comparison.csv")
    mc0, mc1 = pd.read_csv(ref / "eobs_spread_trend_uncertainty.csv"), pd.read_csv(VAL / "eobs_spread_trend_uncertainty.csv")
    vt0, vt1 = pd.read_csv(ref / "validation_trends.csv"), pd.read_csv(VAL / "validation_trends.csv")
    m0 = json.loads((ref / "metrics_master.json").read_text())
    m1 = json.loads((TAB / "metrics_master.json").read_text())
    rows = []

    def add(label, a, b, nd=4, sci=False):
        f = (lambda v: f"{v:.3e}") if sci else (lambda v: f"{v:.{nd}f}")
        fc = (lambda v: f"{v:+.2e}") if sci else (lambda v: f"{v:+.{nd}f}")
        rows.append({"metric": label, "polygon weights (previous)": f(a) if isinstance(a, float) else str(a),
                     "land weights (current)": f(b) if isinstance(b, float) else str(b),
                     "change": (fc(b - a) if isinstance(a, float) and isinstance(b, float) else
                                (f"{b - a:+d}" if isinstance(a, int) and isinstance(b, int) else ""))})

    def rtv(d, reg, idx, col, per="full"):
        r = d[(d.region == reg) & (d["index"] == idx) & (d.period == per)]
        return float(r[col].iloc[0])

    reg = "Spain_mainland"
    for idx, lab in (("cdh_spi", "CDH-SPI"), ("cdh_spei", "CDH-SPEI")):
        add(f"{lab} trend 1951-2025 (months/season/decade)", rtv(rt0, reg, idx, "slope_per_decade"),
            rtv(rt1, reg, idx, "slope_per_decade"))
        add(f"{lab} Mann-Kendall p", rtv(rt0, reg, idx, "p_mk"), rtv(rt1, reg, idx, "p_mk"), sci=True)
        add(f"{lab} BH-FDR q", rtv(rt0, reg, idx, "q_fdr"), rtv(rt1, reg, idx, "q_fdr"), sci=True)
    for per, plab in (("modern", "1981-2025"), ("recent", "1991-2025"), ("pre2022", "1951-2021")):
        add(f"CDH-SPEI trend {plab}", rtv(rt0, reg, "cdh_spei", "slope_per_decade", per),
            rtv(rt1, reg, "cdh_spei", "slope_per_decade", per))
    g0 = ag0[(ag0.region == reg) & (ag0.pair == "concurrent") & (ag0.period_key == "full")].iloc[0]
    g1 = ag1[(ag1.region == reg) & (ag1.pair == "concurrent") & (ag1.period_key == "full")].iloc[0]
    add("SPEI-SPI gap 1951-2025", float(g0.gap_per_decade), float(g1.gap_per_decade))
    add("gap 95% CI", f"[{g0.gap_ci_lo:.4f}, {g0.gap_ci_hi:.4f}]", f"[{g1.gap_ci_lo:.4f}, {g1.gap_ci_hi:.4f}]")
    add("SPEI/SPI trend ratio", float(g0.ratio_spei_to_spi), float(g1.ratio_spei_to_spi), 3)
    for c, lab in (("gam_rate_1951_1980_per_decade", "1951-1980"), ("gam_rate_1981_2000_per_decade", "1981-2000"),
                   ("gam_rate_2001_2025_per_decade", "2001-2025")):
        add(f"CDH-SPEI GAM rate {lab}", rtv(rt0, reg, "cdh_spei", c), rtv(rt1, reg, "cdh_spei", c))
    add("CDH-SPEI Pettitt change year", int(rtv(rt0, reg, "cdh_spei", "pettitt_year")),
        int(rtv(rt1, reg, "cdh_spei", "pettitt_year")))
    for idx, lab in (("pre_cdh_spei6", "Pre-CDH SPEI-6 (fraction of years)"), ("cdh_tmin", "CDH-Tmin")):
        add(f"{lab} trend 1951-2025", rtv(rt0, reg, idx, "slope_per_decade"), rtv(rt1, reg, idx, "slope_per_decade"))
    c0 = cp0[(cp0.region == reg) & (cp0["index"] == "CDH-SPEI")].iloc[0]
    c1 = cp1[(cp1.region == reg) & (cp1["index"] == "CDH-SPEI")].iloc[0]
    for k, lab in (("total", "total change"), ("dT", "ΔT"), ("dPET", "ΔPET"), ("dP", "ΔP"), ("dC", "ΔC"), ("I", "I")):
        add(f"Copula CDH-SPEI {lab} (months/season)", float(c0[k]), float(c1[k]))
    p0, p1 = pm0[pm0.region == reg].iloc[0], pm1[pm1.region == reg].iloc[0]
    add("PM check: Hargreaves CDH-SPEI trend 1980-2021", float(p0.slope_hsref), float(p1.slope_hsref))
    add("PM check: Penman-Monteith CDH-SPEI trend 1980-2021", float(p0.slope_pm), float(p1.slope_pm))
    s0 = mc0[(mc0.region == reg) & (mc0.error_model == "independent_days") & (mc0["index"] == "CDH-SPEI")].iloc[0]
    s1 = mc1[(mc1.region == reg) & (mc1.error_model == "independent_days") & (mc1["index"] == "CDH-SPEI")].iloc[0]
    add("Spread Monte Carlo CDH-SPEI 5-95 %", f"[{s0.p05:.4f}, {s0.p95:.4f}]", f"[{s1.p05:.4f}, {s1.p95:.4f}]")
    for var in ("tx", "cdh_spei"):
        v0 = vt0[(vt0.benchmark == "ROCIO_IBEB") & (vt0.variable == var) & (vt0.period == "1951-2022")].iloc[0]
        v1 = vt1[(vt1.benchmark == "ROCIO_IBEB") & (vt1.variable == var) & (vt1.period == "1951-2022")].iloc[0]
        add(f"{'Tmax' if var == 'tx' else 'CDH-SPEI'} trend 1951-2022, E-OBS / ROCIO_IBEB",
            f"{v0.domain_mean_slope_eobs:.4f} / {v0.domain_mean_slope_bench:.4f}",
            f"{v1.domain_mean_slope_eobs:.4f} / {v1.domain_mean_slope_bench:.4f}")
    add("Domain cells", int(m0["01_qc_report"]["masks"]["domain_cells"]), int(m1["01_qc_report"]["masks"]["domain_cells"]))
    add("Cells without complete Penman-Monteith inputs", int(m0["05b_pm_report"]["n_domain_cells_without_complete_pm"]),
        int(m1["05b_pm_report"]["n_domain_cells_without_complete_pm"]))
    add("Iberia01 cells screened out", int(m0["validation"]["benchmark_screening_Iberia01"]["any_flagged_cells"]),
        int(m1["validation"]["benchmark_screening_Iberia01"]["any_flagged_cells"]))
    dist = [c for c in sorted(set(rt1.region)) if c.startswith("ES")]
    dd = [(c, rtv(rt0, c, "cdh_spei", "slope_per_decade"), rtv(rt1, c, "cdh_spei", "slope_per_decade")) for c in dist]
    big = max(dd, key=lambda x: abs(x[2] - x[1]))
    add(f"Largest district change in CDH-SPEI trend ({big[0]})", big[1], big[2])
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "area_weights_comparison.csv", index=False)
    (TAB / "area_weights_comparison.md").write_text(
        "**Headline metrics with district-polygon weights (previous) and district-land weights (current), "
        "mainland Spain unless stated.**\n\n" + md_table(df) + "\n", encoding="utf-8")
    return ["## Area weights: district polygons vs district land (PI decision, 2026-11-30)", "",
            "Regional means now weight every valid E-OBS cell by the land area of the district inside it (district "
            "polygon minus MITECO coastal water bodies); coastal water no longer counts and nothing is rescaled. "
            "Previous values: the same pipeline with district-polygon weights (saved in "
            "`logs/reference_polygon_weights/`). Mainland Spain unless stated.", "", md_table(df), ""]


def section_deviations():
    p = C.path("logs/06b_diagnostics_report.json")
    span = json.loads(p.read_text())["rocio_span"] if p.exists() else {}
    sp = span.get("pr", {})
    ta = station_anchor()
    return ["## Protocol deviations approved by the PI (2026-11-30)", "",
            "1. Python instead of R.",
            "2. A 7-month October-April accumulation (SPI-7/SPEI-7 at April) added to the 6-month November-April window.",
            f"3. Penman-Monteith cross-check restricted to {cfg['period']['pm_start'][:4]}-{cfg['period']['pm_end'][:4]}, "
            "with the recovered E-OBS wind scale factor (0.01).",
            f"4. {ta['pr']['long_term_anchor']} long-term anchor stations for precipitation instead of "
            f"{cfg['validation']['min_stations']} ({ta['tx']['long_term_anchor']} for Tmax, "
            f"{ta['tn']['long_term_anchor']} for Tmin; tiers defined in the station-tier table). The ECA&D/AEMET station "
            "comparison is a station-to-grid consistency check, not independent validation, because most of these "
            "stations also enter E-OBS; cross-product validation relies on ROCIO_IBEB and Iberia01.",
            f"5. SPREAD and STEAD omitted; ROCIO_IBEB is the high-resolution national benchmark over the full overlap "
            f"period, {sp.get('first_day', 'n/a')} to {sp.get('last_day', 'n/a')} (daily; {sp.get('n_days', 'n/a')} days, "
            f"{sp.get('n_missing_days', 'n/a')} missing, for precipitation, Tmax and Tmin alike; read from the files).", ""]


def main():
    dom = domain()
    results = {}
    results[1] = a1_no_nan(dom)
    results[2] = a2_land_area()
    results[3] = a3_zero_precip(dom)
    results[4] = a4_closure()
    r5 = a5_lags()
    results[5] = (r5[0], r5[1])
    results[6] = a6_figures()
    status = "PASS" if all(v[0] for v in results.values()) else "FAIL"
    names = {1: "No NaN/Inf in masked mainland outputs",
             2: "District land area (MITECO land polygons) within +/-1 % of AreaRBDExc; E-OBS coverage reported",
             3: "No summer P25 = 0 artefacts in SPI/SPEI definitions",
             4: "Copula decomposition closure |sum - obs| < 1e-6",
             5: "Lag-0 anomaly correlation >> lag +/-1 in all station-to-grid consistency checks",
             6: "All main and SI figures rendered (PDF + SVG + PNG) and visually inspected"}
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    L = [f"# Phase 1 audit report", "", f"status = {status}", "", f"Generated {now} by `02_scripts/08_phase1_audit_gate.py`.", "",
         "| # | Assertion | Result |", "|---|---|---|"]
    for k in range(1, 7):
        L.append(f"| {k} | {names[k]} | {'PASS' if results[k][0] else 'FAIL'} |")
    L += ["", "## 1. NaN/Inf scan", "", "```", json.dumps(results[1][1], indent=1), "```", ""]
    L += section_land(results[2])
    L += ["## 3. Zero-precipitation artefacts (recomputed from monthly P)", "", "```", json.dumps(results[3][1], indent=1), "```", "",
          "## 4. Copula closure", "", "```", json.dumps(results[4][1], indent=1), "```", "",
          "## 5. Calendar alignment", "",
          "Station-to-grid consistency check (assertion). Most of these ECA&D/AEMET stations also enter E-OBS, so this "
          "tests gridding and dating, not independent skill:", "", md_table(r5[1]), "",
          "Grid vs grid, cross-product (supplementary; a date shift would make a lag +/-1 correlation exceed lag 0):", "",
          md_table(r5[2]), "",
          "## 6. Figures", "", md_table(results[6][1]), ""]
    L += section_weight_change()
    L += section_station_tiers()
    L += section_diagnostics()
    L += section_deviations()
    L += ["## Informative checks (not part of the six assertions)", "", "```",
          json.dumps({"fdr_recheck": fdr_recheck(), "station_anchor": station_anchor()}, indent=1), "```", ""]
    out = TAB / "PHASE1_AUDIT_REPORT.md"
    out.write_text("\n".join(L), encoding="utf-8")
    C.save_json({"status": status, "assertions": {str(k): bool(v[0]) for k, v in results.items()}, "time": now},
                C.path("logs/08_audit_status.json"))
    log.info("audit status %s: %s", status, {k: v[0] for k, v in results.items()})
    sys.exit(0 if status == "PASS" else 1)


if __name__ == "__main__":
    main()
