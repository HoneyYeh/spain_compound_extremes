#!/usr/bin/env python3
"""Step 07: publication figures (PDF, SVG, 300-dpi PNG), Tables 1-4 and
metrics_master.json. Every number placed in a figure annotation or table is
read from the step 03-06 outputs."""
import json
import math
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import shapely
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.ticker as mticker
import netCDF4
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from pyproj import Geod, Transformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

warnings.filterwarnings("ignore")
cfg = C.load_config()
log = C.get_logger("07_figures_and_tables")
PROC = C.path(cfg["paths"]["processed"])
TAB = C.path(cfg["paths"]["tables"])
FIG = C.path(cfg["paths"]["figures"])
VAL = C.path(cfg["paths"]["validation"])
FIG.mkdir(parents=True, exist_ok=True)
Y0 = int(cfg["period"]["start"][:4])
Y1 = int(cfg["period"]["end"][:4])
try:
    import cmcrameri.cm as cmc
    DIV, SEQ, SEQ2, SEQP = cmc.vik, cmc.batlow, cmc.lajolla, cmc.devon_r
except Exception:  # pragma: no cover
    DIV, SEQ, SEQ2, SEQP = plt.cm.RdBu_r, plt.cm.viridis, plt.cm.YlOrRd, plt.cm.Blues
OKABE = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"]
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6,
                     "savefig.dpi": cfg["figures"]["dpi"], "font.family": "DejaVu Sans",
                     "hatch.linewidth": 0.6, "pdf.fonttype": 42, "svg.fonttype": "none",
                     "svg.hashsalt": "spain_compound_extremes"})
SHORT = {"ES010": "Miño-Sil", "ES014": "Galicia-Costa", "ES017": "Cant. Oriental", "ES018": "Cant. Occidental",
         "ES020": "Duero", "ES030": "Tajo", "ES040": "Guadiana", "ES050": "Guadalquivir",
         "ES060": "C. Med. Andaluzas", "ES063": "Guadalete-Barbate", "ES064": "Tinto-Odiel-Piedras",
         "ES070": "Segura", "ES080": "Júcar", "ES091": "Ebro", "ES100": "Cataluña"}
REGIMES = ["Atlantic", "Meseta", "Ebro", "Mediterranean"]
REG_COL = dict(zip(REGIMES, [OKABE[4], OKABE[0], OKABE[2], OKABE[5]]))
TO3035 = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
TO4326 = Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)
SAVED = []


META = {"pdf": {"CreationDate": None}, "svg": {"Date": None}, "png": {}}   # byte-reproducible files


def save(fig, name):
    for ext in cfg["figures"]["formats"]:
        p = FIG / f"{name}.{ext}"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.03, metadata=META.get(ext, {}))
        SAVED.append(str(p.relative_to(C.ROOT)))
    plt.close(fig)


# ----------------------------------------------------------------- geometry
def geo():
    with netCDF4.Dataset(PROC / "masks.nc") as m:
        lat = m["latitude"][:]
        lon = m["longitude"][:]
        dom = m["domain"][:].astype(bool)
        elev = m["elevation"][:]
        reg = m["regime"][:]
        dd = m["dominant_district"][:]
        codes = m.district_codes.split(",")
    lo_e = np.concatenate([lon - 0.05, [lon[-1] + 0.05]])
    la_e = np.concatenate([lat - 0.05, [lat[-1] + 0.05]])
    LOE, LAE = np.meshgrid(lo_e, la_e)
    XE, YE = TO3035.transform(LOE, LAE)
    LO, LA = np.meshgrid(lon, lat)
    X, Y = TO3035.transform(LO, LA)
    dist = gpd.read_file(PROC / "districts_mainland.gpkg").to_crs("EPSG:3035")
    # Display geometry only; the analysis uses the full-resolution land polygons
    # (2.6 million vertices). The coastal-water overlay leaves sub-hectare
    # fragments, thin offshore slivers between a district's marine limit and its
    # coastal water bodies, and zero-width spikes along the seams between
    # adjacent coastal water bodies (about 3 km2 in all; they are part of
    # AreaRBDExc and stay in the analysis). For the maps the polygons are snapped
    # to a common 50 m grid (which collapses features narrower than that and keeps
    # shared borders identical), parts under 1 ha or under 50 m mean width
    # (2 x area / perimeter) are dropped, the district borders are merged into one
    # line network and simplified once at 250 m (about a seventh of a 300-dpi
    # pixel on these maps), and the fill polygons are simplified the same way.
    from shapely.geometry import MultiPolygon
    tol, amin, wmin = 250.0, 1.0e4, 50.0
    clean = []
    for g in shapely.set_precision(dist.geometry.values, 50.0):
        parts = shapely.get_parts(g)
        a = shapely.area(parts)
        w = 2 * a / np.maximum(shapely.length(parts), 1.0)
        clean.append(MultiPolygon(list(parts[(a >= amin) & (w >= wmin)])))
    clean = np.array(clean, dtype=object)
    edges = shapely.simplify(shapely.line_merge(shapely.union_all(shapely.boundary(clean))), tol)
    disp = dist.copy()
    disp["geometry"] = shapely.simplify(clean, tol, preserve_topology=True)
    return {"lat": lat, "lon": lon, "dom": dom, "elev": elev, "reg": reg, "dd": dd, "codes": codes,
            "XE": XE, "YE": YE, "X": X, "Y": Y, "dist": disp, "edges": gpd.GeoSeries([edges], crs=dist.crs)}


G = None


GEOD = Geod(ellps="GRS80")


def _true_north_angle(x, y):
    """Angle (rad, from the +y grid axis) of true north at a point in EPSG:3035."""
    lon, lat = TO4326.transform(x, y)
    x2, y2 = TO3035.transform(lon, lat + 0.5)
    return math.atan2(x2 - x, y2 - y)


def basemap(ax, scalebar=False):
    G["edges"].plot(ax=ax, color="0.15", linewidth=0.35)
    xmin, ymin, xmax, ymax = G["dist"].total_bounds
    ax.set_xlim(xmin - 2e4, xmax + 2e4)
    ax.set_ylim(ymin - 2e4, ymax + 2e4)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for s in ax.spines.values():
        s.set_linewidth(0.5)
    if scalebar:
        # 200 km measured on the ellipsoid, drawn along the grid x axis in the
        # open sea south-east of the Iberian coast
        x0, y0 = xmax - 2.9e5, ymin + 1.0e4
        lon0, lat0 = TO4326.transform(x0, y0)
        lon1, lat1, _ = GEOD.fwd(lon0, lat0, 90.0, 200e3)
        x1, y1 = TO3035.transform(lon1, lat1)
        L = math.hypot(x1 - x0, y1 - y0)
        ax.plot([x0, x0 + L], [y0, y0], color="k", lw=1.6, solid_capstyle="butt")
        ax.text(x0 + L / 2, y0 + 1.5e4, "200 km", ha="center", va="bottom", fontsize=5.8)
        # north arrow pointing to true north
        xa, ya = xmax - 1.0e4, ymax - 2.0e5
        ang = _true_north_angle(xa, ya)
        dx, dy = 9e4 * math.sin(ang), 9e4 * math.cos(ang)
        ax.annotate("", xy=(xa + dx, ya + dy), xytext=(xa, ya),
                    arrowprops=dict(arrowstyle="-|>", lw=0.9, color="k", mutation_scale=8))
        ax.text(xa + dx * 1.18, ya + dy * 1.18, "N", ha="center", va="bottom", fontsize=6.5, fontweight="bold")


def field_panel(ax, F, cmap, norm, title, sig=None, cbar_label=None, scalebar=False, extend="both",
                cbar=True, note_if_none=True, ticks=None):
    Fm = np.ma.masked_where(~G["dom"] | ~np.isfinite(F), F)
    pc = ax.pcolormesh(G["XE"], G["YE"], Fm, cmap=cmap, norm=norm, shading="flat", rasterized=True)
    if sig is not None:
        S = np.where(G["dom"] & np.isfinite(F), sig.astype(float), 0.0)
        if S.sum() > 0:
            ax.contourf(G["X"], G["Y"], S, levels=[0.5, 1.5], colors="none", hatches=["/////"])
        elif note_if_none and cbar_label:
            cbar_label = f"{cbar_label}\n(no cell with q < 0.05)"
    basemap(ax, scalebar)
    ax.set_title(title, loc="left")
    if cbar:
        cax = ax.inset_axes([0.0, -0.075, 1.0, 0.04])
        cb = ax.figure.colorbar(pc, cax=cax, orientation="horizontal", extend=extend, ticks=ticks)
        if ticks is None:
            cb.ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=5))
        else:   # plain numbers (a symmetric-log bar would otherwise print powers of ten)
            cb.ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}".replace("-", "\u2212")))
            cb.ax.xaxis.set_minor_locator(mticker.NullLocator())
        cb.ax.tick_params(labelsize=6, length=2)
        if cbar_label:
            cb.set_label(cbar_label, fontsize=6.3)
    return pc


def sym_norm(F, q=98, floor=None):
    v = np.nanpercentile(np.abs(F[G["dom"]]), q)
    if floor:
        v = max(v, floor)
    return mcolors.TwoSlopeNorm(vmin=-v, vcenter=0, vmax=v)


def read_map(nc, var):
    with netCDF4.Dataset(PROC / nc) as ds:
        return np.asarray(ds[var][:], float)


# ----------------------------------------------------------------- data
def load_tables():
    T = {"series": pd.read_csv(TAB / "regional_annual_series.csv"),
         "rtr": pd.read_csv(TAB / "regional_trends.csv"),
         "ctr": pd.read_csv(TAB / "cell_trend_summary.csv"),
         "gap": pd.read_csv(TAB / "amplification_gap.csv"),
         "gam": pd.read_csv(TAB / "regional_gam_fits.csv"),
         "cop": pd.read_csv(TAB / "copula_decomposition.csv"),
         "cf": pd.read_csv(TAB / "counterfactual_trends.csv"),
         "mw": pd.read_csv(TAB / "copula_moving_windows.csv"),
         "vc": pd.read_csv(VAL / "validation_continuous.csv"),
         "vk": pd.read_csv(VAL / "validation_categorical.csv"),
         "vt": pd.read_csv(VAL / "validation_trends.csv"),
         "cdt": pd.read_csv(TAB / "coupling_detrended.csv"),
         "cwt": pd.read_csv(TAB / "coupling_within_period_trends.csv"),
         "pmd": pd.read_csv(TAB / "pm_drivers.csv")}
    for k, f in (("spread_ts", "eobs_spread_timeseries.csv"), ("spread_mc", "eobs_spread_trend_uncertainty.csv"),
                 ("stations", "station_matchups.csv")):
        p = VAL / f
        T[k] = pd.read_csv(p) if p.exists() else None
    p = TAB / "pm_comparison.csv"
    T["pm"] = pd.read_csv(p) if p.exists() else None
    p = C.path("logs/06b_diagnostics_report.json")
    d1 = json.loads(p.read_text())["d1"] if p.exists() else None
    T["tiers"] = C.station_tiers(T["stations"], cfg, d1) if T["stations"] is not None else None
    return T


def rtr(T, region, index, period="full", col="slope_per_decade"):
    d = T["rtr"]
    r = d[(d.region == region) & (d["index"] == index) & (d.period == period)]
    return float(r[col].iloc[0]) if len(r) else np.nan


def district_order(T):
    g = T["gap"]
    g = g[(g.pair == "concurrent") & (g.period_key == "full") & (g.region.str.match(r"^ES\d{3}$"))]
    return list(g.sort_values("gap_per_decade", ascending=False)["region"])


def new_fig(w, h):
    return plt.figure(figsize=(w, h), layout="constrained")


# ----------------------------------------------------------------- figures
LABEL_NUDGE = {"ES014": (-3.5e4, 1.0e4), "ES010": (3.0e4, -3.5e4), "ES018": (2.0e4, 0.5e4),
               "ES017": (0.5e4, -0.8e4), "ES063": (-1.2e4, 1.6e4), "ES064": (-0.6e4, 0.8e4),
               "ES060": (1.0e4, -0.6e4)}


def map_ratio():
    xmin, ymin, xmax, ymax = G["dist"].total_bounds
    return (xmax - xmin + 4e4) / (ymax - ymin + 4e4)


def fig1(T):
    """Manual layout (inches) so that all five maps have identical size."""
    with netCDF4.Dataset(PROC / "monthly_eobs.nc") as ds:
        P = np.ma.filled(ds["pr"][:].astype(float), np.nan)
        TX = np.ma.filled(ds["tx"][:].astype(float), np.nan)
    with netCDF4.Dataset(PROC / "indices.nc") as ds:
        PET = np.ma.filled(ds["pet_hs"][:].astype(float), np.nan)
    years, months = C.month_index(Y0, Y1)
    ny = Y1 - Y0 + 1
    Pann = np.nanmean(P.reshape(ny, 12, *P.shape[1:]).sum(1), 0)
    PETann = np.nanmean(PET.reshape(ny, 12, *PET.shape[1:]).sum(1), 0)
    TXjja = np.nanmean(TX[np.isin(months, [6, 7, 8])], 0)
    W, H = 7.0, 5.75
    fig = plt.figure(figsize=(W, H))
    mw = 2.15
    mh = mw / map_ratio()
    xs = [0.10, 2.43, 4.76]
    top1, top2 = 5.45, 2.75

    def box(x, ytop, w=mw, h=mh):
        return fig.add_axes([x / W, (ytop - h) / H, w / W, h / H])

    ax = box(xs[0], top1)
    dist = G["dist"].copy()
    code2reg = {c: r for r, cs in cfg["domain"]["regimes"].items() for c in cs}
    dist["regime"] = dist["code"].map(code2reg)
    # Filled polygons are written to PDF/SVG without matplotlib's path
    # simplification, so the 1.67 million vertices of the full-resolution
    # MITECO districts made this panel ~12 MB (PDF) / ~40 MB (SVG). The fill is
    # a background layer: it is rasterized at the figure dpi like the gridded
    # fields, and the district borders stay vector (drawn by basemap()).
    for r in REGIMES:
        dist[dist.regime == r].plot(ax=ax, color=REG_COL[r], alpha=0.5, edgecolor="none", linewidth=0,
                                    rasterized=True)
    for _, row in dist.iterrows():
        pt = row.geometry.representative_point()
        dx, dy = LABEL_NUDGE.get(row["code"], (0, 0))
        ax.text(pt.x + dx, pt.y + dy, row["code"][2:], fontsize=5.2, ha="center", va="center",
                path_effects=[pe.withStroke(linewidth=1.5, foreground="white", alpha=0.85)])
    basemap(ax, scalebar=True)
    ax.legend(handles=[Patch(color=REG_COL[r], alpha=0.5, label=r) for r in REGIMES], loc="upper center",
              bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=False, fontsize=6, handlelength=1.2, columnspacing=1.0)
    ax.set_title("(a) River basin districts, regimes", loc="left")
    field_panel(box(xs[1], top1), np.where(G["dom"], G["elev"], np.nan), SEQ,
                mcolors.Normalize(0, 2000), "(b) Elevation (E-OBS)", cbar_label="m", extend="max")
    field_panel(box(xs[2], top1), Pann, SEQP, mcolors.Normalize(250, 1500),
                f"(c) Annual P, {Y0}-{Y1}", cbar_label="mm", extend="both")
    field_panel(box(xs[0], top2), TXjja, SEQ2, mcolors.Normalize(22, 35), "(d) JJA mean Tmax", cbar_label="°C")
    field_panel(box(xs[1], top2), PETann, SEQ2, mcolors.Normalize(700, 1400),
                "(e) Annual PET (Hargreaves)", cbar_label="mm")
    cw, ch = 0.76, 0.78
    cx = [xs[2] + 0.30, xs[2] + 0.30 + cw + 0.10]
    cy = [top2 - 0.30, top2 - 0.30 - ch - 0.30]
    for k, r in enumerate(REGIMES):
        a = box(cx[k % 2], cy[k // 2], cw, ch)
        w = (G["reg"] == REGIMES.index(r)) & G["dom"]
        pm = np.array([np.nanmean(P[months == m][:, w]) for m in range(1, 13)])
        tm = np.array([np.nanmean(TX[months == m][:, w]) for m in range(1, 13)])
        a.bar(np.arange(1, 13), pm, color=REG_COL[r], alpha=0.75, width=0.8)
        a.set_ylim(0, 200)
        a.set_xlim(0.3, 12.7)
        a2 = a.twinx()
        a2.plot(np.arange(1, 13), tm, color="k", lw=0.9)
        a2.set_ylim(0, 36)
        a.set_title(r, fontsize=6.2, pad=2)
        a.set_xticks([1, 4, 7, 10])
        a.set_xticklabels(["J", "A", "J", "O"] if k >= 2 else [], fontsize=5.6)
        a.tick_params(labelsize=5.6, length=1.5)
        a2.tick_params(labelsize=5.6, length=1.5)
        if k % 2 == 0:
            a.set_ylabel("P (mm)", fontsize=5.8, labelpad=1)
            a2.tick_params(axis="y", right=False, labelright=False)
        else:
            a.tick_params(axis="y", left=False, labelleft=False)
            a2.set_ylabel("Tmax (°C)", fontsize=5.8, labelpad=2.5)
    fig.text(xs[2] / W, (top2 + 0.08) / H, "(f) Regime climographs (P bars, Tmax line)", fontsize=7.5,
             ha="left", va="bottom")
    save(fig, "Fig1_study_domain")


def fig2(T):
    fig = new_fig(7.0, 6.3)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1])
    norm = mcolors.TwoSlopeNorm(vmin=-0.35, vcenter=0, vmax=0.35)
    for k, (nm, lab) in enumerate((("cdh_spi", "CDH-SPI"), ("cdh_spei", "CDH-SPEI"))):
        F = read_map("cell_trends.nc", f"{nm}__full__slope")
        q = read_map("cell_trends.nc", f"{nm}__full__q")
        field_panel(fig.add_subplot(gs[0, k]), F, DIV, norm, f"({'ab'[k]}) {lab} trend, 1951-2025",
                    sig=q < cfg["trends"]["fdr_q"], cbar_label="months per decade", scalebar=(k == 0))
    Fs = read_map("cell_trends.nc", "cdh_spei_sev__full__slope")
    field_panel(fig.add_subplot(gs[0, 2]), Fs, DIV, sym_norm(Fs, floor=1e-3),
                "(c) CDH-SPEI severity trend", sig=read_map("cell_trends.nc", "cdh_spei_sev__full__q") < 0.05,
                cbar_label="severity S per decade")
    gam = T["gam"]
    ax = fig.add_subplot(gs[1, :2])
    for nm, lab, col in (("cdh_spi", "CDH-SPI", OKABE[4]), ("cdh_spei", "CDH-SPEI", OKABE[5])):
        g = gam[(gam.region == "Spain_mainland") & (gam["index"] == nm)]
        ax.plot(g.year, g.value, color=col, lw=0.6, alpha=0.55)
        # Gaussian GAM (identity link): curve and band are truncated at zero for display,
        # because the index is a non-negative count
        ax.plot(g.year, np.maximum(g.gam, 0), color=col, lw=1.6, label=f"{lab}: annual (thin), GAM and 95% CI")
        ax.fill_between(g.year, np.maximum(g.lo, 0), g.hi, color=col, alpha=0.18, lw=0)
    mc = T["spread_mc"]
    txt = []
    for nm, lab in (("cdh_spi", "CDH-SPI"), ("cdh_spei", "CDH-SPEI")):
        sl = rtr(T, "Spain_mainland", nm)
        p = rtr(T, "Spain_mainland", nm, col="p_mk")
        q = rtr(T, "Spain_mainland", nm, col="q_fdr")
        txt.append(f"{lab}: {sl:+.3f} months per decade (p = {p:.1e}, q = {q:.1e})")
        if mc is not None:
            r = mc[(mc.region == "Spain_mainland") & (mc["index"] == lab) & (mc.error_model == "independent_days")]
            if len(r):
                txt.append(f"      E-OBS spread propagated, 5-95%: {r.p05.iloc[0]:+.3f} to {r.p95.iloc[0]:+.3f}")
    ax.text(0.01, 0.98, "\n".join(txt), transform=ax.transAxes, va="top", fontsize=5.7, linespacing=1.35)
    ax.set_xlim(1951, 2025)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Compound months per Apr-Sep season")
    ax.set_title("(d) Mainland Spain", loc="left")
    ax.legend(loc="center left", frameon=False, fontsize=5.8)
    ax2 = fig.add_subplot(gs[1, 2])
    for r in REGIMES:
        g = gam[(gam.region == f"regime_{r}") & (gam["index"] == "cdh_spei")]
        ax2.plot(g.year, np.maximum(g.gam, 0), color=REG_COL[r], lw=1.4, label=r)
        g2 = gam[(gam.region == f"regime_{r}") & (gam["index"] == "cdh_spi")]
        ax2.plot(g2.year, np.maximum(g2.gam, 0), color=REG_COL[r], lw=1.0, ls="--")
    ax2.set_xlim(1951, 2025)
    ax2.set_ylim(bottom=0)
    ax2.set_ylabel("GAM fit (months per season)")
    ax2.set_title("(e) Regimes: SPEI solid, SPI dashed", loc="left")
    ax2.legend(frameon=False, fontsize=5.8, loc="upper left")
    save(fig, "Fig2_cdh_spi_vs_spei")


def fig3(T):
    fig = new_fig(7.0, 6.4)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15])
    a = read_map("cell_trends.nc", "cdh_spei__full__slope") - read_map("cell_trends.nc", "cdh_spi__full__slope")
    field_panel(fig.add_subplot(gs[0, 0]), a, DIV, mcolors.TwoSlopeNorm(vmin=-0.25, vcenter=0, vmax=0.25),
                "(a) Gap map: CDH-SPEI minus CDH-SPI trend", cbar_label="months per decade (1951-2025)",
                scalebar=True)
    g = T["gap"]
    g = g[(g.pair == "concurrent") & (g.period_key == "full")].set_index("region")
    order = district_order(T) + ["Spain_mainland"]
    y = np.arange(len(order))[::-1]
    sub = gs[1, :].subgridspec(1, 2, width_ratios=[1.7, 1.0], wspace=0.04)
    ax = fig.add_subplot(sub[0, 0])
    for yi, reg in zip(y, order):
        r = g.loc[reg]
        ax.plot([r.slope_spi_per_decade, r.slope_spei_per_decade], [yi, yi], color="0.6", lw=1.0, zorder=1)
        ax.scatter(r.slope_spi_per_decade, yi, color=OKABE[4], s=16, zorder=2)
        ax.scatter(r.slope_spei_per_decade, yi, color=OKABE[5], s=16, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT.get(x, "Mainland Spain") for x in order], fontsize=6.2)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlim(-0.02, 0.30)
    ax.set_xlabel("Trend 1951-2025 (months per decade)")
    ax.scatter([], [], color=OKABE[4], s=16, label="CDH-SPI")
    ax.scatter([], [], color=OKABE[5], s=16, label="CDH-SPEI")
    ax.legend(loc="upper right", frameon=False, fontsize=6)
    ax.set_title("(c) District trends (ordered by gap)", loc="left")
    ax2 = fig.add_subplot(sub[0, 1], sharey=ax)
    for yi, reg in zip(y, order):
        r = g.loc[reg]
        sig = r.q_fdr < cfg["trends"]["fdr_q"]
        ax2.errorbar(r.gap_per_decade, yi, xerr=[[r.gap_per_decade - r.gap_ci_lo], [r.gap_ci_hi - r.gap_per_decade]],
                     fmt="o", ms=3.8, color="k", mfc="k" if sig else "white", elinewidth=0.8, capsize=1.6)
    ax2.axvline(0, color="k", lw=0.5)
    ax2.tick_params(labelleft=False)
    ax2.set_xlabel("Gap, SPEI minus SPI (months per decade)")
    ax2.set_title("(d) Gap, 95% block-bootstrap CI", loc="left")
    ax2.scatter([], [], marker="o", color="k", s=12, label="q < 0.05 (BH-FDR)")
    ax2.scatter([], [], marker="o", facecolor="white", edgecolor="k", s=12, label="q ≥ 0.05")
    ax2.set_xlim(-0.02, 0.33)
    ax2.legend(loc="center right", frameon=False, fontsize=5.8)
    ax3 = fig.add_subplot(gs[0, 1])
    pm = T["pm"]
    if pm is not None and len(pm):
        d = pm[pm.region.str.match(r"^ES\d{3}$")]
        mn = pm[pm.region == "Spain_mainland"].iloc[0]
        ax3.scatter(d.slope_hsref, d.slope_pm, color="0.35", s=14, label="districts")
        ax3.scatter(mn.slope_hsref, mn.slope_pm, color="k", marker="D", s=20, label="mainland Spain")
        lo = min(d.slope_hsref.min(), d.slope_pm.min(), 0) - 0.02
        hi = max(d.slope_hsref.max(), d.slope_pm.max()) + 0.03
        ax3.plot([lo, hi], [lo, hi], color="0.5", lw=0.6, ls="--")
        ax3.set_xlim(lo, hi)
        ax3.set_ylim(lo, hi)
        ax3.set_aspect("equal")
        rr = np.corrcoef(d.slope_hsref, d.slope_pm)[0, 1]
        ax3.text(0.04, 0.96, f"district r = {rr:.2f}\nmainland: HS {mn.slope_hsref:+.3f}, PM {mn.slope_pm:+.3f}",
                 transform=ax3.transAxes, va="top", fontsize=6)
        ax3.set_xlabel("CDH-SPEI trend, Hargreaves (months per decade)")
        miss = sorted(set(SHORT) - set(d.region))
        if miss:
            ax3.text(0.04, 0.84, "no complete radiation:\n" + ", ".join(SHORT[m] for m in miss), transform=ax3.transAxes,
                     va="top", fontsize=5.4)
        ax3.set_ylabel("CDH-SPEI trend, Penman-Monteith")
        ax3.legend(loc="lower right", frameon=False, fontsize=5.8)
    else:
        ax3.text(0.5, 0.5, "Penman-Monteith inputs pending", ha="center", va="center", transform=ax3.transAxes)
        ax3.set_xticks([])
        ax3.set_yticks([])
    pm0, pm1 = cfg["period"]["pm_start"][:4], cfg["period"]["pm_end"][:4]
    ax3.set_title(f"(b) PET formulation check, {pm0}-{pm1}", loc="left")
    save(fig, "Fig3_evaporative_gap")


def fig4(T):
    fig = new_fig(7.0, 6.6)
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.1])
    F = read_map("cell_trends.nc", "pre_cdh_spei6__full__slope") * 100
    q = read_map("cell_trends.nc", "pre_cdh_spei6__full__q")
    field_panel(fig.add_subplot(gs[0, 0]), F, DIV, mcolors.TwoSlopeNorm(vmin=-6, vcenter=0, vmax=6),
                "(a) Pre-CDH (SPEI-6 Apr) trend", sig=q < 0.05, cbar_label="percentage points of years per decade",
                scalebar=True)
    norm = mcolors.TwoSlopeNorm(vmin=-0.35, vcenter=0, vmax=0.35)
    Ftn = read_map("cell_trends.nc", "cdh_tmin__full__slope")
    field_panel(fig.add_subplot(gs[0, 1]), Ftn, DIV, norm, "(b) CDH-Tmin trend",
                sig=read_map("cell_trends.nc", "cdh_tmin__full__q") < 0.05, cbar_label="months per decade")
    dn = Ftn - read_map("cell_trends.nc", "cdh_spei__full__slope")
    field_panel(fig.add_subplot(gs[0, 2]), dn, DIV, mcolors.TwoSlopeNorm(vmin=-0.25, vcenter=0, vmax=0.25),
                "(c) Night minus day", cbar_label="CDH-Tmin minus CDH-SPEI trend\n(months per decade)")
    order = district_order(T) + ["Spain_mainland"]
    y = np.arange(len(order))[::-1]
    sub = gs[1, :2].subgridspec(1, 2, wspace=0.05)
    ax = fig.add_subplot(sub[0, 0])
    h = 0.26
    for j, (k, lab, col) in enumerate((("cdh_spei_spring", "Mar-Jun", OKABE[2]), ("cdh_spei", "Apr-Sep", OKABE[5]),
                                       ("cdh_spei_may_oct", "May-Oct", OKABE[0]))):
        ax.barh(y + (1 - j) * h, [rtr(T, r, k) for r in order], height=h, color=col, label=lab)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT.get(x, "Mainland Spain") for x in order], fontsize=6)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("months per decade")
    ax.legend(frameon=False, fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3,
              handlelength=1.0, columnspacing=0.8)
    ax.set_title("(d) Concurrent CDH-SPEI", loc="left")
    ax2 = fig.add_subplot(sub[0, 1], sharey=ax)
    for j, (k, lab, col) in enumerate((("pre_cdh_spi6", "SPI-6 (Nov-Apr)", OKABE[4]),
                                       ("pre_cdh_spei6", "SPEI-6 (Nov-Apr)", OKABE[5]),
                                       ("pre_cdh_spei7", "SPEI-7 (Oct-Apr)", OKABE[6]))):
        ax2.barh(y + (1 - j) * h, [100 * rtr(T, r, k) for r in order], height=h, color=col, label=lab)
    ax2.axvline(0, color="k", lw=0.5)
    ax2.tick_params(labelleft=False)
    ax2.set_xlabel("pp of years per decade")
    ax2.legend(frameon=False, fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2,
               handlelength=1.0, columnspacing=0.8)
    ax2.set_title("(e) Pre-CDH", loc="left")
    ax3 = fig.add_subplot(gs[1, 2])
    bands = ["elev_lt500", "elev_500_1000", "elev_gt1000"]
    for j, (k, lab, col) in enumerate((("cdh_spi", "CDH-SPI", OKABE[4]), ("cdh_spei", "CDH-SPEI", OKABE[5]),
                                       ("cdh_tmin", "CDH-Tmin", OKABE[6]))):
        ax3.bar(np.arange(3) + (j - 1) * 0.26, [rtr(T, b, k) for b in bands], width=0.26, color=col, label=lab)
    ax3.set_xticks(range(3))
    ax3.set_xticklabels(["<500 m", "500-1000 m", ">1000 m"], fontsize=6)
    ax3.set_ylabel("months per decade (1951-2025)")
    ax3.legend(frameon=False, fontsize=5.8, loc="upper right")
    ax3.set_title("(f) Elevation bands", loc="left")
    save(fig, "Fig4_preconditioning_day_night")


def fig5(T):
    fig = new_fig(7.0, 6.0)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.35, 1, 1])
    cop = T["cop"]
    order = district_order(T) + ["Spain_mainland"]
    ax = fig.add_subplot(gs[:, 0])
    comps = [("dT", "ΔT (temperature)", OKABE[5]), ("dP", "ΔP (precipitation)", OKABE[4]),
             ("dPET", "ΔPET (evaporative demand)", OKABE[0]), ("dC", "ΔC (T-D dependence)", OKABE[2]),
             ("I", "I (interaction)", "0.6")]
    y = np.arange(len(order))[::-1]
    for yi, reg in zip(y, order):
        r = cop[(cop.region == reg) & (cop["index"] == "CDH-SPEI")].iloc[0]
        pos, neg = 0.0, 0.0
        for k, lab, col in comps:
            v = r[k]
            if v >= 0:
                ax.barh(yi, v, left=pos, color=col, height=0.7)
                pos += v
            else:
                ax.barh(yi, v, left=neg, color=col, height=0.7)
                neg += v
        ax.scatter(r.total, yi, marker="|", color="k", s=45, zorder=3, linewidths=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT.get(x, "Mainland Spain") for x in order], fontsize=6)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("Change in CDH-SPEI months per season\n(1988-2025 minus 1951-1987)")
    sp = cop[cop["index"] == "CDH-SPEI"]
    mn = sp[sp.region == "Spain_mainland"].iloc[0]
    res = float((sp.dD + sp.dT + sp.dC + sp.I - sp.total).abs().max())
    ax.legend(handles=[Patch(color=c, label=l) for _, l, c in comps] +
              [plt.Line2D([], [], color="k", marker="|", ls="", ms=7, label="total change")],
              frameon=False, fontsize=5.6, loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=2)
    ax.set_title("(a) Copula decomposition, CDH-SPEI", loc="left")
    ax.text(0.99, 0.005, f"interaction I: mainland {mn.I:+.3f}, max |I| {sp.I.abs().max():.3f}\n"
            f"closure residual max {res:.1e}", transform=ax.transAxes, ha="right", va="bottom", fontsize=5.3)
    dt = -read_map("copula_cells.nc", "spi_dtau")
    field_panel(fig.add_subplot(gs[0, 1]), dt, DIV, mcolors.TwoSlopeNorm(vmin=-0.2, vcenter=0, vmax=0.2),
                "(b) Change in dry-hot coupling", cbar_label="-Δτ (SPI-3, Tmax); > 0 = stronger", scalebar=True)
    dpet = read_map("copula_cells.nc", "spei_dPET_months")
    field_panel(fig.add_subplot(gs[0, 2]), dpet, DIV, sym_norm(dpet), "(c) ΔPET contribution",
                cbar_label="months per season")
    ax4 = fig.add_subplot(gs[1, 1:])
    mw = T["mw"]
    m = mw[(mw.region == "Spain_mainland") & (mw["index"] == "CDH-SPEI")].sort_values("window_mid")
    for k, lab, col in (("dT", "ΔT", OKABE[5]), ("dD", "ΔD (P + PET)", OKABE[0]), ("dC", "ΔC", OKABE[2]), ("I", "I", "0.5")):
        ax4.plot(m.window_mid, m[k], color=col, lw=1.3, label=lab, marker="o", ms=2)
    ax4.plot(m.window_mid, m.total, color="k", lw=1.6, label="total", marker="o", ms=2)
    ax4.axhline(0, color="k", lw=0.4)
    ax4.set_xlabel("Centre year of 30-year window (each compared with 1951-1980)")
    ax4.set_ylabel("months per season")
    ax4.legend(ncol=5, frameon=False, fontsize=5.8, loc="upper left")
    ax4.set_title("(d) Moving-window decomposition, mainland Spain", loc="left")
    save(fig, "Fig5_driver_decomposition")


def fig6(T):
    fig = new_fig(7.0, 6.4)
    gs = fig.add_gridspec(2, 3)
    p = VAL / "hss_map_ROCIO_IBEB_cdh_spei.npy"
    ax0 = fig.add_subplot(gs[0, 0])
    if p.exists():
        field_panel(ax0, np.load(p), SEQ, mcolors.Normalize(0.2, 1.0), "(a) HSS of CDH-SPEI months",
                    cbar_label="Heidke skill vs ROCIO_IBEB, 1951-2022", scalebar=True, extend="min")
    vt = T["vt"]
    ax = fig.add_subplot(gs[0, 1])
    sym = {"tx": ("o", OKABE[5], "Tmax (°C)"), "tn": ("s", OKABE[4], "Tmin (°C)"),
           "cdh_spei": ("^", OKABE[0], "CDH-SPEI (months)")}
    allv = []
    for var, (mk, col, lab) in sym.items():
        r = vt[(vt.benchmark == "ROCIO_IBEB") & (vt.variable == var) & (vt.period == "1951-2022")]
        if not len(r):
            continue
        r = r.iloc[0]
        xs = np.array([r[f"{c}_bench"] for c in SHORT if f"{c}_bench" in r])
        ys = np.array([r[f"{c}_eobs"] for c in SHORT if f"{c}_eobs" in r])
        allv += list(xs) + list(ys)
        ax.scatter(xs, ys, marker=mk, color=col, s=12, label=lab)
    lim = [min(allv + [0]) - 0.03, max(allv) + 0.04]
    ax.plot(lim, lim, color="0.5", ls="--", lw=0.6)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("ROCIO_IBEB trend per decade")
    ax.set_ylabel("E-OBS trend per decade")
    ax.legend(frameon=False, fontsize=5.6, loc="upper left")
    ax.set_title("(b) District trends, 1951-2022", loc="left")
    st = T["stations"]
    tiers = T["tiers"]
    ax3 = fig.add_subplot(gs[0, 2])
    ax4 = fig.add_subplot(gs[1, 2])
    if st is not None and len(st):
        for var, col, mk, lab in (("tx", OKABE[5], "o", "Tmax"), ("tn", OKABE[4], "s", "Tmin")):
            a_, b_ = f"{var}_slope_station_1951", f"{var}_slope_eobs_1951"
            d = st[[a_, b_]].dropna()
            ax3.scatter(d[a_], d[b_], s=10, color=col, marker=mk, label=f"{lab} (n = {len(d)})")
            assert len(d) == tiers[var]["trend_eligible_1951_2025"]
        ax3.plot([-0.2, 0.8], [-0.2, 0.8], color="0.5", ls="--", lw=0.6)
        ax3.set_xlim(-0.2, 0.8)
        ax3.set_ylim(-0.2, 0.8)
        ax3.set_xlabel("Station trend (°C per decade)")
        ax3.set_ylabel("E-OBS cell trend")
        ax3.legend(frameon=False, fontsize=5.6, loc="upper left", title="Trend-eligible stations, 1951-2025",
                   title_fontsize=5.6, alignment="left")
        for s0, col, mk in ((1951, OKABE[4], "o"), (1981, OKABE[2], "s")):
            a_, b_ = f"pr_slope_station_{s0}", f"pr_slope_eobs_{s0}"
            d = st[[a_, b_]].dropna()
            ax4.scatter(d[a_], d[b_], s=10, color=col, marker=mk, label=f"{s0}-2025 (n = {len(d)})")
            assert len(d) == tiers["pr"][f"trend_eligible_{s0}_2025"]
        v = st[[c for c in st.columns if c.startswith("pr_slope_")]].abs().max().max()
        v = float(np.ceil(v + 0.5))
        ax4.plot([-v, v], [-v, v], color="0.5", ls="--", lw=0.6)
        ax4.set_xlim(-v, v)
        ax4.set_ylim(-v, v)
        ax4.axhline(0, color="0.85", lw=0.4)
        ax4.axvline(0, color="0.85", lw=0.4)
        ax4.set_xlabel("Station trend (mm per month per decade)")
        ax4.set_ylabel("E-OBS cell trend")
        ax4.legend(frameon=False, fontsize=5.6, loc="upper left", title="Trend-eligible stations",
                   title_fontsize=5.6, alignment="left")
    ax3.set_title("(c) Station-to-grid check: Apr-Sep T", loc="left")
    ax4.set_title("(f) Station-to-grid check: Apr-Sep P", loc="left")
    ax5 = fig.add_subplot(gs[1, 0])
    starts = ["1951", "1971", "1981", "1991"]
    w = 0.26
    for j, (bench, col) in enumerate((("E-OBS", "k"), ("ROCIO_IBEB", OKABE[2]), ("Iberia01", OKABE[6]))):
        vals = []
        for s0 in starts:
            if bench == "E-OBS":
                r = vt[(vt.benchmark == "ROCIO_IBEB") & (vt.variable == "cdh_spei") & (vt.period == f"{s0}-2022")]
                vals.append(r.domain_mean_slope_eobs.iloc[0] if len(r) else np.nan)
            else:
                end = "2022" if bench == "ROCIO_IBEB" else "2015"
                r = vt[(vt.benchmark == bench) & (vt.variable == "cdh_spei") & (vt.period == f"{s0}-{end}")]
                vals.append(r.domain_mean_slope_bench.iloc[0] if len(r) else np.nan)
        ax5.bar(np.arange(4) + (j - 1) * w, vals, width=w, color=col, label=bench)
    ax5.set_xticks(range(4))
    ax5.set_xticklabels(starts, fontsize=6.2)
    ax5.set_xlabel("Start year (end 2022; Iberia01 ends 2015)")
    ax5.set_ylabel("CDH-SPEI trend (months per decade)")
    ax5.set_ylim(0, 0.32)
    ax5.legend(frameon=False, fontsize=5.6, loc="upper center", ncol=3, handlelength=1.0, columnspacing=0.8)
    ax5.set_title("(d) Start-year sensitivity", loc="left")
    ax6 = fig.add_subplot(gs[1, 1])
    sp = T["spread_ts"]
    if sp is not None:
        ax6.plot(sp.year, sp.tx_spread_degC, color=OKABE[5], lw=1.2, label="Tmax (°C)")
        if "tn_spread_degC" in sp:
            ax6.plot(sp.year, sp.tn_spread_degC, color=OKABE[6], lw=1.2, label="Tmin (°C)")
        ax6.plot(sp.year, sp.rr_spread_mm_day, color=OKABE[4], lw=1.2, label="P (mm per day)")
        ax6.set_ylim(0, 4)
        ax6.set_xlim(1950, 2025)
        ax6.set_ylabel("Domain-mean daily 5-95% spread")
        ax6.legend(frameon=False, fontsize=5.6, loc="lower left")
    ax6.set_title("(e) E-OBS ensemble spread", loc="left")
    save(fig, "Fig6_observational_audit")


def si_figures(T):
    pp = "percentage points of years\nper decade"
    t_norm = mcolors.TwoSlopeNorm(vmin=-0.6, vcenter=0, vmax=0.6)        # one scale for the three °C maps
    # tropical-night trends span 0.05 to 12 days per decade among FDR-significant cells; a symmetric-log
    # scale keeps the small but significant increases at altitude from reading as zero
    tr_norm = mcolors.SymLogNorm(linthresh=0.2, linscale=1.0, vmin=-10, vmax=10, base=10)
    specs = [
        ("FigS1_hot_dry_months", [
            dict(var="hot_months", title="Hot months (Tmax > T80)", unit="months per decade"),
            dict(var="dry_months_spi", title="SPI-3 dry months", unit="months per decade"),
            dict(var="dry_months_spei", title="SPEI-3 dry months", unit="months per decade")]),
        ("FigS2_warm_season_climate", [
            dict(var="tx_warm_mean", title="Apr-Sep Tmax", unit="°C per decade", norm=t_norm),
            dict(var="tn_warm_mean", title="Apr-Sep Tmin", unit="°C per decade", norm=t_norm),
            dict(var="dtr_warm_mean", title="Apr-Sep diurnal range", unit="°C per decade", norm=t_norm)]),
        ("FigS3_precip_and_tropical_nights", [
            dict(var="pr_warm_mean", title="Apr-Sep P", unit="mm per month per decade",
                 cmap=DIV.reversed()),                                        # drying in brown for P
            dict(var="tr20_warm", title="Tropical nights (Tmin ≥ 20 °C)", unit="days per decade", norm=tr_norm,
                 ticks=[-10, -2, -0.2, 0, 0.2, 2, 10], note="symmetric-log colour scale"),
            dict(var="tx90p_in_drought", title="TX90p days in drought months", unit="days per decade")]),
        ("FigS4_nocturnal_and_heatwaves", [
            dict(var="cdh_tmin", title="CDH-Tmin", unit="months per decade"),
            dict(var="hwd_in_drought", title="Heatwave days in drought months", unit="days per decade"),
            dict(var="tn90p_in_drought", title="TN90p days in drought months", unit="days per decade")]),
        ("FigS5_precond_and_pet_sensitivity", [
            dict(var="pre_cdh_spi6", title="Pre-CDH, SPI-6", unit=pp, scale=100,
                 norm=mcolors.TwoSlopeNorm(vmin=-6, vcenter=0, vmax=6)),     # same scale as Fig. 4a
            dict(var="precond_dry_spei6", title="Dry Nov-Apr, SPEI-6", unit=pp, scale=100,
                 norm=mcolors.TwoSlopeNorm(vmin=-8, vcenter=0, vmax=8)),
            dict(var="cdh_spei_da", title="CDH-SPEI, Droogers-Allen PET", unit="months per decade")]),
    ]
    for name, panels in specs:
        fig = new_fig(7.0, 3.0)
        gs = fig.add_gridspec(1, 3)
        for k, pn in enumerate(panels):
            F = read_map("cell_trends.nc", f"{pn['var']}__full__slope") * pn.get("scale", 1)
            q = read_map("cell_trends.nc", f"{pn['var']}__full__q")
            label = f"{pn['unit']}, 1951-2025" + (f"\n({pn['note']})" if "note" in pn else "")
            field_panel(fig.add_subplot(gs[0, k]), F, pn.get("cmap", DIV), pn.get("norm") or sym_norm(F, floor=1e-3),
                        f"({'abc'[k]}) {pn['title']}", sig=q < 0.05, cbar_label=label, scalebar=(k == 0),
                        ticks=pn.get("ticks"))
        save(fig, name)
    # S6: number of warm-season months in which SPI-3 is not evaluable
    fl = np.load(PROC / "compound_monthly_flags.npz")
    ne = (~fl["evaluable"][[m - 1 for m in cfg["compound"]["warm_season"]]]).sum(axis=0)
    full = np.full(G["dom"].size, np.nan)
    full[fl["cells"]] = ne
    full = full.reshape(G["dom"].shape)
    fig = new_fig(3.5, 3.6)
    ax = fig.add_subplot(111)
    cmap = mcolors.ListedColormap(["white", "#fdd49e", "#fc8d59", "#d7301f", "#7f0000", "#3f0000", "#1f0000"])
    norm = mcolors.BoundaryNorm(np.arange(-0.5, 7.5, 1), cmap.N)
    field_panel(ax, full, cmap, norm, "Warm-season months with SPI-3 not evaluable",
                cbar_label="months (zero fraction of 3-month totals ≥ 0.159)", scalebar=True, extend="neither",
                ticks=range(0, 7))
    save(fig, "FigS6_zero_precip_mask")
    # S7 threshold and season sensitivity, mainland and regimes
    fig, ax = plt.subplots(figsize=(7.0, 2.9), layout="constrained")
    keys = [("cdh_spi", "SPI base"), ("cdh_spei", "SPEI base"), ("cdh_spi_strict", "SPI P10/T90"),
            ("cdh_spei_strict", "SPEI P10/T90"), ("cdh_spi_p20", "SPI p20"), ("cdh_spei_p20", "SPEI p20"),
            ("cdh_spei_da", "SPEI, DA PET")]
    regs = ["Spain_mainland"] + [f"regime_{r}" for r in REGIMES]
    for j, reg in enumerate(regs):
        ax.bar(np.arange(len(keys)) + (j - 2) * 0.15, [rtr(T, reg, k) for k, _ in keys], width=0.15,
               color=(["k"] + [REG_COL[r] for r in REGIMES])[j],
               label=reg.replace("regime_", "").replace("Spain_mainland", "Mainland Spain"))
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([l for _, l in keys], fontsize=6.2)
    ax.set_ylabel("CDH trend, months per decade (1951-2025)")
    ax.legend(frameon=False, ncol=5, fontsize=5.8, loc="upper left")
    save(fig, "FigS7_threshold_sensitivity")
    # S8 copula components for SPI
    fig = new_fig(7.0, 3.0)
    gs = fig.add_gridspec(1, 3)
    for k, (var, lab) in enumerate((("spi_dT_months", "CDH-SPI ΔT"), ("spi_dD_months", "CDH-SPI ΔD (= ΔP)"),
                                    ("spi_dC_months", "CDH-SPI ΔC"))):
        F = read_map("copula_cells.nc", var)
        field_panel(fig.add_subplot(gs[0, k]), F, DIV, mcolors.TwoSlopeNorm(vmin=-0.8, vcenter=0, vmax=0.8),
                    f"({'abc'[k]}) {lab}", cbar_label="months per season", scalebar=(k == 0))
    save(fig, "FigS8_copula_components_spi")
    # S9 district annual series
    fig, axs = plt.subplots(3, 5, figsize=(7.0, 4.6), sharex=True, sharey=True, layout="constrained")
    s = T["series"]
    for ax, code in zip(axs.flat, SHORT):
        for nm, col in (("cdh_spi", OKABE[4]), ("cdh_spei", OKABE[5])):
            d = s[(s.region == code) & (s["index"] == nm)]
            ax.plot(d.year, d.value, color=col, lw=0.8)
        ax.set_title(SHORT[code], fontsize=6.2)
        ax.tick_params(labelsize=5.8)
    axs[0, 0].plot([], [], color=OKABE[4], label="CDH-SPI")
    axs[0, 0].plot([], [], color=OKABE[5], label="CDH-SPEI")
    axs[0, 0].legend(frameon=False, fontsize=5.6, loc="upper left")
    fig.supylabel("compound months per Apr-Sep season", fontsize=6.5)
    save(fig, "FigS9_district_series")
    # S10 validation: median KGE and HSS per benchmark
    vc, vk = T["vc"], T["vk"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.0, 2.6), layout="constrained")
    for j, b in enumerate(("ROCIO_IBEB", "Iberia01")):
        d = vc[vc.benchmark == b].set_index("variable").loc[["pr", "tx", "tn"]]
        a1.bar(np.arange(3) + (j - 0.5) * 0.36, d.median_kge, width=0.36,
               label=f"{b} ({d.period.iloc[0]})", color=[OKABE[2], OKABE[6]][j])
        e = vk[vk.benchmark == b].set_index("event").loc[["dry_spi", "dry_spei", "hot", "cdh_spi", "cdh_spei"]]
        a2.bar(np.arange(5) + (j - 0.5) * 0.36, e.HSS, width=0.36, color=[OKABE[2], OKABE[6]][j])
    a1.set_xticks(range(3))
    a1.set_xticklabels(["P", "Tmax", "Tmin"])
    a1.set_ylabel("median cell KGE (monthly)")
    a1.set_ylim(0, 1.15)
    a1.legend(frameon=False, fontsize=5.8, loc="upper center", ncol=2)
    a1.set_title("(a) Continuous skill", loc="left")
    a2.set_xticks(range(5))
    a2.set_xticklabels(["dry SPI", "dry SPEI", "hot", "CDH-SPI", "CDH-SPEI"], fontsize=6)
    a2.set_ylabel("Heidke skill score (all cell-months)")
    a2.set_ylim(0, 1.15)
    a2.set_title("(b) Event skill, Apr-Sep", loc="left")
    save(fig, "FigS10_validation_skill")
    fig_s11()
    fig_s12()


def _cell_field(df, col):
    """Grid a column of the per-cell diagnostics table (domain cells only)."""
    F = np.full(G["dom"].shape, np.nan)
    iy = np.rint((df["lat"].values - G["lat"][0]) / 0.1).astype(int)
    ix = np.rint((df["lon"].values - G["lon"][0]) / 0.1).astype(int)
    F[iy, ix] = df[col].values.astype(float)
    return F


def fig_s11():
    """Cells left out of the Penman-Monteith cross-check and Iberia01 cells
    screened out as benchmark defects, with the input responsible."""
    p = VAL / "diag_excluded_cells.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    fig = new_fig(7.0, 3.55)
    gs = fig.add_gridspec(1, 2)
    grey = "#dcdcdc"
    b = d["pm_reason_bits"].where(d["pm_excluded"], -1)          # 1 qq, 2 hu, 4 fg, 8 tx/tn
    d["pm_cat"] = np.select([b < 0, b == 1], [0, 1], 2)
    other = d[d.pm_cat == 2].pm_reason_bits
    lab2 = ("radiation + wind or humidity gaps" if len(other) and ((other & 1) > 0).all()
            else "other or several inputs")
    ib = d["iberia01_screen_bits"]                                   # 1 P, 2 Tmax, 4 Tmin
    d["ib_cat"] = np.select([ib == 0, ib == 2, ib == 4], [0, 1, 2], 3)
    lab3 = "Tmax and Tmin" if (ib[d.ib_cat == 3] == 6).all() else "several variables or P"
    panels = [
        ("pm_cat", [grey, OKABE[5], OKABE[6]],
         [f"complete ({int((d.pm_cat == 0).sum())})", f"radiation (qq) gaps only ({int((d.pm_cat == 1).sum())})",
          f"{lab2} ({int((d.pm_cat == 2).sum())})"],
         f"(a) Penman-Monteith check, {cfg['period']['pm_start'][:4]}-{cfg['period']['pm_end'][:4]}"),
        ("ib_cat", [grey, OKABE[5], OKABE[4], OKABE[0]],
         [f"kept ({int((d.ib_cat == 0).sum())})", f"Tmax only ({int((d.ib_cat == 1).sum())})",
          f"Tmin only ({int((d.ib_cat == 2).sum())})", f"{lab3} ({int((d.ib_cat == 3).sum())})"],
         f"(b) Iberia01 screened cells, {pd.read_csv(VAL / 'benchmark_screening_Iberia01.csv').period.iloc[0]}"),
    ]
    for k, (col, cols, labs, title) in enumerate(panels):
        ax = fig.add_subplot(gs[0, k])
        cmap = mcolors.ListedColormap(cols)
        norm = mcolors.BoundaryNorm(np.arange(-0.5, len(cols)), cmap.N)
        field_panel(ax, _cell_field(d, col), cmap, norm, title, scalebar=(k == 0), cbar=False)
        ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(cols, labs)], loc="upper center",
                  bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=False, fontsize=5.8, handlelength=1.0,
                  columnspacing=0.8)
    save(fig, "FigS11_excluded_cells")


def fig_s12():
    """ROCIO_IBEB diagnostics: Tmax trends at the trend-eligible stations and the
    CDH-SPEI minus CDH-SPI trend gap in each benchmark."""
    p1, p2, p3 = (VAL / "diag_rocio_station_trends.csv", VAL / "diag_rocio_station_difference_series.csv",
                  VAL / "diag_amplification_benchmarks.csv")
    if not (p1.exists() and p2.exists() and p3.exists()):
        return
    st = pd.read_csv(p1)
    ds = pd.read_csv(p2)
    am = pd.read_csv(p3)
    fig = new_fig(7.0, 2.75)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.15, 1.25])
    ax = fig.add_subplot(gs[0, 0])
    d = st[st["tx_meets_80pct_years"] == True].dropna(subset=["tx_slope_station", "tx_slope_eobs", "tx_slope_rocio"])  # noqa: E712
    ax.scatter(d.tx_slope_station, d.tx_slope_eobs, s=11, color=OKABE[5], marker="o", label="E-OBS cell")
    ax.scatter(d.tx_slope_station, d.tx_slope_rocio, s=13, color=OKABE[2], marker="^", label="ROCIO_IBEB point")
    ax.plot([-0.1, 0.75], [-0.1, 0.75], color="0.5", ls="--", lw=0.6)
    ax.set_xlim(-0.1, 0.75)            # headroom for the legend above the point cloud
    ax.set_ylim(-0.1, 0.75)
    ax.set_xlabel("Station Tmax trend (°C per decade)")
    ax.set_ylabel("Gridded Tmax trend")
    ax.legend(frameon=False, fontsize=5.6, loc="upper left",
              title=f"Trend-eligible stations\n(1951-2022, n = {len(d)})", title_fontsize=5.6,
              alignment="left")
    ax.set_title("(a) Apr-Sep Tmax, 1951-2022", loc="left")
    ax = fig.add_subplot(gs[0, 1])
    ax.axhline(0, color="0.6", lw=0.5)
    ax.plot(ds.year, ds.tx_median_rocio_minus_station, color=OKABE[2], lw=1.1, label="ROCIO − station, Tmax")
    ax.plot(ds.year, ds.tx_median_eobs_minus_station, color=OKABE[5], lw=1.1, label="E-OBS − station, Tmax")
    ax.plot(ds.year, ds.tn_median_rocio_minus_station, color=OKABE[2], lw=0.8, ls=":", label="ROCIO − station, Tmin")
    ax.set_xlim(1950, 2023)
    ax.set_ylabel("Median Apr-Sep anomaly difference (°C)")
    ax.set_ylim(-1.0, 0.85)
    ax.legend(frameon=False, fontsize=5.4, loc="lower left")
    ax.set_title("(b) Grid minus station, by year", loc="left")
    ax = fig.add_subplot(gs[0, 2])
    m = am[am.region == "Spain_mainland"].reset_index(drop=True)
    lab = {"E-OBS": "E-OBS", "ROCIO_IBEB": "ROCIO_IBEB", "P E-OBS + T ROCIO_IBEB": "P E-OBS, T ROCIO",
           "P ROCIO_IBEB + T E-OBS": "P ROCIO, T E-OBS", "Iberia01": "Iberia01"}
    ypos = np.arange(len(m))[::-1]
    for y, (_, r) in zip(ypos, m.iterrows()):
        col = {"E-OBS": "k", "ROCIO_IBEB": OKABE[2], "Iberia01": OKABE[6]}.get(r["product"], "0.45")
        ax.errorbar(r.gap, y, xerr=[[r.gap - r.gap_ci_lo], [r.gap_ci_hi - r.gap]], fmt="o", ms=3.2, color=col,
                    elinewidth=0.9, capsize=1.5)
        ax.text(r.gap_ci_hi + 0.004, y, f"×{r.ratio_spei_to_spi:.2f}", va="center", fontsize=5.6, color=col)
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{lab.get(r['product'], r['product'])}, {r.period}" for _, r in m.iterrows()], fontsize=5.8)
    ax.axvline(0, color="0.6", lw=0.5)
    ax.set_xlim(0, max(0.16, float(m.gap_ci_hi.max()) + 0.035))
    ax.set_xlabel("CDH-SPEI minus CDH-SPI trend\n(months per season per decade; 95% CI)")
    ax.set_title("(c) SPEI minus SPI gap (× ratio)", loc="left")
    save(fig, "FigS12_benchmark_diagnostics")


# ----------------------------------------------------------------- tables
def station_summary(st):
    """Medians of the grid-to-station statistics and trend agreement."""
    out = {"n_matched": int(len(st))}
    for c in st.columns:
        if "_r_lag" in c or c.endswith(("_hss", "spi3_r", "spei3_r")):
            v = st[c].dropna()
            if len(v):
                out[f"median.{c}"] = float(v.median())
                out[f"n.{c}"] = int(len(v))
    for k in ("pr", "tx", "tn", "spi3", "spei3", "cdh_spi", "cdh_spei",
              "spi3_relaxed", "spei3_relaxed", "cdh_spi_relaxed", "cdh_spei_relaxed"):
        for s0 in (1951, 1981):
            a, b = f"{k}_slope_station_{s0}", f"{k}_slope_eobs_{s0}"
            if a in st:
                d = st[[a, b]].dropna()
                if len(d) >= 3:
                    out[f"trend.{k}.{s0}_2025"] = {
                        "n": int(len(d)), "sign_agreement_pct": float(100 * np.mean(np.sign(d[a]) == np.sign(d[b]))),
                        "r": float(np.corrcoef(d[a], d[b])[0, 1]), "median_station": float(d[a].median()),
                        "median_eobs": float(d[b].median())}
    for k in ("pr", "tx", "tn"):
        for flag in ("longterm", "inhomogeneous", "longterm_homogeneous"):
            c = f"{k}_{flag}"
            if c in st:
                out[f"count.{c}"] = int(st[c].fillna(False).astype(bool).sum())
    if "all3_longterm" in st:
        out["count.all3_longterm"] = int(st["all3_longterm"].fillna(False).astype(bool).sum())
    return out


def fmt_p(p):
    if not np.isfinite(p):
        return "n/a"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def write_table(df, name, caption):
    """CSV keeps numbers; Markdown and LaTeX get fixed three-decimal strings,
    right-aligned so the decimal points line up."""
    df.to_csv(TAB / f"{name}.csv", index=False)
    out = df.copy()
    align = []
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
            align.append("right")
        elif pd.api.types.is_integer_dtype(out[c]):
            align.append("right")
        else:
            txt = out[c].astype(str)
            numeric_like = txt.str.match(r"^\s*([<+\-]?\d|n/a|$)").all()
            align.append("right" if numeric_like else "left")
    with open(TAB / f"{name}.md", "w", encoding="utf-8") as f:
        f.write(f"**{caption}**\n\n")
        f.write(out.to_markdown(index=False, colalign=align, disable_numparse=True))
        f.write("\n")
    try:
        out.to_latex(TAB / f"{name}.tex", index=False, caption=caption, escape=True,
                     column_format="".join("r" if a == "right" else "l" for a in align))
    except Exception:
        pass


def tables(T):
    vc, vk = T["vc"], T["vk"]
    rows = [{"Dataset": "E-OBS v34.0e (ensemble mean)", "Role": "primary", "Variables": "P, Tmax, Tmin (qq, hu, fg from 1980)",
             "Grid": "0.1° regular", "Period": "1950-2025 (used)", "Monthly r (P/Tx/Tn)": "reference",
             "KGE (P/Tx/Tn)": "reference", "HSS dry/hot/CDH-SPEI": "reference"}]
    span = json.loads(C.path("logs/06b_diagnostics_report.json").read_text())["rocio_span"]
    rocio_per = f"{span['pr']['first_day']} to {span['pr']['last_day']}"
    for b, desc, grid, per in (("ROCIO_IBEB", "AEMET ROCIO_IBEB (P v2, T v1)", "0.05° rotated", rocio_per),
                               ("Iberia01", "Iberia01 v1.0", "0.1° (half-cell offset)", "1971-2015")):
        c = vc[vc.benchmark == b].set_index("variable")
        k = vk[vk.benchmark == b].set_index("event")
        rows.append({"Dataset": desc, "Role": "cross-product validation", "Variables": "P, Tmax, Tmin", "Grid": grid,
                     "Period": per,
                     "Monthly r (P/Tx/Tn)": "/".join(f"{c.loc[v, 'median_anom_r']:.2f}" for v in ("pr", "tx", "tn")),
                     "KGE (P/Tx/Tn)": "/".join(f"{c.loc[v, 'median_kge']:.2f}" for v in ("pr", "tx", "tn")),
                     "HSS dry/hot/CDH-SPEI": "/".join(f"{k.loc[e, 'HSS']:.2f}" for e in ("dry_spei", "hot", "cdh_spei"))})
    st = T["stations"]
    if st is not None and len(st):
        hs = st["cdh_spei_hss"].median() if "cdh_spei_hss" in st and st["cdh_spei_hss"].notna().any() else np.nan
        tr = T["tiers"]
        rows.append({"Dataset": (f"ECA&D non-blended AEMET stations: {tr['matched']} matched; long-term anchors "
                                 f"{tr['pr']['long_term_anchor']}/{tr['tx']['long_term_anchor']}/{tr['tn']['long_term_anchor']}; "
                                 f"trend-eligible 1951-2025 {tr['pr']['trend_eligible_1951_2025']}/"
                                 f"{tr['tx']['trend_eligible_1951_2025']}/{tr['tn']['trend_eligible_1951_2025']} (P/Tx/Tn)"),
                     "Role": "station-to-grid consistency check (not independent)",
                     "Variables": "P, Tmax, Tmin", "Grid": "station", "Period": "1950-2025",
                     "Monthly r (P/Tx/Tn)": "/".join(f"{st[f'{v}_anom_r_lag0'].median():.2f}" for v in ("pr", "tx", "tn")),
                     "KGE (P/Tx/Tn)": "n/a",
                     "HSS dry/hot/CDH-SPEI": f"-/-/{hs:.2f}" if np.isfinite(hs) else "n/a"})
    cap = ("Table 1. Observational datasets and validation of E-OBS (monthly anomaly correlation, KGE, Heidke skill "
           "score; medians over cells). ROCIO_IBEB and Iberia01 are the cross-product validation; the station row is a "
           "station-to-grid consistency check, because most of these stations also enter E-OBS.")
    if st is not None and len(st):
        tr, dfn = T["tiers"], T["tiers"]["_definitions"]
        assert all(tr[k]["long_term_anchors_not_trend_eligible"] == 0 for k in ("pr", "tx", "tn"))
        trip = lambda key: "/".join(str(tr[k][key]) for k in ("pr", "tx", "tn"))   # noqa: E731
        cap += (f" Station medians: monthly r over the {tr['pr']['monthly_r']} P and {tr['tx']['monthly_r']} "
                f"temperature stations with at least 120 valid months; HSS over the {tr['cdh_skill']} stations with "
                f"P, Tmax and Tmin together in at least half of the 1951-2025 months. Long-term anchors "
                f"({trip('long_term_anchor')}, P/Tx/Tn): {dfn['long_term_anchor']}. Trend-eligible stations "
                f"({trip('trend_eligible_1951_2025')} for 1951-2025 and {trip('trend_eligible_1981_2025')} for "
                f"1981-2025): at least {100 * cfg['validation']['station_trend_min_season_fraction']:.0f} % of the "
                f"Apr-Sep seasons of the trend window have at least {cfg['validation']['station_season_min_months']} "
                f"valid months, with E-OBS masked to the same months. Every long-term anchor is trend-eligible for "
                f"1951-2025.")
    write_table(pd.DataFrame(rows), "Table1_datasets_validation", cap)
    # Table 2
    d = T["rtr"]
    recs = []
    for reg in list(SHORT) + ["Spain_mainland"]:
        rec = {"District": SHORT.get(reg, "Mainland Spain"), "Code": reg if reg.startswith("ES") else "-"}
        for k, lab in (("cdh_spi", "CDH-SPI"), ("cdh_spei", "CDH-SPEI"), ("pre_cdh_spei6", "Pre-CDH"), ("cdh_tmin", "CDH-Tmin")):
            r = d[(d.region == reg) & (d["index"] == k) & (d.period == "full")].iloc[0]
            rec[f"{lab} slope"] = round(float(r.slope_per_decade), 3)
            rec[f"{lab} p"] = fmt_p(r.p_mk)
            rec[f"{lab} q"] = fmt_p(r.q_fdr)
        recs.append(rec)
    write_table(pd.DataFrame(recs), "Table2_district_trends",
                "Table 2. Trends 1951-2025 (OLS slope per decade; Hamed-Rao modified Mann-Kendall p; Benjamini-Hochberg q over all region x index tests of the period). CDH counts in months per Apr-Sep season per decade; Pre-CDH as fraction of years per decade.")
    # Table 3
    cop, cf = T["cop"], T["cf"]
    recs = []
    for reg in list(SHORT) + ["Spain_mainland"]:
        c = cop[(cop.region == reg) & (cop["index"] == "CDH-SPEI")].iloc[0]
        c2 = cop[(cop.region == reg) & (cop["index"] == "CDH-SPI")].iloc[0]
        f = cf[(cf.region == reg) & (cf["index"] == "CDH-SPEI")].iloc[0]
        recs.append({"District": SHORT.get(reg, "Mainland Spain"),
                     "SPEI early (months)": round(c.p_early, 3), "SPEI late (months)": round(c.p_late, 3), "Δ total": round(c.total, 3),
                     "ΔT": round(c.dT, 3), "ΔP": round(c.dP, 3), "ΔPET": round(c.dPET, 3), "ΔC": round(c.dC, 3), "I": round(c.I, 3),
                     "SPI Δ total": round(c2.total, 3), "SPI ΔT": round(c2.dT, 3), "SPI ΔD": round(c2.dD, 3), "SPI ΔC": round(c2.dC, 3),
                     "Trend obs": round(f.slope_obs, 3), "contrib T": round(f.contrib_T, 3),
                     "contrib P": round(f.contrib_P, 3), "contrib PET": round(f.contrib_PET, 3)})
    write_table(pd.DataFrame(recs), "Table3_decomposition",
                "Table 3. Copula decomposition of the change in mean CDH months per Apr-Sep season (1988-2025 minus 1951-1987; early/late columns are the expected months per season) and trend contributions from smoother counterfactuals (months per decade).")
    # Table 4
    recs = []
    for k, lab in (("cdh_spi", "CDH-SPI"), ("cdh_spei", "CDH-SPEI"), ("cdh_tmin", "CDH-Tmin"), ("pre_cdh_spei6", "Pre-CDH SPEI-6"),
                   ("pre_cdh_spei7", "Pre-CDH SPEI-7 (Oct-Apr)"), ("cdh_spi_strict", "CDH-SPI P10/T90"),
                   ("cdh_spei_strict", "CDH-SPEI P10/T90"), ("cdh_spi_p20", "CDH-SPI p20"), ("cdh_spei_p20", "CDH-SPEI p20"),
                   ("cdh_spei_da", "CDH-SPEI, Droogers-Allen PET"), ("cdh_spi_spring", "CDH-SPI Mar-Jun"),
                   ("cdh_spei_spring", "CDH-SPEI Mar-Jun"), ("cdh_spi_may_oct", "CDH-SPI May-Oct"), ("cdh_spei_may_oct", "CDH-SPEI May-Oct")):
        rec = {"Index": lab}
        for per, plab in (("full", "1951-2025"), ("modern", "1981-2025"), ("recent", "1991-2025"), ("pre2022", "1951-2021")):
            rec[plab] = f"{rtr(T, 'Spain_mainland', k, per):+.3f} ({fmt_p(rtr(T, 'Spain_mainland', k, per, 'p_mk'))})"
        recs.append(rec)
    pm = T["pm"]
    if pm is not None and len(pm):
        r = pm[pm.region == "Spain_mainland"].iloc[0]
        pm0, pm1 = cfg["period"]["pm_start"][:4], cfg["period"]["pm_end"][:4]
        recs.append({"Index": f"CDH-SPEI {pm0}-{pm1}, Hargreaves / Penman-Monteith (cells with complete radiation)",
                     "1951-2025": "", "1981-2025": f"HS {r.slope_hsref:+.3f} ({fmt_p(r.p_hsref)}) / PM {r.slope_pm:+.3f} ({fmt_p(r.p_pm)})",
                     "1991-2025": "", "1951-2021": ""})
    write_table(pd.DataFrame(recs), "Table4_sensitivity",
                "Table 4. Mainland Spain trend sensitivity to start/end year, thresholds, seasons and PET formulation (slope per decade: CDH in months per season, Pre-CDH in fraction of years; modified Mann-Kendall p in brackets).")


def metrics_master(T):
    M = {"_meta": {"description": "All numbers quoted in the manuscript must be read from this file.",
                   "units": "compound counts in months per Apr-Sep season; slopes per decade"}}
    for reg in ["Spain_mainland"] + [f"regime_{r}" for r in REGIMES] + list(SHORT) + ["elev_lt500", "elev_500_1000", "elev_gt1000"]:
        M[reg] = {}
        for k in sorted(T["rtr"]["index"].unique()):      # every index of regional_trends.csv
            for per in ("full", "modern", "recent", "pre2022"):
                r = T["rtr"][(T["rtr"].region == reg) & (T["rtr"]["index"] == k) & (T["rtr"].period == per)]
                if len(r):
                    r = r.iloc[0]
                    M[reg][f"{k}.{per}"] = {"slope_per_decade": r.slope_per_decade, "p_mk": r.p_mk, "q_fdr": r.q_fdr,
                                            "mean_first_half": r.mean_first_half, "mean_second_half": r.mean_second_half,
                                            "method": r.slope_method}
                    for c in ("gam_rate_1951_1980_per_decade", "gam_rate_1981_2000_per_decade", "gam_rate_2001_2025_per_decade",
                              "pettitt_year", "pettitt_p", "p_slope_change_1980", "p_slope_change_2000", "poisson_rate_pct_per_decade"):
                        if c in r and pd.notna(r[c]):
                            M[reg][f"{k}.{per}"][c] = r[c]
        g = T["gap"][(T["gap"].region == reg)]
        for _, r in g.iterrows():
            M[reg][f"gap.{r.pair}.{r.period_key}"] = {"gap_per_decade": r.gap_per_decade, "ci": [r.gap_ci_lo, r.gap_ci_hi],
                                                      "p_mk_difference": r.p_mk_difference, "q_fdr": r.q_fdr,
                                                      "ratio_spei_to_spi": r.ratio_spei_to_spi}
        for _, r in T["cop"][T["cop"].region == reg].iterrows():
            M[reg][f"copula.{r['index']}"] = {k: r[k] for k in ("p_early", "p_late", "total", "dT", "dD", "dC", "I", "tau_early", "tau_late") if k in r}
            if r["index"] == "CDH-SPEI":
                M[reg][f"copula.{r['index']}"].update({"dP": r.dP, "dPET": r.dPET})
        for _, r in T["cf"][T["cf"].region == reg].iterrows():
            M[reg][f"counterfactual.{r['index']}"] = {k: r[k] for k in r.index if k.startswith(("slope_", "contrib_", "interaction"))}
        if T["spread_mc"] is not None:
            for _, r in T["spread_mc"][T["spread_mc"].region == reg].iterrows():
                M[reg][f"spread_mc.{r.error_model}.{r['index']}"] = {
                    "slope_subsample": r.slope_subsample, "p05": r.p05, "p50": r.p50, "p95": r.p95,
                    "frac_positive": r.frac_positive, "median_attenuation_pct": r.median_attenuation_pct,
                    "n_real": r.n_real, "cell_stride": r.cell_stride}
    M["cell_fractions"] = {f"{r['index']}.{r.period}": {k: r[k] for k in ("slope_method", "median_slope_per_decade", "pct_inc_p05", "pct_inc_q05", "pct_dec_q05", "n_cells")}
                           for _, r in T["ctr"].iterrows()}
    M["validation"] = {"continuous": T["vc"].to_dict(orient="records"), "categorical": T["vk"].to_dict(orient="records"),
                       "trends": T["vt"][["benchmark", "variable", "period", "sign_agreement_pct", "spatial_slope_corr",
                                          "domain_mean_slope_eobs", "domain_mean_slope_bench"]].to_dict(orient="records")}
    M["validation"]["cross_product_validation"] = ["ROCIO_IBEB", "Iberia01"]
    if T["stations"] is not None:
        M["validation"]["station_to_grid_consistency"] = {
            "_note": "ECA&D/AEMET stations, most of which also enter E-OBS: a consistency check of gridding and "
                     "dating, not independent validation", **station_summary(T["stations"])}
        M["validation"]["station_tiers"] = T["tiers"]
    for f in sorted(VAL.glob("benchmark_screening_*.csv")):
        M["validation"][f.stem] = pd.read_csv(f).to_dict(orient="records")[0]
    for f in ("01_qc_report.json", "02_indices_report.json", "03_compound_report.json", "05b_pm_report.json",
              "06b_diagnostics_report.json"):
        p = C.path(f"logs/{f}")
        if p.exists():
            M[f.replace(".json", "")] = json.loads(p.read_text())
    if T["pm"] is not None:
        M["penman_monteith_check"] = T["pm"].to_dict(orient="records")
    M["config"] = {k: v for k, v in cfg.items() if k != "paths"}
    M["derived"] = derived_metrics(T, M)
    M["copula_moving_windows"] = T["mw"][T["mw"].region == "Spain_mainland"].to_dict(orient="records")
    # step 05c: Kendall tau with and without within-period detrending (NaN -> None for regions without a cell count)
    M["coupling_detrended"] = [{k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in r.items()}
                               for r in T["cdt"].to_dict(orient="records")]
    # step 05c: within-period linear trends (per decade) of T*, SPI-3 and SPEI-3 that the detrending removes
    M["coupling_within_period_trends"] = T["cwt"].to_dict(orient="records")
    # step 05d: amplification gap under each PET on the complete Penman-Monteith cells, and PET-input trends
    M["pm_drivers"] = [{k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in r.items()}
                       for r in T["pmd"].to_dict(orient="records")]
    M["datasets"] = DATASET_FACTS
    M["literature"] = LITERATURE_VALUES
    M["method_periods"] = METHOD_PERIODS
    M["method_constants"] = METHOD_CONSTANTS
    C.save_json(M, TAB / "metrics_master.json")


# Facts about the input products that are quoted in the manuscript but are not
# computed here; each carries the source it was read from.
DATASET_FACTS = {
    "eobs": {"version": "v34.0e", "resolution_deg": 0.1, "spread_definition": "5-95 % range of the 100-member ensemble",
             "n_ensemble_members": 100,
             "source": "files in 00_raw/eobs_v34_iberia (global attributes) and Cornes et al. (2018)"},
    "rocio_ibeb": {"resolution_km": 5, "resolution_deg": 0.05, "pr_version": "2.0", "t_version": "1.0",
                   "n_stations_pr": 3236, "n_stations_t": 1800,
                   "first_guess_t": "climatology from HIRLAM historical analyses corrected by the observations",
                   "source": "AEMET, https://www.aemet.es/es/serviciosclimaticos/cambio_climat/datos_diarios?w=1 "
                             "(read 2026-11-30); version attributes read from the files by step 06b"},
    "districts": {"plan_cycle_first_year": 2022, "plan_cycle_last_year": 2027,
                  "source": "MITECO, DemarcHidrograficas (PHC 2022-2027), 00_raw/boundaries"},
    "iberia01": {"version": "v1.0", "resolution_deg": 0.1, "first_year": 1971, "last_year": 2015,
                 "n_stations_pr": 3486, "n_stations_t": 275,
                 "source": "Herrera et al. (2019), doi:10.5194/essd-11-1947-2019; station counts from Section 2.1 "
                           "(observational network after quality control, Iberian Peninsula: AEMET, IPMA and APA "
                           "stations), read 2026-11-30"},
}
# Fixed periods and constants of the pipeline that are written in the code
# rather than in the config (file and line given for each).
METHOD_PERIODS = {
    "gam_subperiods": [[1951, 1980], [1981, 2000], [2001, 2025]],      # 04_trends_and_fdr.py, regional_trends
    "segmented_breaks": [1980, 2000],                                    # 04_trends_and_fdr.py, regional_trends
    "moving_window_reference": [1951, 1980],                             # 05_copula_decomposition.py, moving windows
    "d1_drift_windows": [[1951, 1980], [1993, 2022]],                    # 06b_benchmark_diagnostics.py, D1
    "spread_windows": [[1951, 2004], [2011, 2025]],                      # 07 derived_metrics (E-OBS spread)
    "hao2013_reference_half": [1951, 1977],                              # Hao et al. (2013), abstract
}
METHOD_CONSTANTS = {
    "alpha": 0.05,                        # 04_trends_and_fdr.py: pct_inc_p05 / pct_dec_p05
    "spread_to_sigma_divisor": 3.29,      # 06_obs_validation.py, spread_statistics: sigma = (5-95 % range) / 3.29
    "land_closure_report_pct": 0.01,      # 07 derived_metrics: asserted upper bound of the land-polygon closure
    "land_area_tolerance_pct": 1,         # 08_phase1_audit_gate.py, assertion 2
    "warm_season_months": 6,              # config compound.warm_season (April-September)
}
# Numbers quoted from the literature (each verified against the cited abstract).
LITERATURE_VALUES = {
    "spread_end_year": {"value": 2012, "ref": "serrano2017", "text": "SPREAD covers 1950-2012 in peninsular Spain"},
    "stead_end_year": {"value": 2014, "ref": "serrano2019", "text": "STEAD covers 1901-2014 in peninsular Spain"},
    "vs2014erl_decades": {"value": 5, "ref": "vs2014erl", "text": "drought severity increased in the past five decades (Iberian Peninsula)"},
    "vs2014wrr_stations": {"value": 46, "ref": "vs2014wrr", "text": "Penman-Monteith ETo at 46 stations in Spain, 1961-2011"},
    "vs2014wrr_first_year": {"value": 1961, "ref": "vs2014wrr", "text": "study period start"},
    "vs2014wrr_last_year": {"value": 2011, "ref": "vs2014wrr", "text": "study period end"},
    "manning2019_first_year": {"value": 1950, "ref": "manning2019", "text": "historical period start"},
    "manning2019_last_year": {"value": 2013, "ref": "manning2019", "text": "historical period end"},
    "hao2013_split_year": {"value": 1978, "ref": "hao2013", "text": "1978-2004 relative to 1951-1977"},
    "lunel2024_t2m_reduction_c": {"value": 4.7, "ref": "lunel2024", "text": "irrigation reduces air temperature by 4.7 C at 2 m during the day over the irrigated region (Ebro basin; abstract, read 2026-11-30)"},
    "lunel2024_height_m": {"value": 2, "ref": "lunel2024", "text": "height of the reported air temperature (2 m)"},
    "sousa2019_event_year_1": {"value": 2018, "ref": "sousa2019", "text": "Iberian heatwave of early August 2018 (abstract)"},
    "sousa2019_event_year_2": {"value": 2019, "ref": "sousa2019", "text": "Iberian heatwave of late June 2019 (abstract)"},
    "hao2013_first_year": {"value": 1951, "ref": "hao2013", "text": "1951-1977 reference half"},
    "hao2013_last_year": {"value": 2004, "ref": "hao2013", "text": "end of the second half"},
    "dmp_approval_year_first": {"value": 2007, "ref": "estrela2012", "text": "Spanish drought management plans approved in 2007"},
    "dmp_approval_year_latest": {"value": 2018, "ref": "hervas2019", "text": "most recent DMPs approved in December 2018"},
}


def regime_climatology():
    """Area-weighted 1951-2025 means per regime and for the mainland: annual
    precipitation, Apr-Sep and JJA mean Tmax, annual Hargreaves PET."""
    with netCDF4.Dataset(PROC / "monthly_eobs.nc") as ds:
        nt = ds.dimensions["time"].size
        P = np.asarray(ds["pr"][:], float).reshape(nt, -1)
        TX = np.asarray(ds["tx"][:], float).reshape(nt, -1)
    with netCDF4.Dataset(PROC / "indices.nc") as ds:
        PET = np.asarray(ds["pet_hs"][:], float).reshape(nt, -1)
    with netCDF4.Dataset(PROC / "masks.nc") as m:
        frac = np.ma.filled(m["district_fraction"][:], 0.0).reshape(m.dimensions["district"].size, -1)
        area = np.ma.filled(m["cell_area_km2"][:], 0.0).reshape(-1)
        dom = np.asarray(m["domain"][:]).astype(bool).reshape(-1)
        codes = m.district_codes.split(",")
    years, months = C.month_index(Y0, Y1)
    sel = years >= 1951
    frac = np.where(dom[None, :], frac, 0.0)
    units = {"Spain_mainland": frac.sum(0) * area}
    for rname, cs in cfg["domain"]["regimes"].items():
        units[f"regime_{rname}"] = frac[[codes.index(c) for c in cs]].sum(0) * area
    out = {}
    for name, w in units.items():
        ok = w > 0
        wv = w[ok] / w[ok].sum()
        ann = lambda X: float(np.nansum(np.nanmean(X[sel][:, ok].reshape(-1, 12, ok.sum()).sum(1), axis=0) * wv))
        mon_mean = lambda X, ms: float(np.nansum(np.nanmean(X[sel & np.isin(months, ms)][:, ok], axis=0) * wv))
        out[name] = {"annual_p_mm": ann(P), "annual_pet_hs_mm": ann(PET),
                     "jja_tmax_c": mon_mean(TX, [6, 7, 8]), "aprsep_tmax_c": mon_mean(TX, cfg["compound"]["warm_season"]),
                     "aprsep_p_share_pct": float(100 * np.nansum(np.nanmean(P[sel & np.isin(months, cfg["compound"]["warm_season"])][:, ok].reshape(-1, 6, ok.sum()).sum(1), axis=0) * wv) / ann(P))}
    return out


def derived_metrics(T, M):
    """Quantities quoted in the manuscript that combine stored numbers
    (shares, ratios, counts). Computed here so that the text never does
    arithmetic of its own."""
    out = {}
    mm = M["Spain_mainland"]
    with netCDF4.Dataset(PROC / "masks.nc") as m:
        dom = np.asarray(m["domain"][:]).astype(bool)
        reg = np.asarray(m["regime"][:])
    d3 = M["06b_diagnostics_report"]["d3"]
    out["domain"] = {"n_cells": int(dom.sum()), "area_km2": float(d3["domain_area_km2"]), "n_districts": len(SHORT),
                     "n_cells_qc_box": int(M["01_qc_report"]["monthly"]["cells_retained"])}
    # Penman-Monteith exclusion (step 06b, per cell)
    ex = pd.read_csv(VAL / "diag_excluded_cells.csv")
    pm = ex[ex.pm_excluded]
    inl = pm[~pm.coastal]
    from scipy import ndimage
    iy = np.rint((ex.lat - ex.lat.min()) / 0.1).astype(int).to_numpy()
    ix = np.rint((ex.lon - ex.lon.min()) / 0.1).astype(int).to_numpy()
    grid = np.zeros((iy.max() + 1, ix.max() + 1), bool)
    sel = (ex.pm_excluded & ~ex.coastal).to_numpy()
    grid[iy[sel], ix[sel]] = True
    _, ncomp = ndimage.label(grid, structure=np.ones((3, 3)))
    pmd = d3["Penman-Monteith"]
    out["pm_exclusion"] = {
        "n_excluded": int(len(pm)), "n_coastal": int(pm.coastal.sum()), "n_inland": int(len(inl)),
        "n_inland_components_8conn": int(ncomp), "inland_lat_min": float(inl.lat.min()), "inland_lat_max": float(inl.lat.max()),
        "inland_by_district": {k: int(v) for k, v in inl.district.value_counts().items()},
        "pct_cells_excluded": float(pmd["pct_domain_cells"]), "pct_area_excluded": float(pmd["pct_domain_area"]),
        "pct_cells_covered": float(100 - pmd["pct_domain_cells"]), "pct_area_covered": float(100 - pmd["pct_domain_area"]),
        "n_cells_covered": int(M["05b_pm_report"]["n_cells"]),
        "n_radiation_only": int(pmd["reason_counts"]["radiation_qq_only"]), "n_several_inputs": int(pmd["reason_counts"]["several_inputs"]),
        "median_failing_months_qq": float(pmd["median_failing_months_qq"])}
    ib = ex[ex.iberia01_excluded]
    scr = M["validation"].get("benchmark_screening_Iberia01", {})
    out["iberia01_screening"] = {
        "n_excluded": int(len(ib)), "n_tmax_only": int((ib.iberia01_screen_bits == 2).sum()),
        "n_tmin_only": int((ib.iberia01_screen_bits == 4).sum()), "n_tmax_and_tmin": int((ib.iberia01_screen_bits == 6).sum()),
        "n_precip": int((ib.iberia01_screen_bits % 2 == 1).sum()),
        "pct_cells": float(d3["Iberia01"]["pct_domain_cells"]), "pct_area": float(d3["Iberia01"]["pct_domain_area"]),
        "r_min": float(scr.get("r_min", np.nan)), "tx_flagged": int(scr.get("tx_flagged_cells", 0)),
        "tn_flagged": int(scr.get("tn_flagged_cells", 0)), "n_cells_compared": int(
            [r for r in M["validation"]["continuous"] if r["benchmark"] == "Iberia01"][0]["n_cells"])}
    # E-OBS ensemble spread through time
    sp = T["spread_ts"]
    spread = {}
    for c, lab in (("tx_spread_degC", "tx"), ("tn_spread_degC", "tn"), ("rr_spread_mm_day", "pr")):
        s, y = sp[c].to_numpy(float), sp.year.to_numpy(int)
        tau, _, p = C.pettitt(s)
        m1, m2 = s[(y >= 1951) & (y <= 2004)].mean(), s[(y >= 2011) & (y <= 2025)].mean()
        dif = np.diff(s)
        k = int(np.argmin(dif))
        spread[lab] = {"mean_1951_2004": float(m1), "mean_2011_2025": float(m2), "pct_change": float(100 * (m2 / m1 - 1)),
                       "pettitt_year": int(y[tau + 1]), "pettitt_p": float(p), "largest_drop_from": int(y[k]),
                       "largest_drop_to": int(y[k + 1]), "largest_drop": float(dif[k])}
    out["eobs_spread"] = spread
    # copula shares and frequency ratios (mainland)
    cs, ci = mm["copula.CDH-SPEI"], mm["copula.CDH-SPI"]
    out["copula_shares_spei_pct"] = {k: float(100 * cs[k] / cs["total"]) for k in ("dT", "dD", "dP", "dPET", "dC", "I")}
    out["copula_shares_spei_pct"]["dT_plus_dPET"] = float(100 * (cs["dT"] + cs["dPET"]) / cs["total"])
    out["copula_shares_spi_pct"] = {k: float(100 * ci[k] / ci["total"]) for k in ("dT", "dD", "dC", "I")}
    cf = mm["counterfactual.CDH-SPEI"]
    out["counterfactual_shares_spei_pct"] = {
        "T": float(100 * cf["contrib_T"] / cf["slope_obs"]), "PET": float(100 * cf["contrib_PET"] / cf["slope_obs"]),
        "P": float(100 * cf["contrib_P"] / cf["slope_obs"]), "remaining_noTPPET": float(100 * cf["slope_noTPPET"] / cf["slope_obs"])}
    f = lambda k: mm[f"{k}.full"]
    out["frequency_ratio_late_over_early"] = {k: float(f(k)["mean_second_half"] / f(k)["mean_first_half"])
                                              for k in ("cdh_spi", "cdh_spei", "cdh_tmin", "pre_cdh_spei6", "hot_months")}
    out["gam_rate_ratio_2001_2025_vs_1951_1980"] = {k: float(f(k)["gam_rate_2001_2025_per_decade"] / f(k)["gam_rate_1951_1980_per_decade"])
                                                    for k in ("cdh_spi", "cdh_spei", "cdh_tmin")}
    out["pct_points_per_decade"] = {k: float(100 * f(k)["slope_per_decade"]) for k in
                                    ("pre_cdh_spi6", "pre_cdh_spei6", "pre_cdh_spei7", "precond_dry_spei6")}
    out["pct_years_pre_cdh_spei6"] = {"first_half": float(100 * f("pre_cdh_spei6")["mean_first_half"]),
                                      "second_half": float(100 * f("pre_cdh_spei6")["mean_second_half"])}
    out["night_minus_day_mainland"] = float(f("cdh_tmin")["slope_per_decade"] - f("cdh_spei")["slope_per_decade"])
    # dry-hot coupling change by cell (Kendall tau of D and T*; a rise in tau = weaker coupling)
    with netCDF4.Dataset(PROC / "copula_cells.nc") as c:
        cc = {nm: np.asarray(c[f"{nm}_dtau"][:], float) for nm in ("spi", "spei")}
    coup = {}
    for nm, dt in cc.items():
        ok = dom & np.isfinite(dt)
        rec = {"pct_cells_weakening": float(100 * ((dt > 0) & ok).sum() / ok.sum())}
        for i, r in enumerate(REGIMES):
            s_ = ok & (reg == i)
            rec[f"pct_weakening_{r}"] = float(100 * ((dt > 0) & s_).sum() / s_.sum())
        coup[nm] = rec
    out["coupling_change_cells"] = coup
    # districts: extremes of the gap and copula terms
    gap = {c_: M[c_]["gap.concurrent.full"]["gap_per_decade"] for c_ in SHORT}
    out["gap_district_max"] = {"code": max(gap, key=gap.get), "value": float(max(gap.values()))}
    out["gap_district_min"] = {"code": min(gap, key=gap.get), "value": float(min(gap.values()))}
    out["n_districts_gap_q05"] = int(sum(M[c_]["gap.concurrent.full"]["q_fdr"] < 0.05 for c_ in SHORT))
    out["n_districts_cdh_spei_q05"] = int(sum(M[c_]["cdh_spei.full"]["q_fdr"] < 0.05 for c_ in SHORT))
    out["n_districts_cdh_spi_q05"] = int(sum(M[c_]["cdh_spi.full"]["q_fdr"] < 0.05 for c_ in SHORT))
    out["n_districts_cdh_tmin_q05"] = int(sum(M[c_]["cdh_tmin.full"]["q_fdr"] < 0.05 for c_ in SHORT))
    out["n_districts_pre_cdh_spei6_q05"] = int(sum(M[c_]["pre_cdh_spei6.full"]["q_fdr"] < 0.05 for c_ in SHORT))
    dc = {c_: M[c_]["copula.CDH-SPEI"]["dC"] for c_ in SHORT}
    out["n_districts_dC_negative"] = int(sum(v < 0 for v in dc.values()))
    out["district_names"] = SHORT
    # official names for running text (abbreviated forms stay in tables and figure labels)
    out["district_names_full"] = {**SHORT, "ES017": "Cantábrico Oriental", "ES018": "Cantábrico Occidental",
                                  "ES060": "Cuencas Mediterráneas Andaluzas"}
    out["domain"]["land_area_km2"] = float(sum(x["land_polygon_km2"] for x in M["01_qc_report"]["masks"]["districts"]))
    out["spi_trend_as_pct_of_spei_trend"] = float(100 * f("cdh_spi")["slope_per_decade"] / f("cdh_spei")["slope_per_decade"])
    ser = T["series"]
    top = ser[(ser.region == "Spain_mainland") & (ser["index"] == "cdh_spei")].sort_values("value", ascending=False).head(5)
    out["cdh_spei_top_years_mainland"] = [{"year": int(r.year), "months": float(r.value)} for r in top.itertuples()]
    out["pct_hot_summers"] = {"first_half": float(100 * f("hot_summer")["mean_first_half"]),
                              "second_half": float(100 * f("hot_summer")["mean_second_half"])}
    out["pct_dry_winter_spring_spei6"] = {"first_half": float(100 * f("precond_dry_spei6")["mean_first_half"]),
                                          "second_half": float(100 * f("precond_dry_spei6")["mean_second_half"])}
    out["climatology"] = regime_climatology()
    nws = len(cfg["compound"]["warm_season"])
    out["pct_hot_warm_season_months"] = {"first_half": float(100 * f("hot_months")["mean_first_half"] / nws),
                                         "second_half": float(100 * f("hot_months")["mean_second_half"] / nws)}
    out["iberia01_1991_window_seasons"] = int(DATASET_FACTS["iberia01"]["last_year"] - cfg["period"]["trend_periods"]["recent"][0] + 1)
    # share of dry months (index <= -1) that were also hot, early vs late period:
    # ratio of the area-weighted mean counts (compound months / dry months)
    # district land: closure of the MITECO land polygons against the official terrestrial area, and the share of
    # each district's land that lies inside valid E-OBS cells (what the area weights cover; not rescaled)
    dm = M["01_qc_report"]["masks"]["districts"]
    clos = [abs(d["land_polygon_km2"] / d["official_land_km2"] - 1) for d in dm]
    out["land_polygon_closure_max_abs_pct"] = float(100 * max(clos))
    assert out["land_polygon_closure_max_abs_pct"] < METHOD_CONSTANTS["land_closure_report_pct"]
    cov = {d["code"]: 100 * d["land_coverage_valid"] for d in dm}
    out["land_coverage_valid_pct"] = {"min": float(min(cov.values())), "min_code": min(cov, key=cov.get),
                                      "max": float(max(cov.values())),
                                      "land_in_qc_failed_cells_km2": float(sum(d["land_qcfail_cells_km2"] for d in dm))}
    # detrended dry-hot coupling (step 05c): share of the raw mainland change in tau removed by detrending T*
    cd = T["cdt"]
    cdm = cd[cd.region == "Spain_mainland"].set_index(["index", "variant"])
    out["coupling_detrending_pct_of_raw_dtau_removed"] = {
        nm: float(100 * (1 - cdm.loc[(f"CDH-{nm.upper()}", "t_detrended"), "dtau"] / cdm.loc[(f"CDH-{nm.upper()}", "raw"), "dtau"]))
        for nm in ("spi", "spei")}
    # range of the mainland change over the three detrending variants (T* pooled, T* per calendar month, both detrended)
    det = cdm[cdm.index.get_level_values("variant") != "raw"]
    out["coupling_detrending_variant_range"] = {
        nm: {"dtau_min": float(det.loc[f"CDH-{nm.upper()}", "dtau"].min()),
             "dtau_max": float(det.loc[f"CDH-{nm.upper()}", "dtau"].max()),
             "pct_cells_weakening_min": float(det.loc[f"CDH-{nm.upper()}", "pct_cells_weakening"].min()),
             "pct_cells_weakening_max": float(det.loc[f"CDH-{nm.upper()}", "pct_cells_weakening"].max()),
             "n_variants": int(len(det.loc[f"CDH-{nm.upper()}"]))}
        for nm in ("spi", "spei")}
    # share of dry winter-springs (SPEI-6 at April <= threshold) followed by a hot summer
    out["pct_dry_winter_springs_followed_by_hot_summer"] = {
        h: float(100 * f("pre_cdh_spei6")[f"mean_{h}"] / f("precond_dry_spei6")[f"mean_{h}"])
        for h in ("first_half", "second_half")}
    out["pct_dry_months_hot"] = {
        nm: {h: float(100 * f(f"cdh_{nm}")[f"mean_{h}"] / f(f"dry_months_{nm}")[f"mean_{h}"])
             for h in ("first_half", "second_half")} for nm in ("spi", "spei")}
    # PM vs HS at the mainland scale
    pmm = [r for r in M.get("penman_monteith_check", []) if r["region"] == "Spain_mainland"]
    if pmm:
        r = pmm[0]
        out["pm_vs_hs_mainland"] = {"slope_hs": r["slope_hsref"], "slope_pm": r["slope_pm"], "p_hs": r["p_hsref"], "p_pm": r["p_pm"],
                                    "pct_difference_pm_vs_hs": float(100 * (r["slope_pm"] / r["slope_hsref"] - 1))}
        d = [r for r in M["penman_monteith_check"] if str(r["region"]).startswith("ES")]
        out["pm_vs_hs_district_r"] = float(np.corrcoef([r["slope_hsref"] for r in d], [r["slope_pm"] for r in d])[0, 1])
        out["pm_vs_hs_n_districts"] = len(d)
    return out


def main():
    global G
    for f in FIG.glob("*.*"):          # no stale figure survives a re-run
        f.unlink()
    G = geo()
    T = load_tables()
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, si_figures):
        f(T)
        log.info("%s done", f.__name__)
    tables(T)
    metrics_master(T)
    C.save_json({"figures": SAVED}, C.path("logs/07_figures_manifest.json"))
    log.info("figures and tables written: %d files", len(SAVED))


if __name__ == "__main__":
    main()
