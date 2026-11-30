# Compound dry–hot extremes in mainland Spain, 1951–2025 — Phase 1 and Phase 2 repository

This repository holds the pipeline of `Spain_Compound_Extremes_Agent_Protocol`:
Phase 1 (data, statistics, observational audit, figures, tables and the audit
gate) and Phase 2 (the manuscript in `05_manuscript/`, which takes its results
from `03_outputs/tables/metrics_master.json`).

Status, 2026-11-30: all six assertions pass (`PHASE1_AUDIT_REPORT.md`,
`status = PASS`). After the PI's figure review the same day, the count-index
slope rule was applied at cell level (step 04), the station tiers were given one
definition (below), and steps 06 (station stage), 06b, 07 and 08 were re-run;
the gate passed again and the PI authorised Phase 2.

Phase 2, 2026-11-30: manuscript, supplementary information, cover letter and
highlights built from templates (`05_manuscript/`, see below). For the text, step
07 gained four stored quantities (share of dry months that were hot, share of
dry winter–springs followed by a hot summer, the E-OBS ensemble size and the
spread-to-sigma divisor) and Fig. S3b now reads "Tmin ≥ 20 °C"; steps 07 and 08
were re-run and the gate still passes (6/6).

Phase 2 revision, 2026-11-30 (three referee-level points raised by the PI):
(1) new step 05c recomputes Kendall's τ between SPI-3/SPEI-3 and T* after
removing a linear trend from T* within 1951–1987 and within 1988–2025 (pooled
months; variants per calendar month and with the index also detrended) and
reports the within-period slopes it removes. The weakening persists: SPI-3
dependence weakens in 70.6% of cells (80.1% raw), mainland Δτ +0.033 instead of
+0.057, 98% of Ebro cells; SPEI-3 Δτ grows from +0.022 to +0.036. Results are in
`metrics_master.json` (`coupling_detrended`, `coupling_within_period_trends`,
`derived.coupling_detrending_*`) and in Tables S8–S9; Sections 3.4, 4.3, 5.1, 5.2,
the Abstract, the Conclusions, Highlight 3 and the cover letter were revised and
the title stands. (2) The Iberia01 station counts (3,486 precipitation, 275
temperature) are those stated in Herrera et al. (2019), Section 2.1, and replace
"thousands" in Section 2.3 and Table 1. (3) Section 2.2 and Text S1 now separate
the closure of the land polygons on the official MITECO areas (largest
difference 7.5 × 10⁻⁶%, stated as within 0.01%) from the coverage of each
district's land by valid E-OBS cells (96.05–100%); percentages use the closed
Elsevier style (84%); the cover letter's reproducibility sentence was reworded.
Steps 05c, 07 and 08 were re-run (05c: 32 s); no figure file changed (SHA-256 of all 54 PDF, PNG and SVG files)
and the gate passes (6/6).

## Reproduce

```
conda env create -f environment.yml && conda activate spain_compound_extremes
python3 run_all.py          # or: make
```

`run_all.py` verifies `00_raw/SHA256SUMS`, re-assembles the E-OBS subsets from
their verified transfer parts, runs the unit tests and steps 01–08, writes
`logs/session_info_<UTC>.json` (Python, platform, package versions, runtime per
step) and exits with the audit gate's code (0 = PASS). `python3 run_all.py
--from 04` restarts at a step. Every parameter (periods, thresholds, seeds,
paths) is in `config/analysis_config.yml`.

## Layout

```
config/analysis_config.yml   central parameters
00_raw/                      read-only inputs + SHA256SUMS
01_processed/                monthly grids, masks, SPI/SPEI, compound fields, trend and copula maps
02_scripts/                  00_checksums, 00_assemble_transfers, 01-08, common.py, tests/
03_outputs/tables/           CSV + Markdown (+ LaTeX) tables, metrics_master.json, audit report
03_outputs/figures/          Figs 1-6 and S1-S12 as PDF, SVG and 300-dpi PNG
04_validation/               regridded benchmarks, station match-ups, skill maps, E-OBS spread
05_manuscript/               Phase 2: manuscript, SI, cover letter, highlights, number and DOI checks
logs/                        step logs, QC/compound/PM reports, transfer verification, audit status
```

## Data

| Input | Source | Retrieved | How it reached `00_raw/` |
|---|---|---|---|
| E-OBS v34.0e ensemble mean and spread (rr, tx, tn); ensemble mean qq, fg, hu; elevation | KNMI ECA&D, `knmi-ecad-assets-prd.s3.amazonaws.com/ensembles/data/Grid_0.1deg_reg_ensemble/` | 2026-11-29 | HTTP range reads of the NetCDF4/HDF5 files in a browser, Iberian box (35.55–44.25 N, 9.95 W–4.45 E, 1950-01-01 to 2026-06-30; qq, fg, hu from 1980) copied without re-quantisation, byte-shuffled and gzipped with SHA-256 and per-day count/sum sidecars; `00_assemble_transfers.py` verifies every part (`logs/transfer_verification.json`) and writes `00_raw/eobs_v34_iberia/*.nc` with the original scale_factor, add_offset and _FillValue |
| ROCIO_IBEB (AEMET 0.05° daily grids: precipitation v2.0, Tmax/Tmin v1.0 per the files' `version` attribute); exact span 1951-01-01 to 2022-12-31 for all three variables (26,298 days, none missing, read from the files by step 06b) | AEMET, https://www.aemet.es/es/serviciosclimaticos/cambio_climat/datos_diarios?w=1 | 2026-11-29 | 30 tar.gz files, SHA-256 in `00_raw/rocio_ibeb/rocio_ibeb_manifest.json` |
| Iberia01 v1.0 (daily pr, tasmax, tasmin, 0.1°, 1971–2015) | Digital.CSIC | 2026-11-29 | downloaded by the PI, split for transfer and re-joined; part hashes in `00_raw/iberia01/iberia01_split_manifest.json` |
| River basin districts, PHC 2022–2027 (`DemarcHidrograficas_mayo2023`, fields AreaRBD, AreaRBDExc) | MITECO | 2026-11-29 | `00_raw/boundaries/demarcaciones-hidrograficas-phc-2022_27.zip` |
| Surface water bodies, PHC 2022–2027 (`masas-agua-supp2022-27`: 1,334 lake, transitional and coastal water bodies; the 260 coastal ones, `TipoZonEsp = coastalWaterBody`, are removed from the districts) | MITECO, `gis.miteco.gob.es/descargas` | 2026-11-30 | downloaded by the PI (the page has a bot check), `00_raw/boundaries/masas-agua-supp2022-27.zip` |
| ECA&D non-blended daily station series, Spain (RR, TX, TN) | `knmi-ecad-assets-prd.s3.amazonaws.com/download/ECA_nonblend_{rr,tx,tn}.zip` | 2026-11-29 | Spanish long-record sources extracted to `00_raw/stations/*.json.gz` |

Data licences: E-OBS and ECA&D require acknowledgement of the E-OBS dataset
(Cornes et al., 2018) and ECA&D (Klein Tank et al., 2002) and are for
non-commercial research and education.

## Steps

| Step | Script | Main outputs |
|---|---|---|
| 01 | `01_ingest_and_qc.py` | daily-to-monthly P, Tmax, Tmin, TX90p, TN90p, heatwaves, tropical nights with coverage QC and the E-OBS land-sea mask; district land polygons (district minus MITECO coastal water bodies) and land fractions in EPSG:3035, elevation bands, regimes (`masks.nc`) |
| 02 | `02_pet_spi_spei.py` | Hargreaves–Samani PET (primary), Droogers–Allen (sensitivity), SPI/SPEI 3, 6, 7 (L-moment gamma with zero inflation; GLO); FAO-56 Penman–Monteith 1980–2021 (`indices_pm.nc`) |
| 03 | `03_compound_metrics.py` | CDH-SPI, CDH-SPEI, Pre-CDH, CDH-Tmin, severity, threshold and season variants; regional annual series |
| 04 | `04_trends_and_fdr.py` | Hamed–Rao MK; OLS slopes for discrete counts and zero-inflated indices (CDH counts, hot and dry months, tropical nights, days in drought months, severities) and for any index with more than 25 % zero Sen slopes, Theil–Sen otherwise, the same rule for cells and regions; BH-FDR, Pettitt, segmented regression, GAM, amplification gap with block bootstrap |
| 05 | `05_copula_decomposition.py` | empirical-copula decomposition (ΔT, ΔD = ΔP + ΔPET, ΔC, I) with closure check, moving windows, smoother counterfactuals |
| 05b | `05b_pm_crosscheck.py` | Hargreaves vs Penman–Monteith CDH-SPEI trends, 1980–2021, cells with complete radiation |
| 05c | `05c_coupling_detrended.py` | Kendall τ between SPI-3/SPEI-3 and T* with T* (or both) linearly detrended within each period; within-period slopes; exact moving-block bootstrap of the regional Δτ (5-year blocks, 1,000 resamples per period, fixed seeds, the same resampled years for all cells) for the undetrended and pooled-detrended variants (`coupling_detrended.csv`, `coupling_within_period_trends.csv`) |
| 05d | `05d_pm_drivers.py` | Penman–Monteith cross-check, 1980–2021, on the cells with complete radiation: CDH-SPI calibrated on the same period and cells, the HS and PM amplification gaps, and April–September trends of Tmax, Tmin, DTR, RH, VPD, wind, radiation and HS/PM PET (`pm_drivers.csv`) |
| 06 | `06_obs_validation.py` | cross-product validation against ROCIO_IBEB and Iberia01 on the E-OBS grid; station-to-grid consistency check (monthly and daily lags, trends, homogeneity screen); E-OBS spread propagation |
| 06b | `06b_benchmark_diagnostics.py` | ROCIO_IBEB span from the files; ROCIO_IBEB vs station vs E-OBS Tmax trends at the trend-eligible stations; SPEI/SPI amplification in each benchmark with a P-source × T-source factorial; summary of cells excluded from the Penman–Monteith check and from Iberia01 (`PHASE1_DIAGNOSTICS.md`); the Iberia01 amplification without the screening of 524 cells (`diag_amplification_iberia01_unscreened.csv`) |
| 07 | `07_figures_and_tables.py` | Figs 1–6, S1–S12, Tables 1–4, `metrics_master.json` |
| 08 | `08_phase1_audit_gate.py` | `PHASE1_AUDIT_REPORT.md`, exit code 0 only on PASS |

## Area weights

Every regional mean (districts, regimes, elevation bands, mainland) weights a
valid E-OBS cell by the land area of the district inside it: the MITECO
district polygon minus the MITECO coastal water bodies, intersected with the
cell in EPSG:3035 (`masks.nc: district_fraction × cell_area_km2`). Coastal
water does not count, transitional waters and lakes stay land as in
AreaRBDExc, and the weights are never rescaled to match an official area
(PI decision of 2026-11-30). Assertion 2 tests the land polygons against
AreaRBDExc; the land each district has inside valid E-OBS cells is reported
beside it. The polygon fractions including coastal waters are kept in
`masks.nc` (`district_fraction_incl_coastal_waters`) for reference, and the
audit report compares the headline metrics under both weightings.

## Deviations from the protocol

Approved by the PI on 2026-11-30:

1. Python instead of R (`renv.lock` → `environment.yml`); the Hamed–Rao test is
   checked against `pymannkendall` and the GAMs use `pygam` penalised splines.
2. A 7-month October–April accumulation (SPI-7/SPEI-7 at April) is added to the
   6-month November–April window (SPI-6/SPEI-6 at April), because the protocol's
   October–April window is seven months long.
3. The Penman–Monteith cross-check covers 1980–2021, not 1980–2025: E-OBS
   radiation (qq) has large gaps over Spain in 2022–2025, and domain cells
   without a complete 1980–2021 input record are left out of both the Hargreaves
   and the Penman–Monteith series of the comparison (count, inputs responsible
   and map: `PHASE1_DIAGNOSTICS.md`, Fig. S11). The wind file's scale factor
   (0.01) was missing from the transfer sidecars and was restored from the source
   file header (`00_raw/eobs_v34_transfer/attribute_overrides.json`).
4. 27 long-term anchor stations for precipitation instead of 30 (30 each for
   Tmax and Tmin; tiers below). The ECA&D/AEMET station comparison is a **station-to-grid consistency
   check**, not independent validation, because most of these stations also enter
   E-OBS; it tests gridding and dating. Cross-product validation relies on
   ROCIO_IBEB and Iberia01.
5. SPREAD and STEAD are omitted. ROCIO_IBEB is the high-resolution national
   benchmark over the full overlap period with E-OBS, 1951-01-01 to 2022-12-31
   (daily, 26,298 days with no missing day for precipitation, Tmax and Tmin; span
   read from the files by step 06b and recorded in `logs/06b_diagnostics_report.json`).

Documented but not covered by that approval (for PI review):

6. Primary PET is the temperature-only Hargreaves–Samani form; the protocol text
   names the Droogers–Allen modification but also requires "only Tmax and Tmin",
   which that modification does not satisfy (it uses P). Droogers–Allen is run as
   a sensitivity (`cdh_spei_da`).
7. Early/late halves for the copula decomposition are 1951–1987 (37 years) and
   1988–2025 (38 years).
8. E-OBS ensemble members were not downloaded; interpolation uncertainty is
   propagated from the ensemble spread (two error models).
9. Iberia01 cells that disagree with both E-OBS and ROCIO_IBEB (monthly anomaly
   r < 0.6 with each) are treated as benchmark defects and excluded
   (`04_validation/benchmark_screening_Iberia01.csv`, Fig. S11).

## Station tiers

One definition, computed by `common.station_tiers()` from
`04_validation/station_matchups.csv` with the thresholds in the `validation`
block of the config, feeds Fig. 6, Table 1, the audit report and
`metrics_master.json` (`validation.station_tiers`), from which the manuscript
takes its counts. A month is valid with at most 10 % missing days.

| Tier | Rule | P | Tmax | Tmin |
|---|---|---:|---:|---:|
| Matched | station's E-OBS cell in the domain (67 stations; columns: with a series of the variable) | 65 | 52 | 52 |
| Long-term anchor | record from 1951 or earlier to 2025 or later, at least 80 % of the 1951–2025 months valid | 27 | 30 | 30 |
| Trend-eligible, 1951–2025 | at least 80 % of the Apr–Sep seasons with at least 4 valid months (Fig. 6c,f) | 40 | 42 | 42 |
| Trend-eligible, 1981–2025 | same rule | 50 | 45 | 46 |
| Trend-eligible, 1951–2022 | same rule, ROCIO_IBEB common window (Fig. S12a) | – | 41 | 41 |

Every long-term anchor is trend-eligible; 26 anchors per variable pass the
homogeneity screen, 20 stations are anchors for all three variables, and 48
stations carry the Heidke skill of compound months. Before 2026-11-30 the
config listed a completeness of 0.9 that the code did not read (it used 0.8);
the config now holds the value used, step 06 reads it, and its re-run
reproduced `station_matchups.csv` byte for byte.

## Runtime

The 2026-11-30 version ran end to end with `python3 run_all.py` in 22.6 min on
a 2-core, 7 GB Linux VM (checksums 9 s, tests 3 s, step 01 406 s, 02 70 s,
03 23 s, 04 115 s, 05 220 s, 05b 5 s, 06 323 s, 06b 66 s, 07 105 s, 08 10 s;
`logs/run_all_20261130.log`). Steps 06 and 06b reused the regridded ROCIO_IBEB
and Iberia01 monthly grids and the ROCIO_IBEB station-point extraction kept in
`04_validation/` (rebuilt automatically when missing: about 6 min more). The
2026-11-29 version was run twice from the raw files and reproduced every table,
`metrics_master.json`, every validation CSV and every figure PNG byte for byte;
PDF and SVG files are written without timestamps. Each run writes its timings
to `logs/session_info_*.json`. The post-review re-run of 2026-11-30 took step 04
101 s, step 06 (station stage) 27 s, 06b 64 s, 07 38 s and 08 17 s. What
changed: the hot-month cell slopes (now OLS; share of cells increasing with
q < 0.05 from 76.2 % to 89.1 %, because 697 significant cells had a zero Sen
slope), Table 1's station row and caption, the station tiers added to
`metrics_master.json` and the audit report, and label text in figures and
`PHASE1_DIAGNOSTICS.md`. Regional trends, station match-ups, validation CSVs and
diagnostic CSVs are identical to the previous run.

Map outlines in the figures are drawn from a display copy of the district land
polygons: snapped to a 50 m grid, without parts under 1 ha or under 50 m mean
width (overlay slivers and spikes, about 3 km² in all), and simplified once as a
shared border network at 250 m. The analysis always uses the full-resolution
polygons.

## Figures and tables (03_outputs)

| File | Content |
|---|---|
| Fig1_study_domain | districts and regimes, E-OBS elevation, annual P, JJA Tmax, Hargreaves PET, regime climographs |
| Fig2_cdh_spi_vs_spei | cell trends of CDH-SPI, CDH-SPEI and CDH-SPEI severity (hatching: BH-FDR q < 0.05); mainland and regime GAM trajectories (Gaussian GAM, identity link; curves and 95 % bands truncated at zero for display) |
| Fig3_evaporative_gap | (a) gap map, (b) Hargreaves vs Penman–Monteith 1980–2021, (c) district dumbbells (same order as Fig. 5), (d) gap with block-bootstrap CI and FDR markers |
| Fig4_preconditioning_day_night | Pre-CDH trend map, CDH-Tmin map, night-minus-day map, seasonal windows, Pre-CDH by district, elevation bands |
| Fig5_driver_decomposition | copula decomposition by district, change in dry–hot coupling (−Δτ), ΔPET map, moving-window decomposition |
| Fig6_observational_audit | HSS map vs ROCIO_IBEB, district trends E-OBS vs ROCIO_IBEB, station vs grid trends at the trend-eligible stations (T and P), start-year sensitivity, E-OBS spread |
| FigS1–S5 | trend maps of hot/dry months, warm-season climate (one ±0.6 °C per decade scale), P and tropical nights (symmetric-log scale), nocturnal and heatwave metrics, preconditioning (percentage points of years per decade) and PET sensitivity; units on every colour bar |
| FigS6 | warm-season months in which SPI-3 is not evaluable (zero-inflation mask) |
| FigS7 | threshold, season and PET sensitivity of mainland and regime trends |
| FigS8 | CDH-SPI copula components (ΔT, ΔD, ΔC) |
| FigS9 | district annual CDH-SPI and CDH-SPEI series |
| FigS10 | validation skill (KGE, HSS) against ROCIO_IBEB and Iberia01 |
| FigS11 | cells left out of the Penman–Monteith check (input responsible) and Iberia01 cells screened as benchmark defects (variable responsible) |
| FigS12 | ROCIO_IBEB diagnostics: station, E-OBS and ROCIO_IBEB Tmax trends at the 41 trend-eligible stations of 1951–2022; grid-minus-station series; SPEI-minus-SPI gap and ratio per benchmark |
| PHASE1_DIAGNOSTICS.md | the two diagnostics requested at the audit gate and the excluded-cell summary |
| area_weights_comparison | headline metrics with district-polygon and district-land weights (also in the audit report) |
| Table1–4 | datasets and validation; district trends; decomposition; sensitivity (CSV, Markdown, LaTeX) |
| coupling_detrended.csv, coupling_within_period_trends.csv | step 05c: τ early/late, Δτ with its 95% moving-block bootstrap interval and share of cells with weaker dependence for each region, index and detrending variant; within-period slopes of T*, SPI-3 and SPEI-3 (Tables S8, S9 and S11) |
| pm_drivers.csv | step 05d: Penman–Monteith cross-check by region, 1980–2021: CDH-SPI and HS/PM CDH-SPEI trends and gaps, and April–September input trends (Table S10, Table 4) |
| metrics_master.json | every number intended for the manuscript |

## Phase 2: manuscript (05_manuscript)

```
python3 05_manuscript/tools/build_manuscript.py          # templates -> MD + DOCX (MS, SI, cover letter, highlights)
python3 05_manuscript/tools/verify_manuscript_numbers.py  # independent number check -> verify_manuscript_numbers_report.md
python3 05_manuscript/tools/prose_scan.py                 # banned words and patterns -> build/prose_scan.json
python3 05_manuscript/tools/doi_report.py                 # live DOI/URL checks -> logs/doi_verification_report.csv
```

| File | Content |
|:--|:--|
| `templates/*.md.tmpl` | the prose; every number is a placeholder such as `{{$M\|cdh_spei.full\|slope_per_decade:f3}}` pointing into `metrics_master.json` |
| `tools/mslib.py` | placeholder resolution and formats, citation and reference formatting from the Crossref records in `logs/crossref/` (with documented overrides) |
| `tools/build_manuscript.py` | expands tables (written with placeholders), figures, citations and numbers, logs every binding (`build/bindings_*.json`), converts to DOCX with pandoc (Times New Roman 12 pt, 1.5 spacing, page numbers, line numbers in the manuscript, tables in a landscape section) |
| `tools/verify_manuscript_numbers.py` | re-checks every binding against `metrics_master.json` with its own parser, fails on any numeral outside a placeholder unless it is in an exempt class, ties spelled-out quantities to checks, compares Tables 1–4 with the Phase 1 tables, Tables S8, S9 and S11 with the step 05c tables (and their undetrended τ with step 05), Table S10 with the step 05d table, the unscreened Iberia01 run with its CSV, and the numbers printed in the figures; section F ties statements that name regions or directions of change (for example which regions have a Δτ interval excluding zero) to tests on the stored results |
| `tools/prose_scan.py` | protocol §4.2 vocabulary, openers, constructions, artefacts, native-journalistic idioms, sentences of six words or fewer, repeated connectors, sentence-length statistics |
| `tools/doi_report.py` | compares each printed reference with the registry record fetched live (`logs/crossref/doi_live_check_20261130.json`, `doi_live_check_20261130b.json` for the references added in the pre-submission revision, `url_checks_20261130.json`) |
| `Spain_Compound_Extremes_MS.docx/.md`, `_SI`, `_Cover_Letter`, `_Highlights` | the deliverables |
| `SELF_REVIEW_AUDIT.md` | the four adversarial checks of protocol §4.4, including the attribution check of every cited statement, and the list of every scientific, notation and B2-style change of the 2026-11-30 revisions |

Equations are written as Word (OMML) equations. The LibreOffice in the build
environment has no Math module, so a LibreOffice PDF of the DOCX shows them blank;
Word displays them, and `pandoc file.docx -t markdown` returns them as TeX.

### Pre-submission revision (2026-11-30)

The pre-submission peer review brief added a moving-block bootstrap of the
change in dry–hot dependence (step 05c; Tables S8 and S11), a new step 05d that
explains the Hargreaves–Samani versus Penman–Monteith differences from the input
trends and reports the Penman–Monteith amplification gap (Table S10, Table 4),
an Iberia01 run without the cell screening (step 06b, Text S7), the physical
hypotheses of §5.1, the author block, and a B2-level rewrite of all four
templates. Steps 05c, 05d, 06b, 07 and 08 were re-run (05d takes about 100 s);
no figure changed (all 54 files byte-identical). `SELF_REVIEW_AUDIT.md` lists
every change and the results of the checks.
