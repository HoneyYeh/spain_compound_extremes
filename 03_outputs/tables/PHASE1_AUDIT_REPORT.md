# Phase 1 audit report

status = PASS

Generated 2026-11-30 15:47 UTC by `02_scripts/08_phase1_audit_gate.py`.

| # | Assertion | Result |
|---|---|---|
| 1 | No NaN/Inf in masked mainland outputs | PASS |
| 2 | District land area (MITECO land polygons) within +/-1 % of AreaRBDExc; E-OBS coverage reported | PASS |
| 3 | No summer P25 = 0 artefacts in SPI/SPEI definitions | PASS |
| 4 | Copula decomposition closure |sum - obs| < 1e-6 | PASS |
| 5 | Lag-0 anomaly correlation >> lag +/-1 in all station-to-grid consistency checks | PASS |
| 6 | All main and SI figures rendered (PDF + SVG + PNG) and visually inspected | PASS |

## 1. NaN/Inf scan

```
{
 "files": {
  "monthly_eobs.nc": "ok",
  "indices.nc": "ok",
  "compound_annual.nc": "ok",
  "cell_trends.nc": "ok",
  "copula_cells.nc": "ok",
  "indices_pm.nc": "ok",
  "pm_cells.nc": "ok"
 },
 "tables": {
  "regional_trends.csv": 0,
  "amplification_gap.csv": 0,
  "copula_decomposition.csv": 0,
  "counterfactual_trends.csv": 0,
  "regional_annual_series.csv": 0,
  "metrics_master.json": 0
 },
 "pm_cells_excluded_incomplete_radiation": 805
}
```

## 2. District land areas

(a) Assertion: MITECO land polygons (district polygon minus the MITECO coastal water bodies, areas in EPSG:3035) against the official terrestrial area AreaRBDExc.

| code   | name                                   | AreaRBD_km2   | AreaRBDExc_km2   | coastal_water_removed_km2   | land_polygon_km2   | closure_pct   | pass   |
|:-------|:---------------------------------------|:--------------|:-----------------|:----------------------------|:-------------------|:--------------|:-------|
| ES010  | MIÑO-SIL                               | 17573.15      | 17556.96         | 16.19                       | 17556.96           | +0.0000       | True   |
| ES014  | GALICIA-COSTA                          | 16299.67      | 13104.38         | 3195.29                     | 13104.38           | -0.0000       | True   |
| ES017  | CANTÁBRICO ORIENTAL                    | 6391.50       | 5811.28          | 580.22                      | 5811.28            | +0.0000       | True   |
| ES018  | CANTÁBRICO OCCIDENTAL                  | 18977.11      | 17427.09         | 1550.02                     | 17427.09           | +0.0000       | True   |
| ES020  | DUERO                                  | 78887.76      | 78887.76         | 0.00                        | 78887.77           | +0.0000       | True   |
| ES030  | TAJO                                   | 55782.40      | 55782.40         | 0.00                        | 55782.40           | -0.0000       | True   |
| ES040  | GUADIANA                               | 55537.58      | 55476.05         | 61.53                       | 55476.05           | -0.0000       | True   |
| ES050  | GUADALQUIVIR                           | 57685.80      | 57195.85         | 489.95                      | 57195.85           | +0.0000       | True   |
| ES060  | CUENCAS MEDITERRÁNEAS ANDALUZAS        | 20018.39      | 17952.35         | 2066.04                     | 17952.35           | -0.0000       | True   |
| ES063  | GUADALETE Y BARBATE                    | 6499.10       | 5964.36          | 534.74                      | 5964.36            | +0.0000       | True   |
| ES064  | TINTO, ODIEL Y PIEDRAS                 | 4945.66       | 4768.02          | 177.64                      | 4768.02            | -0.0000       | True   |
| ES070  | SEGURA                                 | 20241.38      | 19032.60         | 1208.78                     | 19032.60           | +0.0000       | True   |
| ES080  | JÚCAR                                  | 44888.79      | 42756.33         | 2132.46                     | 42756.33           | -0.0000       | True   |
| ES091  | EBRO                                   | 85946.66      | 85634.13         | 312.53                      | 85634.13           | -0.0000       | True   |
| ES100  | DISTRITO DE CUENCA FLUVIAL DE CATALUÑA | 18042.14      | 16441.20         | 1600.94                     | 16441.20           | +0.0000       | True   |

(b) Reported, not asserted: land of each district that falls inside valid E-OBS cells (the area the regional weights cover; weights are never rescaled). Land outside valid cells is split into cells the E-OBS land-sea mask treats as sea (no data) and cells removed by the completeness QC. previous_offset_pct is the earlier check (district polygon including coastal waters, valid cells, vs AreaRBDExc); it equals coastal water inside valid cells minus land outside valid cells.

| code   | land_polygon_km2   | land_in_valid_eobs_km2   | coverage_pct   | land_in_eobs_sea_cells_km2   | land_in_qc_failed_cells_km2   | previous_offset_pct   | coastal_water_in_valid_cells_km2   |
|:-------|:-------------------|:-------------------------|:---------------|:-----------------------------|:------------------------------|:----------------------|:-----------------------------------|
| ES010  | 17557.0            | 17557.0                  | 100.00         | 0.0                          | 0.0                           | +0.071                | 12.5                               |
| ES014  | 13104.4            | 12586.6                  | 96.05          | 517.8                        | 0.0                           | +1.464                | 709.6                              |
| ES017  | 5811.3             | 5633.5                   | 96.94          | 177.8                        | 0.0                           | -1.453                | 93.3                               |
| ES018  | 17427.1            | 17130.3                  | 98.30          | 296.8                        | 0.0                           | +1.783                | 607.5                              |
| ES020  | 78887.8            | 78887.8                  | 100.00         | 0.0                          | 0.0                           | +0.000                | 0.0                                |
| ES030  | 55782.4            | 55782.4                  | 100.00         | 0.0                          | 0.0                           | +0.000                | 0.0                                |
| ES040  | 55476.1            | 55454.6                  | 99.96          | 21.4                         | 0.0                           | -0.036                | 1.5                                |
| ES050  | 57195.9            | 57112.4                  | 99.85          | 83.5                         | 0.0                           | -0.090                | 32.2                               |
| ES060  | 17952.3            | 17412.9                  | 97.00          | 539.4                        | 0.0                           | -0.084                | 524.3                              |
| ES063  | 5964.4             | 5802.9                   | 97.29          | 161.4                        | 0.0                           | +0.020                | 162.6                              |
| ES064  | 4768.0             | 4736.5                   | 99.34          | 31.5                         | 0.0                           | +0.128                | 37.7                               |
| ES070  | 19032.6            | 18700.8                  | 98.26          | 331.8                        | 0.0                           | -0.831                | 173.6                              |
| ES080  | 42756.3            | 42412.1                  | 99.19          | 344.2                        | 0.0                           | +0.143                | 405.3                              |
| ES091  | 85634.1            | 85533.7                  | 99.88          | 100.5                        | 0.0                           | -0.068                | 42.5                               |
| ES100  | 16441.2            | 15951.6                  | 97.02          | 489.6                        | 0.0                           | -1.151                | 300.4                              |

Districts with less than 99.5 % land coverage: ES014 96.05 % (517.8 km² in E-OBS sea cells, 0.0 km² in QC-failed cells), ES017 96.94 % (177.8 km² in E-OBS sea cells, 0.0 km² in QC-failed cells), ES018 98.30 % (296.8 km² in E-OBS sea cells, 0.0 km² in QC-failed cells), ES060 97.00 % (539.4 km² in E-OBS sea cells, 0.0 km² in QC-failed cells), ES063 97.29 % (161.4 km² in E-OBS sea cells, 0.0 km² in QC-failed cells), ES064 99.34 % (31.5 km² in E-OBS sea cells, 0.0 km² in QC-failed cells), ES070 98.26 % (331.8 km² in E-OBS sea cells, 0.0 km² in QC-failed cells), ES080 99.19 % (344.2 km² in E-OBS sea cells, 0.0 km² in QC-failed cells), ES100 97.02 % (489.6 km² in E-OBS sea cells, 0.0 km² in QC-failed cells).

## 3. Zero-precipitation artefacts (recomputed from monthly P)

```
{
 "P3": {
  "months": [
   4,
   5,
   6,
   7,
   8,
   9
  ],
  "cellmonths_P25_zero_all": 226,
  "cellmonths_P25_zero_evaluable": 0,
  "cellmonths_q_ge_0.1587_evaluable": 0
 },
 "P6": {
  "months": [
   4
  ],
  "cellmonths_P25_zero_all": 0,
  "cellmonths_P25_zero_evaluable": 0,
  "cellmonths_q_ge_0.1587_evaluable": 0
 },
 "P7": {
  "months": [
   4
  ],
  "cellmonths_P25_zero_all": 0,
  "cellmonths_P25_zero_evaluable": 0,
  "cellmonths_q_ge_0.1587_evaluable": 0
 },
 "spei3_undefined_values": 0,
 "spei6_undefined_values": 0,
 "spei7_undefined_values": 0,
 "step03_remaining_P25_zero_in_evaluable_spi3": 0,
 "step03_non_evaluable_cellmonths_warm": 477
}
```

## 4. Copula closure

```
{
 "n_rows": 46,
 "regions": 23,
 "max_abs_residual_recomputed": 2.220446049250313e-16,
 "max_abs_residual_cellwise_check": 2.220446049250313e-16,
 "max_abs_residual_dP_plus_dPET_vs_dD": 2.220446049250313e-16,
 "tolerance": 1e-06
}
```

## 5. Calendar alignment

Station-to-grid consistency check (assertion). Most of these ECA&D/AEMET stations also enter E-OBS, so this tests gridding and dating, not independent skill:

| variable   | stations_monthly   | monthly_lag0_median   | monthly_maxlag1_median   | monthly_min_margin   | monthly_fail   | stations_daily   | daily_lag0_median   | daily_maxlag1_median   | daily_min_margin   | daily_fail   |
|:-----------|:-------------------|:----------------------|:-------------------------|:---------------------|:---------------|:-----------------|:--------------------|:-----------------------|:-------------------|:-------------|
| pr         | 65                 | 0.9821                | 0.09795                  | 0.7262               | 0              | 65               | 0.9641              | 0.2229                 | 0.4263             | 0            |
| tx         | 52                 | 0.9971                | 0.3448                   | 0.2625               | 0              | 52               | 0.9969              | 0.6701                 | 0.2379             | 0            |
| tn         | 52                 | 0.9947                | 0.3215                   | 0.2116               | 0              | 52               | 0.9945              | 0.6103                 | 0.2097             | 0            |

Grid vs grid, cross-product (supplementary; a date shift would make a lag +/-1 correlation exceed lag 0):

| benchmark   | variable   | n_cells   | median_anom_r   | median_anom_r_lag_m1   | median_anom_r_lag_p1   | min_lag0_minus_maxlag1   | n_cells_lag0_not_max   | n_cells_lagdiff_lt_0p2   | n_cells_screened_out   |
|:------------|:-----------|:----------|:----------------|:-----------------------|:-----------------------|:-------------------------|:-----------------------|:-------------------------|:-----------------------|
| ROCIO_IBEB  | pr         | 5203      | 0.9212          | 0.1025                 | 0.1053                 | 0.5672                   | 0                      | 0                        |                        |
| ROCIO_IBEB  | tx         | 5203      | 0.9512          | 0.244                  | 0.245                  | 0.3857                   | 0                      | 0                        |                        |
| ROCIO_IBEB  | tn         | 5203      | 0.8983          | 0.239                  | 0.2434                 | 0.3398                   | 0                      | 0                        |                        |
| Iberia01    | pr         | 4830      | 0.9293          | 0.1426                 | 0.1535                 | 0.5978                   | 0                      | 0                        | 524                    |
| Iberia01    | tx         | 4830      | 0.8747          | 0.2204                 | 0.2279                 | 0.05802                  | 0                      | 1                        | 524                    |
| Iberia01    | tn         | 4830      | 0.7854          | 0.2232                 | 0.2228                 | 0.07934                  | 0                      | 4                        | 524                    |

## 6. Figures

| figure                            | pdf   | svg   | png_px    | png_dpi   | png   | inspected   | open_issues   | pass   |
|:----------------------------------|:------|:------|:----------|:----------|:------|:------------|:--------------|:-------|
| Fig1_study_domain                 | True  | True  | 2085x1579 | 300       | True  | True        | 0             | True   |
| Fig2_cdh_spi_vs_spei              | True  | True  | 2092x1730 | 300       | True  | True        | 0             | True   |
| Fig3_evaporative_gap              | True  | True  | 2092x1912 | 300       | True  | True        | 0             | True   |
| Fig4_preconditioning_day_night    | True  | True  | 2092x1868 | 300       | True  | True        | 0             | True   |
| Fig5_driver_decomposition         | True  | True  | 2092x1792 | 300       | True  | True        | 0             | True   |
| Fig6_observational_audit          | True  | True  | 2116x1912 | 300       | True  | True        | 0             | True   |
| FigS1_hot_dry_months              | True  | True  | 2092x798  | 300       | True  | True        | 0             | True   |
| FigS2_warm_season_climate         | True  | True  | 2092x798  | 300       | True  | True        | 0             | True   |
| FigS3_precip_and_tropical_nights  | True  | True  | 2092x834  | 300       | True  | True        | 0             | True   |
| FigS4_nocturnal_and_heatwaves     | True  | True  | 2092x798  | 300       | True  | True        | 0             | True   |
| FigS5_precond_and_pet_sensitivity | True  | True  | 2092x866  | 300       | True  | True        | 0             | True   |
| FigS6_zero_precip_mask            | True  | True  | 982x1072  | 300       | True  | True        | 0             | True   |
| FigS7_threshold_sensitivity       | True  | True  | 2092x862  | 300       | True  | True        | 0             | True   |
| FigS8_copula_components_spi       | True  | True  | 2092x798  | 300       | True  | True        | 0             | True   |
| FigS9_district_series             | True  | True  | 2092x1372 | 300       | True  | True        | 0             | True   |
| FigS10_validation_skill           | True  | True  | 1792x772  | 300       | True  | True        | 0             | True   |
| FigS11_excluded_cells             | True  | True  | 2092x1072 | 300       | True  | True        | 0             | True   |
| FigS12_benchmark_diagnostics      | True  | True  | 2155x817  | 300       | True  | True        | 0             | True   |

## Area weights: district polygons vs district land (PI decision, 2026-11-30)

Regional means now weight every valid E-OBS cell by the land area of the district inside it (district polygon minus MITECO coastal water bodies); coastal water no longer counts and nothing is rescaled. Previous values: the same pipeline with district-polygon weights (saved in `logs/reference_polygon_weights/`). Mainland Spain unless stated.

| metric                                             | polygon weights (previous)   | land weights (current)   | change    |
|:---------------------------------------------------|:-----------------------------|:-------------------------|:----------|
| CDH-SPI trend 1951-2025 (months/season/decade)     | 0.0738                       | 0.0741                   | +0.0003   |
| CDH-SPI Mann-Kendall p                             | 1.762e-04                    | 1.638e-04                | -1.24e-05 |
| CDH-SPI BH-FDR q                                   | 4.069e-04                    | 3.789e-04                | -2.79e-05 |
| CDH-SPEI trend 1951-2025 (months/season/decade)    | 0.1537                       | 0.1543                   | +0.0006   |
| CDH-SPEI Mann-Kendall p                            | 9.188e-07                    | 9.188e-07                | +0.00e+00 |
| CDH-SPEI BH-FDR q                                  | 4.574e-06                    | 4.555e-06                | -1.97e-08 |
| CDH-SPEI trend 1981-2025                           | 0.2464                       | 0.2475                   | +0.0011   |
| CDH-SPEI trend 1991-2025                           | 0.2310                       | 0.2318                   | +0.0008   |
| CDH-SPEI trend 1951-2021                           | 0.1255                       | 0.1262                   | +0.0006   |
| SPEI-SPI gap 1951-2025                             | 0.0798                       | 0.0802                   | +0.0004   |
| gap 95% CI                                         | [0.0507, 0.1082]             | [0.0509, 0.1087]         |           |
| SPEI/SPI trend ratio                               | 2.082                        | 2.082                    | +0.001    |
| CDH-SPEI GAM rate 1951-1980                        | 0.0711                       | 0.0714                   | +0.0003   |
| CDH-SPEI GAM rate 1981-2000                        | 0.1683                       | 0.1691                   | +0.0007   |
| CDH-SPEI GAM rate 2001-2025                        | 0.2383                       | 0.2392                   | +0.0009   |
| CDH-SPEI Pettitt change year                       | 1989                         | 1989                     | +0        |
| Pre-CDH SPEI-6 (fraction of years) trend 1951-2025 | 0.0286                       | 0.0287                   | +0.0001   |
| CDH-Tmin trend 1951-2025                           | 0.1070                       | 0.1073                   | +0.0003   |
| Copula CDH-SPEI total change (months/season)       | 0.6000                       | 0.6022                   | +0.0022   |
| Copula CDH-SPEI ΔT (months/season)                 | 0.3206                       | 0.3213                   | +0.0007   |
| Copula CDH-SPEI ΔPET (months/season)               | 0.1862                       | 0.1873                   | +0.0011   |
| Copula CDH-SPEI ΔP (months/season)                 | 0.0935                       | 0.0938                   | +0.0003   |
| Copula CDH-SPEI ΔC (months/season)                 | 0.0100                       | 0.0101                   | +0.0002   |
| Copula CDH-SPEI I (months/season)                  | -0.0103                      | -0.0104                  | -0.0001   |
| PM check: Hargreaves CDH-SPEI trend 1980-2021      | 0.1547                       | 0.1547                   | +0.0000   |
| PM check: Penman-Monteith CDH-SPEI trend 1980-2021 | 0.1690                       | 0.1690                   | +0.0001   |
| Spread Monte Carlo CDH-SPEI 5-95 %                 | [0.1462, 0.1581]             | [0.1468, 0.1587]         |           |
| Tmax trend 1951-2022, E-OBS / ROCIO_IBEB           | 0.3136 / 0.2186              | 0.3143 / 0.2188          |           |
| CDH-SPEI trend 1951-2022, E-OBS / ROCIO_IBEB       | 0.1597 / 0.1074              | 0.1602 / 0.1075          |           |
| Domain cells                                       | 5354                         | 5354                     | +0        |
| Cells without complete Penman-Monteith inputs      | 805                          | 805                      | +0        |
| Iberia01 cells screened out                        | 524                          | 524                      | +0        |
| Largest district change in CDH-SPEI trend (ES014)  | 0.1085                       | 0.1123                   | +0.0038   |

## Station tiers (one definition for Fig. 6, Table 1, this report and the manuscript)

| Tier | Definition | P | Tmax | Tmin |
|---|---|---:|---:|---:|
| Matched | ECA&D non-blended AEMET stations whose E-OBS cell lies in the analysis domain (67 stations); columns: matched stations with a daily series of the variable | 65 | 52 | 52 |
| Monthly anomaly r | stations with at least 120 valid monthly values (a month is valid with at most 10% missing days); monthly anomaly correlation | 65 | 52 | 52 |
| Long-term anchor | record begins in or before 1951 and continues to 2025 or later, with at least 80% of the 1951-2025 months valid | 27 | 30 | 30 |
| Long-term anchor, homogeneous | long-term anchors without a break in the station-minus-E-OBS Apr-Sep difference series (Pettitt p < 0.01 with a shift above 0.5 °C, or 15% of the warm-season mean for P) | 26 | 26 | 26 |
| Trend-eligible 1951-2025 | at least 80% of the Apr-Sep seasons of the trend window have at least 4 valid months (E-OBS masked to the same months); these stations carry the trends in Fig. 6c,f | 40 | 42 | 42 |
| Trend-eligible 1981-2025 | as above, 1981-2025 window | 50 | 45 | 46 |
| Trend-eligible 1951-2022 | as above, ROCIO_IBEB common window (diagnostic D1) | - | 41 | 41 |
| CDH skill | P, Tmax and Tmin valid together in at least 50% of the 1951-2025 months (Heidke skill of compound months) | 48 | 48 | 48 |

All long-term anchors are trend-eligible for 1951-2025 (anchors without a 1951-2025 trend: P 0, Tmax 0, Tmin 0). Stations with all three variables as long-term anchors: 20. Thresholds are read from `config/analysis_config.yml` (validation block); step 08 recomputes the long-term flag from the record span and completeness and stops on any mismatch.

## Diagnostics requested at the gate (2026-11-30)

Full tables: `PHASE1_DIAGNOSTICS.md`; figures S11 and S12; data in `04_validation/diag_*.csv`.

### (i) ROCIO_IBEB Tmax trend at the trend-eligible station locations, 1951-2022

Of the 42 trend-eligible Tmax stations for 1951-2025, 41 are also trend-eligible for 1951-2022 (at least 80 % of the 72 Apr-Sep seasons; all 42 with at least two thirds). Apr-Sep Tmax trend, median over stations (°C per decade): station 0.363, E-OBS cell 0.363, ROCIO_IBEB point 0.232. Paired differences: E-OBS minus station -0.011 (Wilcoxon p = 0.156), ROCIO_IBEB minus station -0.146 (p = 2.5e-09). Homogeneous long-term anchors (n = 26): station 0.363, E-OBS 0.373, ROCIO_IBEB 0.228. The ROCIO_IBEB point series track the stations month to month (median anomaly r = 0.949), but their difference to the stations drifts from 0.31 °C (1951-1980) to -0.36 °C (1993-2022), Pettitt change 1991.

### (ii) Evaporative amplification in the benchmarks (mainland, identical cells and years)

| Product | Period | CDH-SPI | CDH-SPEI | Ratio [95% CI] | Gap [95% CI] | Gap minus E-OBS [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| E-OBS | 1951-2022 | 0.080 | 0.160 | 2.00 [1.65, 2.64] | 0.080 [0.051, 0.113] | - |
| ROCIO_IBEB | 1951-2022 | 0.066 | 0.108 | 1.64 [1.36, 2.11] | 0.042 [0.021, 0.066] | -0.038 [-0.051, -0.027] |
| P E-OBS + T ROCIO_IBEB | 1951-2022 | 0.058 | 0.103 | 1.76 [1.42, 2.44] | 0.044 [0.022, 0.070] | -0.036 [-0.048, -0.023] |
| P ROCIO_IBEB + T E-OBS | 1951-2022 | 0.089 | 0.167 | 1.87 [1.58, 2.29] | 0.078 [0.049, 0.110] | -0.002 [-0.005, 0.000] |
| E-OBS | 1971-2015 | 0.113 | 0.206 | 1.83 [1.47, 2.64] | 0.094 [0.050, 0.135] | - |
| Iberia01 | 1971-2015 | 0.086 | 0.132 | 1.55 [1.22, 2.27] | 0.047 [0.016, 0.080] | -0.047 [-0.070, -0.023] |

Trends in months per Apr-Sep season per decade; 95 % CIs from a moving-block bootstrap of residuals (the same resamples for all products of a period, so the gap difference is paired).

Factorial check: with E-OBS precipitation and ROCIO_IBEB temperature the gap is 0.044 (ROCIO_IBEB alone 0.042); with ROCIO_IBEB precipitation and E-OBS temperature it is 0.078 (E-OBS alone 0.080). Apr-Sep Tmax trend on these cells: E-OBS 0.314, ROCIO_IBEB 0.219 °C per decade; Hargreaves PET 10.4 and 6.1 mm per decade.

### Excluded cells

Penman-Monteith check: 805 of 5354 domain cells (15.0 %; 15.5 % of the area) lack a complete input record; 805 of them have months with radiation (qq) gaps and 794 have gaps in radiation only. Iberia01: 524 cells (9.8 %) screened out (P only 0, Tmax only 73, Tmin only 246, several 205). Breakdown by district, regime and elevation band in `PHASE1_DIAGNOSTICS.md`.

## Protocol deviations approved by the PI (2026-11-30)

1. Python instead of R.
2. A 7-month October-April accumulation (SPI-7/SPEI-7 at April) added to the 6-month November-April window.
3. Penman-Monteith cross-check restricted to 1980-2021, with the recovered E-OBS wind scale factor (0.01).
4. 27 long-term anchor stations for precipitation instead of 30 (30 for Tmax, 30 for Tmin; tiers defined in the station-tier table). The ECA&D/AEMET station comparison is a station-to-grid consistency check, not independent validation, because most of these stations also enter E-OBS; cross-product validation relies on ROCIO_IBEB and Iberia01.
5. SPREAD and STEAD omitted; ROCIO_IBEB is the high-resolution national benchmark over the full overlap period, 1951-01-01 to 2022-12-31 (daily; 26298 days, 0 missing, for precipitation, Tmax and Tmin alike; read from the files).

## Informative checks (not part of the six assertions)

```
{
 "fdr_recheck": {
  "max_abs_q_difference_recomputed": 6.286204196070955e-16,
  "table2_present": true
 },
 "station_anchor": {
  "required_min_long_term": 30,
  "_definitions": {
   "matched": "ECA&D non-blended AEMET stations whose E-OBS cell lies in the analysis domain",
   "with_series": "matched stations with a daily series of the variable",
   "monthly_r": "stations with at least 120 valid monthly values (a month is valid with at most 10% missing days); monthly anomaly correlation",
   "long_term_anchor": "record begins in or before 1951 and continues to 2025 or later, with at least 80% of the 1951-2025 months valid",
   "long_term_anchor_homogeneous": "long-term anchors without a break in the station-minus-E-OBS Apr-Sep difference series (Pettitt p < 0.01 with a shift above 0.5 \u00b0C, or 15% of the warm-season mean for P)",
   "trend_eligible": "at least 80% of the Apr-Sep seasons of the trend window have at least 4 valid months (E-OBS masked to the same months); these stations carry the trends in Fig. 6c,f",
   "cdh_skill": "P, Tmax and Tmin valid together in at least 50% of the 1951-2025 months (Heidke skill of compound months)"
  },
  "matched": 67,
  "pr": {
   "with_series": 65,
   "monthly_r": 65,
   "long_term_anchor": 27,
   "long_term_anchor_homogeneous": 26,
   "trend_eligible_1951_2025": 40,
   "trend_eligible_1981_2025": 50,
   "long_term_anchors_not_trend_eligible": 0
  },
  "tx": {
   "with_series": 52,
   "monthly_r": 52,
   "long_term_anchor": 30,
   "long_term_anchor_homogeneous": 26,
   "trend_eligible_1951_2025": 42,
   "trend_eligible_1981_2025": 45,
   "long_term_anchors_not_trend_eligible": 0,
   "trend_eligible_1951_2022": 41,
   "long_term_anchor_homogeneous_1951_2022": 26
  },
  "tn": {
   "with_series": 52,
   "monthly_r": 52,
   "long_term_anchor": 30,
   "long_term_anchor_homogeneous": 26,
   "trend_eligible_1951_2025": 42,
   "trend_eligible_1981_2025": 46,
   "long_term_anchors_not_trend_eligible": 0,
   "trend_eligible_1951_2022": 41,
   "long_term_anchor_homogeneous_1951_2022": 26
  },
  "long_term_anchor_all_three": 20,
  "cdh_skill": 48
 }
}
```
