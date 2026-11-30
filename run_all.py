#!/usr/bin/env python3
"""Reproduce all tables, figures, and summary metrics from raw inputs in 00_raw/.

    python3 run_all.py            # full pipeline, ends with automated verification
    python3 run_all.py --from 04  # restart at a step (earlier outputs reused)

Exit code is the audit gate's: 0 only when all assertions pass.
Raw inputs can be verified against 00_raw/SHA256SUMS; see README.md for data sources.
"""
import importlib.metadata as md
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
S = ROOT / "02_scripts"
PY = sys.executable

STEPS = [
    ("tests", ["-m", "pytest", "-q", S / "tests"]),
    ("01", [S / "01_ingest_and_qc.py", "all"]),
    ("02", [S / "02_pet_spi_spei.py", "all"]),
    ("03", [S / "03_compound_metrics.py"]),
    ("04", [S / "04_trends_and_fdr.py"]),
    ("05", [S / "05_copula_decomposition.py"]),
    ("05b", [S / "05b_pm_crosscheck.py"]),
    ("05c", [S / "05c_coupling_detrended.py"]),
    ("06", [S / "06_obs_validation.py", "all"]),
    ("06b", [S / "06b_benchmark_diagnostics.py"]),
    ("07", [S / "07_figures_and_tables.py"]),
    ("08", [S / "08_phase1_audit_gate.py"]),
]
if (ROOT / "00_raw" / "eobs_v34_iberia").exists():
    STEPS = [("00", [S / "00_checksums.py"])] + STEPS

PKGS = [
    "numpy", "scipy", "pandas", "netCDF4", "geopandas", "shapely", "pyproj",
    "pyogrio", "statsmodels", "pygam", "pymannkendall", "matplotlib", "PyYAML",
    "pillow", "tabulate", "cmcrameri", "pytest",
]


def session_info():
    info = {
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {},
    }
    for p in PKGS:
        try:
            info["packages"][p] = md.version(p)
        except md.PackageNotFoundError:
            info["packages"][p] = None
    return info


def main():
    start = sys.argv[sys.argv.index("--from") + 1] if "--from" in sys.argv else None
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = {"session": session_info(), "steps": []}
    active = start is None
    code = 1
    for tag, args in STEPS:
        active = active or tag == start
        if not active:
            continue
        t0 = time.time()
        res = subprocess.run([PY, *map(str, args)], cwd=ROOT)
        dt = time.time() - t0
        run["steps"].append({
            "step": tag,
            "args": [str(a) for a in args],
            "seconds": round(dt, 1),
            "returncode": res.returncode,
        })
        print(f"[run_all] step {tag} finished in {dt:.0f} s (exit {res.returncode})", flush=True)
        if tag == "08":
            code = res.returncode
        elif res.returncode != 0:
            print(f"[run_all] stopping: step {tag} failed")
            break
    (logs / f"session_info_{stamp}.json").write_text(json.dumps(run, indent=1))
    sys.exit(code)


if __name__ == "__main__":
    main()
