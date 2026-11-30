#!/usr/bin/env python3
"""Verify and assemble the Iberian E-OBS subsets cut in the browser.

The E-OBS v34.0e files (0.1 deg, Europe, 3-12 GB each) cannot be downloaded
into the analysis workspace directly. A small JavaScript HDF5 reader running in
the PI's browser read every daily chunk over HTTP range requests, copied the
stored values of the Iberian box (lat index 105-192, lon index 150-294) without
any conversion, byte-shuffled them and gzipped them. Each part arrives with a
JSON sidecar holding the SHA-256 of the raw (unshuffled) array, the per-day
count of valid cells and the per-day sum of physical values.

This script
  1. classifies staged files by content (the desktop app may save downloads
     under temporary GUID names),
  2. matches every JSON sidecar to its data part by byte size,
  3. decodes the part, checks the SHA-256 and recomputes the per-day counts and
     sums, and
  4. copies verified parts to 00_raw/eobs_v34_transfer/ under their real names
     and, once all parts of a variable are present, writes one NetCDF file per
     variable to 00_raw/eobs_v34_iberia/ holding the original stored values and
     the original scale_factor/add_offset/_FillValue.

Usage: python 00_assemble_transfers.py <staged_dir> [<staged_dir> ...]
"""
import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRANSFER = ROOT / "00_raw" / "eobs_v34_transfer"
ASSEMBLED = ROOT / "00_raw" / "eobs_v34_iberia"
LOG = ROOT / "logs" / "transfer_verification.json"


def sniff(path: Path) -> str:
    with open(path, "rb") as f:
        head = f.read(8)
    if head[:2] == b"\x1f\x8b":
        return "gzip"
    if head[:1] == b"{":
        return "json"
    if head[:4] == b"\x89HDF":
        return "hdf5"
    if head[:3] == b"CDF":
        return "netcdf3"
    if head[:2] == b"PK":
        return "zip"
    return "unknown"


def is_tar_gz(path: Path) -> bool:
    with gzip.open(path, "rb") as f:
        block = f.read(512)
    return len(block) == 512 and block[257:262] == b"ustar"


def decode_part(gz_path: Path, meta: dict) -> np.ndarray:
    es = int(meta.get("elementSize", 4))
    if "int16" in meta["dtype"]:
        dtype = np.dtype("<i2")
    elif "float32" in meta["dtype"]:
        dtype = np.dtype("<f4")
    else:
        raise ValueError(f"unknown dtype {meta['dtype']}")
    with gzip.open(gz_path, "rb") as f:
        raw = f.read()
    u8 = np.frombuffer(raw, dtype=np.uint8)
    n = u8.size // es
    if n * es != u8.size:
        raise ValueError("size not a multiple of element size")
    # undo the byte shuffle: plane j holds byte j of every element
    unshuf = np.ascontiguousarray(u8.reshape(es, n).T)
    arr = unshuf.view(dtype).reshape(meta["shape"])
    return arr


def verify(arr: np.ndarray, meta: dict) -> dict:
    sha_key = "sha256_raw" if "sha256_raw" in meta else "sha256_raw_float32"
    sha = hashlib.sha256(arr.tobytes(order="C")).hexdigest()
    scale = float(meta.get("scale_factor", 1.0))
    offs = float(meta.get("add_offset", 0.0))
    fill = meta.get("fill", -9999)
    if arr.dtype.kind == "f":
        valid = arr > -9990
    else:
        valid = arr != np.int16(fill)
    ref_cnt = np.asarray(meta["dayCnt"])
    ref = np.asarray(meta["daySum"], dtype=np.float64)
    # The browser recorded day statistics with the rule "raw != fill and raw >
    # -9990"; for int16 variables stored with an add_offset (E-OBS qq) that rule
    # drops valid negative raw values. The SHA-256 is the binding check; the
    # statistics are compared under the rule the browser actually used.
    rules = [valid]
    if arr.dtype.kind != "f":
        rules.append(valid & (arr > -9990))
    cnt_ok, sum_err = False, np.inf
    for v in rules:
        cnt = v.reshape(arr.shape[0], -1).sum(axis=1)
        phys = np.where(v, arr.astype(np.float64) * scale + offs, 0.0)
        sums = phys.reshape(arr.shape[0], -1).sum(axis=1)
        if np.array_equal(cnt, ref_cnt):
            cnt_ok = True
            sum_err = min(sum_err, float(np.max(np.abs(sums - ref) / np.maximum(1.0, np.abs(ref)))))
    return {
        "sha256": sha,
        "sha256_ok": sha == meta[sha_key],
        "daycount_ok": cnt_ok,
        "daysum_max_rel_err": sum_err,
        "daysum_ok": sum_err < 1e-9,
    }


def write_netcdf(variable: str, parts: list) -> Path:
    import netCDF4

    parts = sorted(parts, key=lambda p: p[1]["t0"])
    meta0 = parts[0][1]
    t_all = []
    for gz_path, meta in parts:
        t_all.append((meta["t0"], meta["t1"]))
    for (a0, a1), (b0, b1) in zip(t_all[:-1], t_all[1:]):
        if a1 != b0:
            raise ValueError(f"{variable}: gap between parts {a1} and {b0}")
    t0, t1 = t_all[0][0], t_all[-1][1]
    ny, nx = meta0["shape"][1], meta0["shape"][2]
    # NOTE: the time coordinate stores days since 1950-01-01, so subsets that
    # start later (qq/fg/hu from 1980) keep absolute dates.
    ASSEMBLED.mkdir(parents=True, exist_ok=True)
    out = ASSEMBLED / f"{variable}_iberia.nc"
    tmp = out.with_suffix(".nc.tmp")
    is_int = "int16" in meta0["dtype"]
    with netCDF4.Dataset(tmp, "w", format="NETCDF4") as ds:
        ds.createDimension("time", t1 - t0)
        ds.createDimension("latitude", ny)
        ds.createDimension("longitude", nx)
        tv = ds.createVariable("time", "i4", ("time",))
        tv.units = "days since 1950-01-01 00:00:00"
        tv.calendar = "standard"
        tv[:] = np.arange(t0, t1, dtype=np.int32)
        la = ds.createVariable("latitude", "f8", ("latitude",))
        la.units = "degrees_north"
        la[:] = np.asarray(meta0["lat"])
        lo = ds.createVariable("longitude", "f8", ("longitude",))
        lo.units = "degrees_east"
        lo[:] = np.asarray(meta0["lon"])
        dtype = "i2" if is_int else "f4"
        fill = meta0.get("fill", -9999)
        v = ds.createVariable(
            "data", dtype, ("time", "latitude", "longitude"), zlib=True,
            complevel=2, shuffle=True, chunksizes=(366, ny, nx),
            fill_value=np.int16(fill) if is_int else np.float32(-9999.0))
        v.set_auto_maskandscale(False)
        attrs = meta0.get("attributes", {})
        for k, val in attrs.items():
            if k.startswith("_"):
                continue
            v.setncattr(k, val)
        scale, offset = meta0.get("scale_factor", 1.0), meta0.get("add_offset", 0.0)
        ov_path = TRANSFER / "attribute_overrides.json"
        ov = json.loads(ov_path.read_text()).get(variable, {}) if ov_path.exists() else {}
        if ov:
            # attributes verified against the source file header (see the evidence field)
            scale, offset = ov.get("scale_factor", scale), ov.get("add_offset", offset)
            for k in ("units", "standard_name", "long_name"):
                if k in ov:
                    v.setncattr(k, ov[k])
            v.setncattr("attribute_override", ov.get("evidence", ""))
        if is_int:
            v.scale_factor = np.float32(scale)
            v.add_offset = np.float32(offset)
        for gz_path, meta in parts:
            arr = decode_part(gz_path, meta)
            v[meta["t0"] - t0:meta["t1"] - t0, :, :] = arr
            del arr
        ds.source_file = meta0["file"]
        ds.source_etag = meta0.get("etag", "")
        ds.source_last_modified = meta0.get("lastModified", "")
        ds.source_content_length = int(meta0.get("contentLength", 0))
        ds.source_grid_index_box = (f"lat[{meta0['y0']}:{meta0['y1']}] "
                                    f"lon[{meta0['x0']}:{meta0['x1']}] of "
                                    f"{meta0['gridNY']}x{meta0['gridNX']}")
        ds.note = ("Stored values copied without conversion from E-OBS v34.0e "
                   "(Cornes et al., 2018; ECA&D/C3S). Apply scale_factor and "
                   "add_offset to obtain physical values.")
    tmp.replace(out)
    return out


def main(dirs):
    files = []
    for d in dirs:
        files += [p for p in Path(d).iterdir() if p.is_file()]
    metas, gzs, other = [], [], []
    for p in files:
        kind = sniff(p)
        if kind == "json":
            try:
                m = json.loads(p.read_text())
            except Exception:
                other.append((p, "json-unreadable"))
                continue
            if "variable" in m and "part" in m and "shape" in m:
                metas.append((p, m))
            else:
                other.append((p, "json-other"))
        elif kind == "gzip":
            if is_tar_gz(p):
                other.append((p, "tar.gz"))
            else:
                gzs.append(p)
        else:
            other.append((p, kind))
    by_size = {}
    for g in gzs:
        by_size.setdefault(g.stat().st_size, []).append(g)
    log = json.loads(LOG.read_text()) if LOG.exists() else {"parts": {}}
    TRANSFER.mkdir(parents=True, exist_ok=True)
    for mp, m in metas:
        key = f"{m['variable']}_{m['part']}"
        if log["parts"].get(key, {}).get("status") == "PASS":
            continue
        cands = by_size.get(int(m["gzBytes"]), [])
        if not cands:
            print(f"[wait] {key}: data part not staged yet")
            continue
        ok = None
        for g in cands:
            arr = decode_part(g, m)
            res = verify(arr, m)
            del arr
            if res["sha256_ok"] and res["daycount_ok"] and res["daysum_ok"]:
                ok = (g, res)
                break
        if ok is None:
            print(f"[FAIL] {key}: no candidate passed verification")
            log["parts"][key] = {"status": "FAIL"}
            continue
        g, res = ok
        ext = ".f32s.gz" if "sha256_raw_float32" in m else ".raws.gz"
        dst = TRANSFER / f"{key}{ext}"
        shutil.copyfile(g, dst)
        (TRANSFER / f"{key}.json").write_text(json.dumps(m))
        log["parts"][key] = {"status": "PASS", "variable": m["variable"],
                             "part": m["part"], "t0": m["t0"], "t1": m["t1"],
                             **res}
        print(f"[ok]   {key}: sha256 match, day counts and sums match "
              f"(max rel err {res['daysum_max_rel_err']:.1e})")
    # assemble complete variables
    groups = {}
    for key, rec in log["parts"].items():
        if rec.get("status") == "PASS":
            groups.setdefault(rec["variable"], []).append(rec)
    for var, recs in groups.items():
        recs = sorted(recs, key=lambda r: r["t0"])
        meta0 = json.loads((TRANSFER / f"{var}_{recs[0]['part']}.json").read_text())
        n_total = meta0["gridNT"]
        covered = sum(r["t1"] - r["t0"] for r in recs)
        contiguous = all(a["t1"] == b["t0"] for a, b in zip(recs[:-1], recs[1:]))
        complete = contiguous and recs[-1]["t1"] == n_total and (
            recs[0]["t0"] == 0 or recs[0]["t0"] == meta0.get("t0_expected", recs[0]["t0"]))
        expected = n_total - recs[0]["t0"]
        if not complete or covered != expected:
            print(f"[part] {var}: {covered}/{expected} days verified so far")
            continue
        out = ASSEMBLED / f"{var}_iberia.nc"
        if out.exists():
            continue
        parts = []
        for r in recs:
            mpath = TRANSFER / f"{var}_{r['part']}.json"
            m = json.loads(mpath.read_text())
            g = TRANSFER / (f"{var}_{r['part']}" + (".f32s.gz" if "sha256_raw_float32" in m else ".raws.gz"))
            parts.append((g, m))
        path = write_netcdf(var, parts)
        log.setdefault("assembled", {})[var] = str(path.relative_to(ROOT))
        print(f"[nc]   {var}: wrote {path.relative_to(ROOT)}")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(json.dumps(log, indent=1))
    for p, kind in other:
        print(f"[skip] {p.name}: {kind}")


if __name__ == "__main__":
    main(sys.argv[1:])
