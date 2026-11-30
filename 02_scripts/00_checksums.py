#!/usr/bin/env python3
"""Write or verify 00_raw/SHA256SUMS (sha256sum format, paths relative to 00_raw).

  python3 02_scripts/00_checksums.py           # verify when the file exists, else write it
  python3 02_scripts/00_checksums.py --write   # (re)write after adding raw data
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "00_raw"
SUMS = RAW / "SHA256SUMS"


def sha256(p, bs=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def files():
    return sorted(p for p in RAW.rglob("*") if p.is_file() and p != SUMS)


def write():
    lines = [f"{sha256(p)}  {p.relative_to(RAW).as_posix()}" for p in files()]
    SUMS.write_text("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} checksums to {SUMS.relative_to(ROOT)}")


def verify():
    want = {}
    for line in SUMS.read_text().splitlines():
        h, rel = line.split("  ", 1)
        want[rel] = h
    have = {p.relative_to(RAW).as_posix() for p in files()}
    bad = [rel for rel, h in want.items() if rel not in have or sha256(RAW / rel) != h]
    extra = sorted(have - set(want))
    for rel in bad:
        print(f"[FAIL] {rel}")
    for rel in extra:
        print(f"[new]  {rel} (not in SHA256SUMS; rerun with --write after checking it)")
    print(f"verified {len(want) - len(bad)}/{len(want)} raw files")
    return not bad


if __name__ == "__main__":
    if "--write" in sys.argv or not SUMS.exists():
        write()
    else:
        sys.exit(0 if verify() else 1)
