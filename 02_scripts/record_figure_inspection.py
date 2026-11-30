#!/usr/bin/env python3
"""Record a visual inspection of the figures for audit assertion 6.

    python3 02_scripts/record_figure_inspection.py notes.json "inspector name"

notes.json maps each figure name to {"notes": "...", "issues": ["...", ...]}.
The PNG/PDF/SVG hashes are stored, so any later change to a figure voids its
inspection until it is looked at again.
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "03_outputs" / "figures"
OUT = ROOT / "logs" / "figure_inspection.json"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(notes_path, inspector):
    notes = json.loads(Path(notes_path).read_text(encoding="utf-8"))
    rec = json.loads(OUT.read_text()) if OUT.exists() else {"figures": {}}
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for name, n in notes.items():
        files = {ext: FIG / f"{name}.{ext}" for ext in ("png", "pdf", "svg")}
        missing = [e for e, p in files.items() if not p.exists()]
        if missing:
            raise SystemExit(f"{name}: missing {missing}")
        rec["figures"][name] = {"sha256_png": sha(files["png"]), "sha256_pdf": sha(files["pdf"]),
                                "sha256_svg": sha(files["svg"]), "inspected_utc": now, "inspector": inspector,
                                "notes": n.get("notes", ""), "issues": n.get("issues", [])}
    OUT.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"recorded {len(notes)} figure inspections in {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "unspecified")
