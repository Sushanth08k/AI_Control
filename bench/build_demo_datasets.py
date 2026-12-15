"""Build isolated, per-domain demo copies of the bank databases.

    python -m bench.build_demo_datasets [--add-documented-findings]

Layout (file names are the ones BankDatabaseRegistry expects, so no code change is needed):

    datasets/demo/data_archival/db/{bank_core.db, bank_archive.db}
    datasets/demo/vulnerability_management/db/{bank_core.db, bank_archive.db}
    datasets/demo/manifest.json

Rules this script enforces:
* the original bank_core.db and bank_archive.db are only ever opened read-only, and their
  SHA-256 is checked before and after the build;
* Data Archival copies are exact copies (no rows added, none changed);
* with --add-documented-findings, the Vulnerability Management copy of db_vulnerabilities
  gets V-1001..V-1003 using only values stated in the synthetic evidence documents. Every
  inserted value carries a source file, line and verbatim quote, and the build fails if a
  quote is not found in its source file. Fields no document states are NULL. Because the
  original schema declares cve_id and cvss_score NOT NULL and no document states them, the
  copy's table is rebuilt with those two columns nullable; existing rows are copied verbatim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "datasets" / "demo"
DB_FILES = ("bank_core.db", "bank_archive.db")
DOMAINS = ("data_archival", "vulnerability_management")
VM_DIR = ROOT / "ai_controls_unstructured_sample_evidence" / "vulnerability_management"
RELAXED_COLUMNS = ("cve_id", "cvss_score")


def _src(name: str, line: int, quote: str, page: int | None = None) -> Dict[str, Any]:
    """Source of one value. For PDFs, `line` is the line of the page's extracted text (PyMuPDF)."""
    entry = {"file": f"ai_controls_unstructured_sample_evidence/vulnerability_management/{name}",
             "line": line, "quote": quote}
    if page is not None:
        entry["page"] = page
    return entry


VM02 = "VM-02_monthly_vulnerability_assessment.pdf"


def _vm02(line: int, quote: str) -> Dict[str, Any]:
    return _src(VM02, line, quote, page=1)


# Values stated in VM-04 (scan observations, line numbers of the file) and VM-05 (scanner log).
# Column -> (value, [sources], note). Columns absent here are inserted as NULL.
DOCUMENTED_FINDINGS: Dict[str, Dict[str, Any]] = {
    "V-1001": {
        "database_name": ("APP-TEST-01", [_src("VM-04_scan_observations.txt", 7, "Asset: APP-TEST-01"),
                                          _vm02(8, "Asset APP-TEST-01: one Critical finding, discovered 2026-11-10, status Open."),
                                          _src("VM-05_scanner_activity.log", 3, "asset=APP-TEST-01 finding=V-1001")],
                          "Affected asset; database_name is the table's affected-system column."),
        "severity": ("CRITICAL", [_vm02(23, "V-1001 / Critical"), _src("VM-04_scan_observations.txt", 8, "Severity: Critical"),
                                  _src("VM-05_scanner_activity.log", 3, "finding=V-1001 severity=CRITICAL")], None),
        "discovered_at": ("2026-11-10", [_vm02(24, "2026-11-10"), _src("VM-04_scan_observations.txt", 9, "Discovered: 2026-11-10")], None),
        "status": ("OPEN", [_vm02(25, "Open at assessment"), _src("VM-04_scan_observations.txt", 10, "Current status: Open")],
                   "Mapped to the table's existing status vocabulary (OPEN)."),
    },
    "V-1002": {
        "database_name": ("DB-TEST-02", [_src("VM-04_scan_observations.txt", 15, "Asset: DB-TEST-02"),
                                         _src("VM-05_scanner_activity.log", 4, "asset=DB-TEST-02 finding=V-1002")],
                          "Affected asset; database_name is the table's affected-system column."),
        "severity": ("HIGH", [_vm02(26, "V-1002 / High"), _src("VM-04_scan_observations.txt", 16, "Severity: High")], None),
        "discovered_at": ("2026-11-01", [_vm02(27, "2026-11-01"), _src("VM-04_scan_observations.txt", 17, "Discovered: 2026-11-01")], None),
        "status": ("IN_PROGRESS", [_vm02(28, "In Progress"), _src("VM-04_scan_observations.txt", 18, "Current status: In Progress")],
                   "Mapped to the table's existing status vocabulary (IN_PROGRESS)."),
    },
    "V-1003": {
        "database_name": ("WEB-TEST-03", [_src("VM-04_scan_observations.txt", 22, "Asset: WEB-TEST-03"),
                                          _src("VM-05_scanner_activity.log", 5, "asset=WEB-TEST-03 finding=V-1003")],
                          "Affected asset; database_name is the table's affected-system column."),
        "severity": ("MEDIUM", [_vm02(29, "V-1003 / Medium"), _src("VM-04_scan_observations.txt", 23, "Severity: Medium")], None),
        "discovered_at": ("2026-10-15", [_vm02(30, "2026-10-15"), _src("VM-04_scan_observations.txt", 24, "Discovered: 2026-10-15")], None),
        "status": ("CLOSED", [_vm02(31, "Closed; validation absent"), _src("VM-04_scan_observations.txt", 25, "Current status: Closed"),
                              _src("VM-05_scanner_activity.log", 7, "ticket=V-1003 status=closed")],
                   "Mapped to the table's existing status vocabulary (CLOSED)."),
        "remediation_verified": (0, [_vm02(31, "Closed; validation absent"), 
            _src("VM-04_scan_observations.txt", 26, "a post-remediation validation result was not attached"),
            _src("VM-05_scanner_activity.log", 8, "ticket=V-1003 validation_evidence=not_found"),
        ], "INTERPRETATION: the documents state validation evidence was not found/attached; recorded as not verified."),
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def table_counts(path: Path) -> Dict[str, int]:
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        names = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        return {n: con.execute(f'SELECT COUNT(*) FROM "{n}"').fetchone()[0] for n in names}
    finally:
        con.close()


def copy_readonly(src: Path, dst: Path) -> None:
    """Byte-for-byte file copy; the source is only read."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("", "-wal", "-shm", "-journal"):
        stale = Path(str(dst) + suffix)
        if stale.exists():
            stale.unlink()
    shutil.copyfile(src, dst)


def verify_quotes() -> None:
    for entity, fields in DOCUMENTED_FINDINGS.items():
        for column, (_, sources, _) in fields.items():
            for s in sources:
                path = ROOT / s["file"]
                if path.suffix.lower() == ".pdf":
                    import pymupdf

                    with pymupdf.open(path) as pdf:
                        lines = pdf[s["page"] - 1].get_text().splitlines()
                else:
                    lines = path.read_text(encoding="utf-8").splitlines()
                if s["quote"] not in lines[s["line"] - 1]:
                    raise SystemExit(f"Quote for {entity}.{column} not found at {s['file']}:{s['line']}")


def relax_not_null(con: sqlite3.Connection, table: str, columns) -> str:
    """Rebuild `table` with the same columns, defaults and key, minus NOT NULL on `columns`."""
    original_sql = con.execute("SELECT sql FROM sqlite_master WHERE name=?", (table,)).fetchone()[0]
    info = con.execute(f'PRAGMA table_info("{table}")').fetchall()
    defs = []
    for _, name, ctype, notnull, default, pk in info:
        part = f'"{name}" {ctype}'
        if pk:
            part += " PRIMARY KEY"
        if notnull and name not in columns:
            part += " NOT NULL"
        if default is not None:
            part += f" DEFAULT {default}"
        defs.append(part)
    names = ", ".join(f'"{r[1]}"' for r in info)
    con.executescript(
        f'ALTER TABLE "{table}" RENAME TO "{table}__orig";'
        f'CREATE TABLE "{table}" ({", ".join(defs)});'
        f'INSERT INTO "{table}" ({names}) SELECT {names} FROM "{table}__orig";'
        f'DROP TABLE "{table}__orig";'
    )
    return original_sql


def add_documented_findings(db: Path) -> List[Dict[str, Any]]:
    verify_quotes()
    con = sqlite3.connect(db)
    changes: List[Dict[str, Any]] = []
    try:
        before = [tuple(r) for r in con.execute("SELECT * FROM db_vulnerabilities ORDER BY vulnerability_id")]
        original_sql = relax_not_null(con, "db_vulnerabilities", RELAXED_COLUMNS)
        after = [tuple(r) for r in con.execute("SELECT * FROM db_vulnerabilities ORDER BY vulnerability_id")]
        assert before == after, "existing rows must be preserved exactly"
        changes.append({
            "type": "schema_change", "table": "db_vulnerabilities",
            "change": f"NOT NULL removed from {list(RELAXED_COLUMNS)}; all other columns, defaults and the key unchanged",
            "reason": "No evidence document states a CVE ID or CVSS score for V-1001..V-1003; they are kept NULL.",
            "original_sql": original_sql,
            "existing_rows_preserved": len(before),
        })
        columns = [r[1] for r in con.execute('PRAGMA table_info("db_vulnerabilities")')]
        for entity, fields in DOCUMENTED_FINDINGS.items():
            # Every column is given explicitly, so table defaults (e.g. remediation_verified=1,
            # exception_status='NONE', asset_criticality) are never applied to these rows.
            values = {c: None for c in columns}
            values["vulnerability_id"] = entity
            values.update({c: v[0] for c, v in fields.items()})
            con.execute(
                f'INSERT INTO db_vulnerabilities ({", ".join(columns)}) VALUES ({", ".join("?" for _ in columns)})',
                [values[c] for c in columns],
            )
            changes.append({
                "type": "row_inserted", "table": "db_vulnerabilities", "vulnerability_id": entity,
                "fields": {c: {"value": v[0], "sources": v[1], **({"note": v[2]} if v[2] else {})}
                           for c, v in fields.items()},
                "null_fields": [c for c in columns if c != "vulnerability_id" and c not in fields],
                "identifier_source": DOCUMENTED_FINDINGS[entity]["severity"][1][0],
            })
        con.commit()
    finally:
        con.close()
    return changes


def build(add_findings: bool) -> Dict[str, Any]:
    originals = {name: ROOT / name for name in DB_FILES}
    before = {name: sha256(p) for name, p in originals.items()}
    manifest: Dict[str, Any] = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "builder": "bench/build_demo_datasets.py",
        "originals": {name: {"path": name, "sha256": before[name], "row_counts": table_counts(p)}
                      for name, p in originals.items()},
        "domains": {},
    }
    for domain in DOMAINS:
        target = OUT / domain / "db"
        entry: Dict[str, Any] = {"db_root": (target.relative_to(ROOT).as_posix() if target.is_relative_to(ROOT) else target.as_posix()), "files": {}, "changes": []}
        for name, src in originals.items():
            copy_readonly(src, target / name)
        if domain == "vulnerability_management" and add_findings:
            entry["changes"] = add_documented_findings(target / "bank_core.db")
        entry["policy"] = (
            "Option A: exact copy of the originals; no records added or changed."
            if domain == "data_archival" or not add_findings
            else "Option B: copy of the originals plus V-1001..V-1003 from the evidence documents."
        )
        for name in DB_FILES:
            path = target / name
            entry["files"][name] = {"sha256": sha256(path), "row_counts": table_counts(path),
                                    "identical_to_original": sha256(path) == before[name]}
        manifest["domains"][domain] = entry
    after = {name: sha256(p) for name, p in originals.items()}
    if before != after:
        raise SystemExit("An original database changed during the build; investigate before using the copies.")
    manifest["originals_unchanged_after_build"] = True
    evidence = ROOT / "ai_controls_unstructured_sample_evidence"
    manifest["evidence_files"] = {
        p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(evidence.rglob("*")) if p.is_file()
    }
    manifest["restored_evidence"] = [
        {"file": f"ai_controls_unstructured_sample_evidence/{d}/{n}",
         "recovered_from": f"D:/Desktop/Lloyds_internship/code/ai_controls_unstructured_sample_evidence/{d}/{n}",
         "note": "Original bundle file; the other 12 files of that bundle are identical to the repository copies "
                 "apart from CRLF line endings. Untracked because .gitignore excludes *.log."}
        for d, n in (("data_archival", "DA-05_archival_execution.log"),
                     ("vulnerability_management", "VM-05_scanner_activity.log"))
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--add-documented-findings", action="store_true",
                        help="Add V-1001..V-1003 to the Vulnerability Management copy (Option B).")
    args = parser.parse_args()
    manifest = build(args.add_documented_findings)
    for domain, entry in manifest["domains"].items():
        print(domain, entry["db_root"], {n: f["identical_to_original"] for n, f in entry["files"].items()},
              f"{len(entry['changes'])} change(s)")


if __name__ == "__main__":
    main()
