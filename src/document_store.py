"""Persistent library of extracted policy documents and their versions.

Every saved extraction is kept in a local SQLite file, so results survive restarts and
later uploads can be compared with earlier ones:

* documents are grouped into policies by their code (POL-DATA-021), or by policy name
  when a document has no code;
* the versions of one policy are ordered by version number, then effective date, then
  save time; the newest non-draft version is active and older ones are superseded;
* each requirement gets a stable ID (POL-DATA-021-R007) that it keeps across versions,
  by matching it to the previous version's requirements (see src/version_diff.py);
* uploading a file whose bytes were saved before re-extracts it in place instead of
  adding a new version.

The location defaults to .control_store/ in the working directory; set AI_CONTROL_STORE
to put it elsewhere.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .models import ControlRequirement, DocumentStatus, ExtractionResult, PolicyDocumentMetadata
from .version_diff import RequirementSnapshot, VersionDiff, diff, match



def default_directory() -> Path:
    """Read at each use so tests and deployments can redirect the library."""
    return Path(os.environ.get("AI_CONTROL_STORE", ".control_store"))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    saved_at    TEXT NOT NULL,
    result_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    doc_key          TEXT PRIMARY KEY,
    policy_key       TEXT NOT NULL,
    document_code    TEXT,
    policy_name      TEXT,
    document_name    TEXT NOT NULL,
    version          TEXT,
    effective_date   TEXT,
    declared_status  TEXT NOT NULL,
    status           TEXT NOT NULL,
    previous_doc_key TEXT,
    content_hash     TEXT NOT NULL UNIQUE,
    run_id           INTEGER NOT NULL REFERENCES runs(run_id),
    run_document_id  TEXT NOT NULL,
    file_path        TEXT,
    saved_at         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS documents_by_policy ON documents(policy_key);
CREATE TABLE IF NOT EXISTS requirements (
    doc_key        TEXT NOT NULL REFERENCES documents(doc_key) ON DELETE CASCADE,
    requirement_id TEXT NOT NULL,
    position       INTEGER NOT NULL,
    stable_id      TEXT,
    snapshot_json  TEXT NOT NULL,
    PRIMARY KEY (doc_key, requirement_id)
);
"""

_DATE_FORMATS = ("%d %B %Y", "%d %b %Y", "%B %d, %Y", "%B %d %Y", "%b %d, %Y", "%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def content_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def version_tuple(version: Optional[str]) -> Tuple[int, ...]:
    return tuple(int(p) for p in re.findall(r"\d+", version or ""))


def date_ordinal(text: Optional[str]) -> int:
    if not text:
        return 0
    cleaned = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", text.strip())
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).toordinal()
        except ValueError:
            continue
    return 0


def policy_key(meta: PolicyDocumentMetadata) -> str:
    if meta.document_code:
        return meta.document_code.upper()
    name = re.sub(r"\s+", " ", (meta.policy_name or Path(meta.document_name).stem).casefold()).strip()
    return "P-" + hashlib.sha1(name.encode("utf-8")).hexdigest()[:6].upper()


def _document_of(req: ControlRequirement, default: str) -> str:
    if req.document_ids:
        return req.document_ids[0]
    if req.source_fragments and req.source_fragments[0].document_id:
        return req.source_fragments[0].document_id
    return default


@dataclass
class StoredDocument:
    doc_key: str
    policy_key: str
    document_code: Optional[str]
    policy_name: Optional[str]
    document_name: str
    version: Optional[str]
    effective_date: Optional[str]
    declared_status: str
    status: str
    previous_doc_key: Optional[str]
    content_hash: str
    run_id: int
    run_document_id: str
    file_path: Optional[str]
    saved_at: str

    @property
    def label(self) -> str:
        code = self.document_code or self.policy_name or self.document_name
        return f"{code} v{self.version}" if self.version else f"{code} ({self.document_name})"

    @property
    def sort_key(self) -> tuple:
        return (version_tuple(self.version), date_ordinal(self.effective_date), self.saved_at)


@dataclass
class SavedDocument:
    """What saving one document did, for display after an upload."""
    document: StoredDocument
    previous: Optional[StoredDocument]
    reextracted: bool
    diff: Optional[VersionDiff]


class DocumentStore:
    def __init__(self, directory: Path | str | None = None) -> None:
        self.directory = Path(directory) if directory else default_directory()
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "files").mkdir(exist_ok=True)
        self.path = self.directory / "library.sqlite"
        with self._connect() as db:
            db.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    # ------------------------------------------------------------------ saving
    def save(self, result: ExtractionResult, files: Sequence[Tuple[bytes, str]]) -> List[SavedDocument]:
        """Store one extraction run; sets stable IDs on ``result`` in place."""
        metas = list(result.policy_metadata_list) or ([result.policy_metadata] if result.policy_metadata else [])
        if not metas:
            raise ValueError("The extraction result has no document metadata to store.")
        by_name = {name: data for data, name in files}
        by_doc: Dict[str, List[ControlRequirement]] = {m.document_id: [] for m in metas}
        for req in result.requirements:
            by_doc.setdefault(_document_of(req, metas[0].document_id), []).append(req)

        saved_at = _now()
        touched: Dict[str, Tuple[str, bool]] = {}
        with self._connect() as db:
            run_id = db.execute("INSERT INTO runs(saved_at, result_json) VALUES (?, '{}')", (saved_at,)).lastrowid
            for meta in metas:
                data = by_name.get(meta.document_name)
                if data is None:
                    raise ValueError(f"No file bytes given for {meta.document_name}")
                digest = content_hash(data)
                existing = db.execute("SELECT doc_key FROM documents WHERE content_hash = ?", (digest,)).fetchone()
                key = policy_key(meta)
                doc_key = existing["doc_key"] if existing else f"{key}@{meta.version or '-'}#{digest[:10]}"
                file_path = self.directory / "files" / f"{digest}{Path(meta.document_name).suffix.lower()}"
                if not file_path.exists():
                    file_path.write_bytes(data)
                row = (doc_key, key, meta.document_code, meta.policy_name, meta.document_name, meta.version,
                       meta.effective_date, meta.document_status.value, meta.document_status.value, None,
                       digest, run_id, meta.document_id, str(file_path), saved_at)
                db.execute("INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", row)
                db.execute("DELETE FROM requirements WHERE doc_key = ?", (doc_key,))
                for pos, req in enumerate(by_doc.get(meta.document_id, [])):
                    snap = RequirementSnapshot.from_requirement(req)
                    db.execute("INSERT INTO requirements VALUES (?,?,?,?,?)",
                               (doc_key, req.requirement_id, pos, None, json.dumps(snap.__dict__)))
                touched[doc_key] = (key, bool(existing))
            for key in {k for k, _ in touched.values()}:
                self._rebuild_policy(db, key)

        reports = []
        stable = {}
        for doc_key, (_, reextracted) in touched.items():
            doc = self.document(doc_key)
            stable.update({(doc.run_document_id, rid): sid for rid, sid in self._stable_ids(doc_key).items()})
            prev = self.document(doc.previous_doc_key) if doc.previous_doc_key else None
            reports.append(SavedDocument(doc, prev, reextracted, self.compare(prev.doc_key, doc_key) if prev else None))
        for req in result.requirements:
            req.stable_id = stable.get((_document_of(req, metas[0].document_id), req.requirement_id))
        self._apply_status(result)
        with self._connect() as db:
            db.execute("UPDATE runs SET result_json = ? WHERE run_id = ?", (result.model_dump_json(), run_id))
        return reports

    def _rebuild_policy(self, db: sqlite3.Connection, key: str) -> None:
        """Re-order a policy's versions, then reset status, predecessor links and stable IDs."""
        docs = sorted((StoredDocument(**dict(r)) for r in
                       db.execute("SELECT * FROM documents WHERE policy_key = ?", (key,))), key=lambda d: d.sort_key)
        published = [d for d in docs if d.declared_status != DocumentStatus.DRAFT.value]
        latest = published[-1].doc_key if published else None
        counter = 0
        prev_snaps: List[RequirementSnapshot] = []
        prev_key: Optional[str] = None
        for doc in docs:
            if doc.declared_status != DocumentStatus.ACTIVE.value:
                status = doc.declared_status
            else:
                status = DocumentStatus.ACTIVE.value if doc.doc_key == latest else DocumentStatus.SUPERSEDED.value
            db.execute("UPDATE documents SET status = ?, previous_doc_key = ? WHERE doc_key = ?",
                       (status, prev_key, doc.doc_key))
            snaps = self._snapshots(db, doc.doc_key)
            inherited = {j: prev_snaps[i].stable_id for i, j, _ in match(prev_snaps, snaps)}
            for j, snap in enumerate(snaps):
                if j in inherited:
                    snap.stable_id = inherited[j]
                else:
                    counter += 1
                    snap.stable_id = f"{key}-R{counter:03d}"
                db.execute("UPDATE requirements SET stable_id = ? WHERE doc_key = ? AND requirement_id = ?",
                           (snap.stable_id, doc.doc_key, snap.requirement_id))
            # IDs never get reused, even for requirements later removed
            counter = max([counter] + [int(s.stable_id.rsplit("-R", 1)[1]) for s in snaps if s.stable_id])
            prev_snaps, prev_key = snaps, doc.doc_key

    # ------------------------------------------------------------------ reading
    @staticmethod
    def _snapshots(db: sqlite3.Connection, doc_key: str) -> List[RequirementSnapshot]:
        rows = db.execute("SELECT snapshot_json, stable_id FROM requirements WHERE doc_key = ? ORDER BY position",
                          (doc_key,)).fetchall()
        snaps = []
        for r in rows:
            snap = RequirementSnapshot(**json.loads(r["snapshot_json"]))
            snap.stable_id = r["stable_id"]
            snaps.append(snap)
        return snaps

    def snapshots(self, doc_key: str) -> List[RequirementSnapshot]:
        with self._connect() as db:
            return self._snapshots(db, doc_key)

    def _stable_ids(self, doc_key: str) -> Dict[str, str]:
        return {s.requirement_id: s.stable_id for s in self.snapshots(doc_key)}

    def document(self, doc_key: str) -> Optional[StoredDocument]:
        with self._connect() as db:
            row = db.execute("SELECT * FROM documents WHERE doc_key = ?", (doc_key,)).fetchone()
        return StoredDocument(**dict(row)) if row else None

    def find_by_hash(self, digest: str) -> Optional[StoredDocument]:
        with self._connect() as db:
            row = db.execute("SELECT * FROM documents WHERE content_hash = ?", (digest,)).fetchone()
        return StoredDocument(**dict(row)) if row else None

    def versions(self, key: str) -> List[StoredDocument]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM documents WHERE policy_key = ?", (key,)).fetchall()
        return sorted((StoredDocument(**dict(r)) for r in rows), key=lambda d: d.sort_key)

    def policies(self) -> List[Dict[str, object]]:
        """One row per policy: its key, name, number of versions and newest version."""
        with self._connect() as db:
            keys = [r[0] for r in db.execute("SELECT DISTINCT policy_key FROM documents ORDER BY policy_key")]
        out = []
        for key in keys:
            docs = self.versions(key)
            newest = docs[-1]
            out.append({"policy_key": key, "policy_name": newest.policy_name or newest.document_name,
                        "versions": len(docs), "latest": newest.version, "latest_doc_key": newest.doc_key,
                        "latest_status": newest.status})
        return out

    def compare(self, old_doc_key: str, new_doc_key: str) -> VersionDiff:
        old, new = self.document(old_doc_key), self.document(new_doc_key)
        if old is None or new is None:
            raise KeyError("Unknown document")
        return diff(self.snapshots(old_doc_key), self.snapshots(new_doc_key), old.label, new.label)

    def run_for_files(self, digests: Sequence[str]) -> Optional[int]:
        """The saved run holding exactly these files, if every one was saved together."""
        docs = [self.find_by_hash(d) for d in digests]
        if not docs or any(d is None for d in docs):
            return None
        run_ids = {d.run_id for d in docs}
        if len(run_ids) != 1:
            return None
        run_id = run_ids.pop()
        with self._connect() as db:
            n = db.execute("SELECT COUNT(*) FROM documents WHERE run_id = ?", (run_id,)).fetchone()[0]
        return run_id if n == len(docs) else None

    def load_run(self, run_id: int) -> ExtractionResult:
        """A saved extraction, with today's stable IDs and version statuses applied."""
        with self._connect() as db:
            row = db.execute("SELECT result_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            docs = [StoredDocument(**dict(r)) for r in db.execute("SELECT * FROM documents WHERE run_id = ?", (run_id,))]
        if row is None:
            raise KeyError(f"No saved run {run_id}")
        result = ExtractionResult.model_validate_json(row["result_json"])
        stable = {}
        for doc in docs:
            stable.update({(doc.run_document_id, rid): sid for rid, sid in self._stable_ids(doc.doc_key).items()})
        default = docs[0].run_document_id if docs else ""
        for req in result.requirements:
            req.stable_id = stable.get((_document_of(req, default), req.requirement_id), req.stable_id)
        self._apply_status(result)
        return result

    def _apply_status(self, result: ExtractionResult) -> None:
        """Copy library status and predecessor onto the result's document metadata."""
        metas = list(result.policy_metadata_list) + ([result.policy_metadata] if result.policy_metadata else [])
        with self._connect() as db:
            for meta in metas:
                row = db.execute(
                    "SELECT d.status, p.document_code, p.version, p.document_name FROM documents d "
                    "LEFT JOIN documents p ON p.doc_key = d.previous_doc_key "
                    "WHERE d.document_name = ? AND d.run_document_id = ? ORDER BY d.saved_at DESC LIMIT 1",
                    (meta.document_name, meta.document_id)).fetchone()
                if row is None:
                    continue
                meta.document_status = DocumentStatus(row["status"])
                if row["document_name"]:
                    code = row["document_code"] or row["document_name"]
                    meta.previous_version_document_id = f"{code} v{row['version']}" if row["version"] else code

    def delete(self, doc_key: str) -> None:
        """Remove one document version; the rest of its policy is re-linked."""
        doc = self.document(doc_key)
        if doc is None:
            return
        with self._connect() as db:
            db.execute("DELETE FROM requirements WHERE doc_key = ?", (doc_key,))
            db.execute("DELETE FROM documents WHERE doc_key = ?", (doc_key,))
            self._rebuild_policy(db, doc.policy_key)

    def history(self, stable_id: str) -> List[Tuple[StoredDocument, str, bool]]:
        """Every version holding this requirement, oldest first: (document, text, same text as before)."""
        from .version_diff import normalize

        with self._connect() as db:
            rows = db.execute("SELECT doc_key, snapshot_json FROM requirements WHERE stable_id = ?",
                              (stable_id,)).fetchall()
        found = [(self.document(r["doc_key"]), json.loads(r["snapshot_json"])["text"]) for r in rows]
        found = sorted((f for f in found if f[0]), key=lambda f: f[0].sort_key)
        out, previous = [], None
        for doc, text in found:
            out.append((doc, text, previous is not None and normalize(previous) == normalize(text)))
            previous = text
        return out
