"""Document library: versions of one policy are linked, ordered and compared."""
from __future__ import annotations

import pytest

from src.document_store import DocumentStore, version_tuple, date_ordinal
from src.models import DocumentStatus
from src.pipeline import ControlExtractionPipeline
from src.policy_metadata import PolicyMetadataExtractor
from src.version_diff import RequirementSnapshot, diff, word_diff

HEADER = "Backup Control Policy\nPolicy ID: POL-BK-07 | Version {v} | Effective {date}\n"
V1 = HEADER.format(v="1.0", date="1 January 2026") + (
    "1. Backups\n"
    "The Infrastructure Team must back up the payments database every day.\n"
    "Backup copies must be retained for 90 days.\n"
    "2. Restores\n"
    "The Infrastructure Team must test a restore of the payments database each quarter.\n"
    "Failed backups must be reported to the Service Desk within one business day.\n"
)
V2 = HEADER.format(v="2.0", date="1 June 2026") + (
    "1. Backups\n"
    "The Infrastructure Team must back up the payments database every day.\n"
    "Backup copies must be retained for 180 days.\n"
    "Backup copies must be encrypted with an approved key.\n"
    "2. Restores\n"
    "The Infrastructure Team must test a restore of the payments database each quarter.\n"
)


@pytest.fixture(scope="module")
def pipeline():
    return ControlExtractionPipeline(use_embeddings=False)


def _save(store, pipeline, text, name):
    data = text.encode("utf-8")
    return store.save(pipeline.run_bytes(data, name), [(data, name)])


def test_new_version_supersedes_old_and_keeps_stable_ids(tmp_path, pipeline):
    store = DocumentStore(tmp_path)
    (first,) = _save(store, pipeline, V1, "backup_v1.txt")
    assert first.previous is None and first.document.status == "active"
    (second,) = _save(store, pipeline, V2, "backup_v2.txt")
    assert second.previous.doc_key == first.document.doc_key
    assert [d.status for d in store.versions("POL-BK-07")] == ["superseded", "active"]

    summary = second.diff.summary
    assert summary["added"] == 1 and summary["removed"] == 1 and summary["changed"] == 1
    changed = next(c for c in second.diff.changes if c.status == "changed")
    assert "90 days" in changed.old.text and "180 days" in changed.new.text
    unchanged = [c for c in second.diff.changes if c.status == "unchanged"]
    assert unchanged and all(c.old.stable_id == c.new.stable_id for c in unchanged)
    assert changed.old.stable_id == changed.new.stable_id
    added = next(c for c in second.diff.changes if c.status == "added")
    removed = next(c for c in second.diff.changes if c.status == "removed")
    assert added.stable_id not in {s.stable_id for s in store.snapshots(first.document.doc_key)}
    assert "reported" in removed.old.text


def test_older_version_uploaded_later_is_placed_before(tmp_path, pipeline):
    store = DocumentStore(tmp_path)
    _save(store, pipeline, V2, "backup_v2.txt")
    (late,) = _save(store, pipeline, V1, "backup_v1.txt")
    assert late.document.status == "superseded" and late.previous is None
    v1, v2 = store.versions("POL-BK-07")
    assert (v1.version, v2.version) == ("1.0", "2.0")
    assert v2.previous_doc_key == v1.doc_key and v2.status == "active"


def test_same_file_is_reextracted_not_added(tmp_path, pipeline):
    store = DocumentStore(tmp_path)
    _save(store, pipeline, V1, "backup_v1.txt")
    (again,) = _save(store, pipeline, V1, "backup_v1.txt")
    assert again.reextracted
    assert len(store.versions("POL-BK-07")) == 1


def test_two_versions_in_one_batch_are_one_policy(tmp_path, pipeline):
    store = DocumentStore(tmp_path)
    files = [(V1.encode(), "backup_v1.txt"), (V2.encode(), "backup_v2.txt")]
    result = pipeline.run_bytes_batch(files)
    reports = store.save(result, files)
    assert {r.document.policy_key for r in reports} == {"POL-BK-07"}
    assert [d.version for d in store.versions("POL-BK-07")] == ["1.0", "2.0"]
    assert all(r.stable_id for r in result.requirements)


def test_saved_run_reloads_with_current_status(tmp_path, pipeline):
    store = DocumentStore(tmp_path)
    (first,) = _save(store, pipeline, V1, "backup_v1.txt")
    _save(store, pipeline, V2, "backup_v2.txt")
    reloaded = store.load_run(first.document.run_id)
    assert reloaded.policy_metadata.document_status == DocumentStatus.SUPERSEDED
    assert all(r.stable_id and r.stable_id.startswith("POL-BK-07-R") for r in reloaded.requirements)
    assert store.run_for_files([first.document.content_hash]) == first.document.run_id


def test_store_survives_restart(tmp_path, pipeline):
    _save(DocumentStore(tmp_path), pipeline, V1, "backup_v1.txt")
    assert [p["policy_key"] for p in DocumentStore(tmp_path).policies()] == ["POL-BK-07"]


def test_status_word_in_body_text_is_not_document_status():
    meta = PolicyMetadataExtractor().extract_from_bytes(
        b"Archive Standard\nStandard ID: STD-AR-01 | Version 2.0\nThis covers the deletion of archived records.\n",
        "std.txt")
    assert meta.document_status == DocumentStatus.ACTIVE
    assert meta.document_id == meta.document_code == "STD-AR-01"
    labelled = PolicyMetadataExtractor().extract_from_bytes(b"Old Policy\nStatus: Superseded\n", "old.txt")
    assert labelled.document_status == DocumentStatus.SUPERSEDED


def test_code_and_effective_date_fallbacks():
    meta = PolicyMetadataExtractor().extract_from_bytes(
        b"Retention Policy\nNorthstar | Version 1.2 | Effective 15 January 2026\n", "POL-RT-09_Retention.txt")
    assert meta.document_code == "POL-RT-09" and meta.effective_date == "15 January 2026"
    no_code = PolicyMetadataExtractor().extract_from_bytes(b"Retention Policy\nVersion 1.0\n", "notes.txt")
    assert no_code.document_code is None


def test_version_and_date_ordering():
    assert version_tuple("1.10") > version_tuple("1.9")
    assert date_ordinal("1 June 2026") > date_ordinal("15 January 2026") > 0


def test_diff_ignores_reordering_and_word_diff_marks_edits():
    a = [RequirementSnapshot("R1", "Logs must be kept for one year."),
         RequirementSnapshot("R2", "Alerts must be triaged within one hour.")]
    b = list(reversed(a))
    assert diff(a, b).summary == {"added": 0, "removed": 0, "changed": 0, "unchanged": 2}
    runs = word_diff("kept for one year.", "kept for two years.")
    assert ("removed", "one year.") in runs and ("added", "two years.") in runs
