from __future__ import annotations

from pathlib import Path

from src.models import ModalityType
from src.pipeline import ControlExtractionPipeline

FIXTURES = Path(__file__).parent / "fixtures"
DOC1 = FIXTURES / "Doc1 Access Notes.txt"
DOC2 = FIXTURES / "Doc2 Retention Standard.docx"


def test_doc1_access_notes_acceptance():
    res = ControlExtractionPipeline().run_file(DOC1)
    assert len(res.requirements) == 3

    r1, r2, r3 = res.requirements

    # R1: 5.1.2 Privileged access must be reviewed by the IT Security Team every quarter.
    assert r1.clause_id == "5.1.2"
    assert r1.actor == "IT Security Team"
    assert "review" in (r1.action or "").lower()
    assert "privileged access" in (r1.scope or "").lower()
    assert "5.1.2" not in (r1.scope or "")
    assert "quarter" in (r1.frequency or "").lower()
    assert r1.modality == ModalityType.MANDATORY

    # R2: The results must be retained for seven years.
    assert "retain" in (r2.action or "").lower()
    assert "seven years" in (r2.retention_period or "").lower()
    assert r2.actor == "IT Security Team"
    assert r2.review_required is True
    assert any("inherited" in reason.lower() for reason in r2.review_reasons)
    assert "inherited from req-001" in r2.association_explanation.lower()
    assert "privileged access" in (r2.scope or "").lower()
    assert any(s.fragment_id == r1.source_fragments[0].fragment_id for s in r2.source_fragments)

    # R3: 5.1.3 Emergency access must be approved by the CISO before it is granted. Break-glass accounts are exempt.
    assert r3.clause_id == "5.1.3"
    assert r3.actor == "CISO"  # Explicit agent of the approval action.
    assert "ciso" in (r3.approval_requirement or "").lower()
    assert "before it is granted" in (r3.dependency or "").lower()
    assert "break-glass" in (r3.exception or "").lower()
    assert not any("conflicting object" in reason.lower() for reason in r3.review_reasons)


def test_doc2_retention_standard_acceptance():
    res = ControlExtractionPipeline().run_file(DOC2)
    assert len(res.requirements) == 3

    # Verify table persistence preserves both Retention / Online and Retention / Archive
    assert len(res.tables) == 1
    tbl = res.tables[0]
    assert len(tbl.rows) == 2
    row0_keys = " ".join(tbl.rows[0].keys()).lower()
    assert "online" in row0_keys and "archive" in row0_keys
    assert "12 months" in tbl.rows[0].values()
    assert "7 years" in tbl.rows[0].values()

    r1, r2, r3 = res.requirements

    # R1: Audit logs
    assert r1.scope == "Audit logs"
    assert r1.action == "retain"
    assert r1.modality == ModalityType.MANDATORY
    assert r1.retention_periods == {"online": "12 months", "archive": "7 years"}
    assert "12 months" in (r1.retention_period or "").lower()
    assert "7 years" in (r1.retention_period or "").lower()
    assert r1.actor == "Compliance Officer"
    assert "legal hold" in (r1.exception or "").lower()
    assert not (r1.exception or "").lower().startswith("note:")
    assert len(r1.source_fragments) >= 3

    # R2: Access requests
    assert r2.scope == "Access requests"
    assert r2.retention_periods == {"online": "6 months", "archive": "3 years"}
    assert "6 months" in (r2.retention_period or "").lower()
    assert "3 years" in (r2.retention_period or "").lower()
    assert r2.actor == "Compliance Officer"
    assert "legal hold" in (r2.exception or "").lower()

    # R3: Database backups (no false Conflicting object from "This applies to production systems only.")
    assert r3.actor == "Database Administration Team"
    assert "daily" in (r3.frequency or "").lower()
    assert r3.condition == "production systems only"
    assert r3.modality == ModalityType.MANDATORY
    assert r3.review_required is False
    assert r3.review_reasons == []
    assert r3.contradictions == []


def test_doc1_and_doc2_combined_no_false_constrains():
    from src.models import DependencyRelationType

    res = ControlExtractionPipeline().run_files([DOC1, DOC2])
    assert len(res.requirements) == 6
    constrains = [
        d for d in res.dependencies if d.relationship_type == DependencyRelationType.CONSTRAINS
    ]
    assert constrains == []
