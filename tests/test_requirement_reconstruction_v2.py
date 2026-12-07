"""Regression tests for the grammar-based requirement reconstruction (Stage B + Stage D).

Fixture: tests/fixtures/Doc3_security_ops_standard.md - a deliberately unstructured control standard in which
one requirement is spread over several sections, tables, notes and cross-references.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.clause_parser import ClauseParser
from src.models import DependencyRelationType, ModalityType
from src.pipeline import ControlExtractionPipeline

FIX = Path(__file__).parent / "fixtures" / "Doc3_security_ops_standard.md"


@pytest.fixture(scope="module")
def res():
    return ControlExtractionPipeline().run_file(FIX)


def _req(res, needle, **kw):
    for r in res.requirements:
        if needle.lower() in (r.original_requirement_text or r.requirement_text).lower() and all(getattr(r, k) == v for k, v in kw.items()):
            return r
    raise AssertionError(f"no requirement containing {needle!r}")


def test_clause_parser_voice_actor_and_parameters():
    p = ClauseParser()
    c = p.parse("3.1 Privileged accounts must be reviewed by the IT Security Team on a quarterly basis.")
    assert c.clause_id == "3.1" and c.modality == "must"
    assert c.actor == "IT Security Team"            # agent of the passive, not the grammatical subject
    assert c.segments[0].object == "Privileged accounts"
    assert c.segments[0].params["frequency"] == "on a quarterly basis"

    c = p.parse("Access for leavers must be revoked within 24 hours of the termination date, unless the account is subject to legal hold.")
    assert c.segments[0].params["deadline"] == "within 24 hours of the termination date"
    assert c.exceptions == ["unless the account is subject to legal hold"]

    c = p.parse("Exceptions must be approved by the Risk Committee and reviewed every six months.")
    approve, review = c.segments
    assert approve.params["approver"] == "the Risk Committee" and "frequency" not in approve.params
    assert review.params["frequency"] == "every six months"   # parameter binds to the verb it follows


def test_unseen_actor_names_are_not_needed():
    c = ClauseParser().parse("The Treasury Settlements Desk must reconcile nostro accounts daily.")
    assert c.actor == "Treasury Settlements Desk" or c.actor.endswith("Desk")


def test_requirement_assembled_from_several_sections(res):
    r = _req(res, "Privileged accounts must be reviewed")
    assert r.actor == "IT Security Team" and r.frequency == "on a quarterly basis"
    # definition (section 2) and declared-scope exception (section 7) are joined to the requirement from section 3
    assert "Privileged accounts" in r.definitions
    assert any("decommissioned" in e for e in r.exceptions)
    assert {s.section for s in r.source_fragments} >= {"3", "7"}


def test_retention_resolved_through_section_reference(res):
    r = _req(res, "outcome of each review")
    assert r.retention_period == "10 years"          # specific rule (8.2) beats the generic default (8.1)
    assert {s.section for s in r.source_fragments} >= {"3", "8"}


def test_table_rows_instantiate_referenced_obligation(res):
    rows = [r for r in res.requirements if r.deadlines]
    assert len(rows) == 3
    crit = next(r for r in rows if "Critical" in (r.scope or ""))
    assert crit.deadlines == {"Critical systems": "7 days", "Other systems": "14 days"}
    assert "patches" in (crit.object or "").lower() and crit.modality == ModalityType.MANDATORY
    # the pointer sentence itself is consolidated: no separate "within the timelines in Table 1" requirement
    assert not any((r.deadline or "").lower().startswith("within the timelines") for r in res.requirements)


def test_matrix_table_without_action_column_yields_one_requirement_per_activity(res):
    backups = [r for r in res.requirements if (r.action or "").lower() in ("backup", "restore test")]
    assert len(backups) == 4
    t1 = {(r.action, r.frequency) for r in backups if r.object == "Tier 1"}
    assert t1 == {("backup", "Daily"), ("restore test", "Quarterly")}
    assert all(r.actor == "DBA Team" for r in backups)


def test_exceptions_scope_and_gate(res):
    assert _req(res, "Alerts classified as High").condition == "classified as High"
    shared = _req(res, "Shared accounts are prohibited")
    assert shared.modality == ModalityType.PROHIBITION and "break-glass" in shared.exception
    emergency = _req(res, "Emergency access requests")
    assert emergency.approval_requirement == "approved by the CISO"
    assert emergency.dependency == "prior to access being granted"


def test_conjoined_subject_is_split_and_linked(res):
    ret = [r for r in res.requirements if r.retention_period == "10 years" and (r.action or "").startswith("retain")]
    assert {r.object for r in ret} == {"Access review records", "exception approvals"}


def test_no_spurious_dependencies(res):
    types = [(d.relationship_type, d.source_requirement_id) for d in res.dependencies]
    # the 7.1 exemption must not turn every qualified requirement into an "exception rule" for the patch rows
    exc_sources = {s for t, s in types if t == DependencyRelationType.EXCEPTION_TO}
    assert len(exc_sources) == 1                      # only 4.2 ("request an exception to Table 1")
    assert not any(t == DependencyRelationType.CONFLICTS_WITH for t, _ in types)   # Tier 1 vs Tier 2 rows are parallel


def test_list_lead_in_is_expanded(tmp_path):
    p = tmp_path / "list.md"
    p.write_text("# 1. Access\nThe IT Security Team must perform the following every month:\n- review dormant accounts;\n- revoke unused entitlements.\n", encoding="utf-8")
    r = ControlExtractionPipeline().run_file(p)
    assert r.metadata.num_requirements == 2
    assert all(q.actor == "IT Security Team" and q.frequency == "every month" for q in r.requirements)
    assert {q.object for q in r.requirements} == {"dormant accounts", "unused entitlements"}
