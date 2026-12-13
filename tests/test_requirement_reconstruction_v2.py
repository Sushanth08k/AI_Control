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


def test_wrapper_inner_passives_keep_their_own_subject():
    clause = ClauseParser().parse(
        "The Security Team must ensure that customer data is encrypted and retained for 7 years."
    )

    assert clause.actor == "Security Team"
    assert [(segment.lemma, segment.object) for segment in clause.segments[1:]] == [
        ("encrypt", "customer data"),
        ("retain", "customer data"),
    ]


def test_descriptions_are_not_actions_and_relative_object_detail_is_preserved():
    parser = ClauseParser()

    description = parser.parse("Customer records must be available to auditors.")
    assert description.kind == "descriptive"
    assert description.segments == []

    relative = parser.parse("Data that is transferred outside the bank must be encrypted.")
    assert relative.segments[0].object == "Data that is transferred outside the bank"
    assert relative.conditions == []


def test_or_actions_multiple_objects_and_compound_conditions_are_preserved():
    parser = ClauseParser()
    negative = parser.parse("Administrators must not grant or share privileged access unless approved by the CISO.")
    assert negative.modality == "must_not"
    assert [(segment.lemma, segment.object) for segment in negative.segments] == [
        ("grant", "privileged access"),
        ("share", "privileged access"),
    ]
    assert negative.exceptions == ["unless approved by the CISO"]

    coordinated = parser.parse(
        "System Owners must review and approve user accounts, roles, and privileges "
        "when access changes and after a transfer."
    )
    assert [segment.object for segment in coordinated.segments] == [
        "user accounts, roles, and privileges",
        "user accounts, roles, and privileges",
    ]
    assert coordinated.conditions == ["when access changes and after a transfer"]


def test_active_verify_and_before_condition_survive_end_to_end():
    source = "The database administration team must verify the selected records before archival transfer."
    result = ControlExtractionPipeline().run_bytes(source.encode(), "verify.txt")

    assert len(result.requirements) == 1
    requirement = result.requirements[0]
    assert requirement.actor == "database administration team"
    assert requirement.modality == ModalityType.MANDATORY
    assert requirement.action == "verify"
    assert requirement.object == "selected records"
    assert requirement.condition == "before archival transfer"
    assert requirement.dependency == "before archival transfer"
    assert requirement.original_requirement_text == source


def test_required_for_list_is_context_not_coordinated_actors():
    source = (
        "Records required for an ongoing fraud investigation, regulatory examination or internal audit "
        "must remain available."
    )
    result = ControlExtractionPipeline().run_bytes(source.encode(), "availability.txt")

    assert len(result.requirements) == 1
    requirement = result.requirements[0]
    assert requirement.actor is None
    assert requirement.modality == ModalityType.MANDATORY
    assert requirement.action == "remain available"
    assert requirement.object == "Records"
    assert requirement.condition == "required for an ongoing fraud investigation, regulatory examination or internal audit"
    assert requirement.original_requirement_text == source


def test_discourse_marker_does_not_become_a_coordinated_subject():
    source = (
        "Similarly, records required for an ongoing fraud investigation, regulatory examination or internal audit "
        "must remain available until the relevant department confirms that the requirement has been closed."
    )
    result = ControlExtractionPipeline().run_bytes(source.encode(), "record_availability.txt")

    assert len(result.requirements) == 1
    requirement = result.requirements[0]
    assert requirement.actor is None
    assert requirement.action == "remain available until the relevant department confirms that the requirement has been closed"
    assert requirement.object == "records"
    assert requirement.condition == "required for an ongoing fraud investigation, regulatory examination or internal audit"
    assert requirement.original_requirement_text == source


def test_coordinated_archival_actions_share_actor_modality_and_source():
    source = (
        "Data archival activities must preserve data integrity, maintain appropriate access restrictions "
        "and provide sufficient records."
    )
    result = ControlExtractionPipeline().run_bytes(source.encode(), "archival.txt")

    assert [(r.action, r.object) for r in result.requirements] == [
        ("preserve", "data integrity"),
        ("maintain", "appropriate access restrictions"),
        ("provide", "sufficient records"),
    ]
    assert all(r.actor == "Data archival activities" for r in result.requirements)
    assert all(r.modality == ModalityType.MANDATORY for r in result.requirements)
    assert all(r.original_requirement_text == source for r in result.requirements)


def test_evidence_bullets_attach_to_exact_lead_and_not_adjacent_requirements():
    text = (
        "Individual system owners are responsible for ensuring that retention requirements are followed.\n"
        "Evidence of archival disposal must include the following:\n"
        "- Disposal logs\n"
        "- Completion reports\n\n"
        "The Data Governance Team must review retention failures quarterly.\n"
        "Failure reports must be submitted to the control owner.\n"
    )
    result = ControlExtractionPipeline().run_bytes(text.encode(), "evidence_list.md")

    evidence = next(r for r in result.requirements if r.evidence_items)
    assert evidence.action == "include"
    assert evidence.actor is None
    assert evidence.evidence_items == ["Disposal logs", "Completion reports"]
    assert [s.text for s in evidence.source_fragments] == [
        "Evidence of archival disposal must include the following:",
        "- Disposal logs",
        "- Completion reports",
    ]
    assert all(s.attribute == "evidence_items" for s in evidence.attribute_provenance["evidence_items"])

    unrelated = [r for r in result.requirements if r is not evidence]
    assert len(unrelated) == 3
    assert all(not r.evidence_items for r in unrelated)
    assert all("Disposal logs" not in " ".join(s.text for s in r.source_fragments) for r in unrelated)


def test_following_records_evidence_lead_retains_its_predicate_and_owns_items():
    text = (
        "The following records must be maintained as evidence:\n"
        "- Quarterly archival eligibility reports.\n"
        "- Approved archival and disposal proposals.\n"
    )
    result = ControlExtractionPipeline().run_bytes(text.encode(), "evidence_records.md")
    requirement = next(r for r in result.requirements if r.evidence_items)

    assert requirement.action == "maintained"
    assert requirement.action_lemma == "maintain"
    assert requirement.actor is None
    assert requirement.object == "following records"
    assert requirement.evidence_items == [
        "Quarterly archival eligibility reports",
        "Approved archival and disposal proposals",
    ]
    assert requirement.original_requirement_text == "The following records must be maintained as evidence:"
    assert {source.text for source in requirement.source_fragments} == {
        "The following records must be maintained as evidence:",
        "- Quarterly archival eligibility reports.",
        "- Approved archival and disposal proposals.",
    }


def test_verify_wrapper_keeps_action_when_subordinate_clause_has_no_verb_action():
    source = "The Data Governance team must verify that the proposed disposal is consistent with the approved retention schedule."
    result = ControlExtractionPipeline().run_bytes(source.encode(), "verify_scope.txt")
    requirement = result.requirements[0]

    assert requirement.actor == "Data Governance team"
    assert requirement.action_lemma == "verify"
    assert "proposed disposal is consistent with the approved retention schedule" in requirement.object
    assert requirement.original_requirement_text == source


def test_unmodalized_retention_statement_is_kept_with_unknown_modality():
    source = (
        "The bank follows a minimum retention period of five years for financial transaction records, "
        "unless a longer period is required by applicable regulation."
    )
    result = ControlExtractionPipeline().run_bytes(source.encode(), "retention_statement.txt")
    requirement = result.requirements[0]

    assert requirement.modality == ModalityType.UNKNOWN
    assert requirement.action_lemma == "follow"
    assert requirement.retention_period == "five years"
    assert requirement.review_required
    assert requirement.original_requirement_text == source


def test_outside_scope_statement_is_accounted_as_exception():
    source = (
        "Temporary application files and non-business test data are outside the scope of this policy "
        "unless they contain information required for regulatory purposes."
    )
    result = ControlExtractionPipeline().run_bytes(source.encode(), "scope_exception.txt")

    assert any(fragment.fragment_kind == "exception" for fragment in result.fragments)
    assert not any("contains obligation/scope cue" in issue for issue in result.metadata.completeness.issues)


def test_passive_method_is_not_assigned_as_the_actor():
    source = (
        "After transfer, the integrity of the archived package must be verified by recalculating the hash "
        "and comparing it with the original value."
    )
    result = ControlExtractionPipeline().run_bytes(source.encode(), "verification.txt")
    requirement = result.requirements[0]

    assert requirement.actor is None
    assert requirement.grammatical_subject == "the integrity of the archived package"
    assert requirement.action_lemma == "verify"
    assert requirement.object == "integrity of the archived package"
    assert requirement.method == "recalculating the hash and comparing it with the original value"
    assert requirement.condition == "After transfer"
    assert requirement.review_required
    assert any("actor" in reason.lower() for reason in requirement.review_reasons)
    assert requirement.original_requirement_text == source


def test_coordinated_responsibilities_split_without_losing_passive_complement():
    source = (
        "Individual system owners are responsible for identifying records maintained by their respective applications "
        "and ensuring that the applicable retention requirements are followed."
    )
    result = ControlExtractionPipeline().run_bytes(source.encode(), "responsibilities.txt")

    assert [(r.action_lemma, r.actor) for r in result.requirements] == [
        ("identify", "Individual system owners"),
        ("ensure", "Individual system owners"),
    ]
    assert "records maintained by their respective applications" in result.requirements[0].object
    assert "retention requirements are followed" in result.requirements[1].object
    assert all(r.original_requirement_text == source for r in result.requirements)


def test_responsibility_gerund_exposes_canonical_action_lemma():
    source = "The database administration team is responsible for executing the approved archival identification process."
    result = ControlExtractionPipeline().run_bytes(source.encode(), "identification.txt")
    requirement = result.requirements[0]

    assert requirement.actor == "database administration team"
    assert requirement.action_lemma == "execute"
    assert requirement.object == "approved archival identification process"
    assert requirement.original_requirement_text == source


def test_retention_theme_subject_is_not_mislabeled_as_responsible_actor():
    source = "Archived records must retain their original identifiers, transaction references, and timestamps."
    result = ControlExtractionPipeline().run_bytes(source.encode(), "record_identifiers.txt")
    requirement = result.requirements[0]

    assert requirement.actor is None
    assert requirement.grammatical_subject == "Archived records"
    assert requirement.action == "retain"
    assert requirement.action_lemma == "retain"
    assert requirement.object == "original identifiers, transaction references, and timestamps"
    assert requirement.review_required
    assert requirement.original_requirement_text == source


def test_infinitival_object_list_stays_with_one_passive_report_obligation():
    source = (
        "Any failure to perform the required archival assessment, integrity verification or approval process "
        "must be reported to the Data Governance team."
    )
    result = ControlExtractionPipeline().run_bytes(source.encode(), "failure_reporting.txt")

    assert len(result.requirements) == 1
    requirement = result.requirements[0]
    assert requirement.actor is None
    assert requirement.action == "reported"
    assert "failure to perform the required archival assessment" in requirement.object
    assert "integrity verification" in requirement.object
    assert "approval process" in requirement.object
    assert requirement.original_requirement_text == source


def test_active_coordinated_subjects_split_and_pronoun_inherits_actor(tmp_path: Path):
    p = tmp_path / "coordinated_actors.txt"
    p.write_text(
        "Administrators and system owners must review access rights.\n"
        "They must approve access changes.\n",
        encoding="utf-8",
    )
    res = ControlExtractionPipeline().run_file(p)

    first_sentence = [f for f in res.fragments if f.text.startswith("Administrators")]
    assert {f.attributes.get("actor") for f in first_sentence} == {"Administrators", "system owners"}
    pronoun_clause = next(f for f in res.fragments if f.text.startswith("They"))
    assert pronoun_clause.attributes.get("actor") == "Administrators and system owners"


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


def test_retention_table_rows_are_single_structured_records_with_provenance():
    text = (
        "# Records Retention\n"
        "Retention starts from the event recorded in the final column.\n"
        "| Record category | Minimum retention period | Retention start point |\n"
        "| --- | --- | --- |\n"
        "| Customer transaction records | 5 years | Transaction completion date |\n"
        "| Employee records | 7 years | Termination date |\n"
        "| Security event records | 3 years | Event closure date |\n"
        "| Dispute records | 6 years | Case resolution date |\n"
        "| Payment records | 8 years | Settlement date |\n"
    )
    result = ControlExtractionPipeline().run_bytes(text.encode(), "retention_table.md")

    assert len(result.requirements) == 5
    expected = {
        "Customer transaction records": ("5 years", "Transaction completion date"),
        "Employee records": ("7 years", "Termination date"),
        "Security event records": ("3 years", "Event closure date"),
        "Dispute records": ("6 years", "Case resolution date"),
        "Payment records": ("8 years", "Settlement date"),
    }
    for requirement in result.requirements:
        assert requirement.actor is None
        assert requirement.modality == ModalityType.UNKNOWN
        assert requirement.action == "retain"
        assert expected[requirement.object] == (requirement.retention_period, requirement.retention_start_point)
        assert len(requirement.source_fragments) == 1
        source = requirement.source_fragments[0]
        assert source.table_id == "tbl-1" and source.row_index is not None
        assert requirement.attribute_provenance["retention_period"][0].column_header == "Minimum retention period"
        assert requirement.attribute_provenance["retention_start_point"][0].column_header == "Retention start point"
        assert requirement.review_required
        assert any("modality" in reason.lower() for reason in requirement.review_reasons)
        assert requirement.action not in (source.text, None)


def test_requirement_expectation_table_columns_are_reconstructed_independently():
    text = (
        "# Retention controls\n"
        "| Requirement | Control expectation | Evidence to inspect |\n"
        "| --- | --- | --- |\n"
        "| DA-R1 | Retain transaction records for 7 year | Record dates and retention schedule |\n"
        "| DA-R2 | Archive eligible records | Batch manifest and archive inventory |\n"
    )
    result = ControlExtractionPipeline().run_bytes(text.encode(), "retention_controls.md")

    assert len(result.requirements) == 2
    r1 = next(r for r in result.requirements if r.source_identifier == "DA-R1")
    assert r1.requirement_text == "Retain transaction records for 7 year"
    assert r1.action == "retain"
    assert r1.object == "transaction records"
    assert r1.scope is None
    assert r1.retention_period == "7 years"
    assert r1.actor is None and r1.frequency is None and r1.deadline is None
    assert r1.modality == ModalityType.UNKNOWN
    assert r1.evidence_requirement == "Record dates and retention schedule"
    assert r1.original_requirement_text == (
        "Requirement: DA-R1; Control expectation: Retain transaction records for 7 year; "
        "Evidence to inspect: Record dates and retention schedule"
    )
    assert r1.attribute_provenance["source_identifier"][0].text == "DA-R1"
    assert r1.attribute_provenance["source_identifier"][0].column_header == "Requirement"
    assert r1.attribute_provenance["requirement_text"][0].text == "Retain transaction records for 7 year"
    assert r1.attribute_provenance["requirement_text"][0].column_header == "Control expectation"
    for attr in ("action", "object", "retention_period"):
        assert r1.attribute_provenance[attr][0].column_header == "Control expectation"
        assert r1.attribute_provenance[attr][0].text == "Retain transaction records for 7 year"
    assert r1.attribute_provenance["evidence_requirement"][0].text == "Record dates and retention schedule"
    assert r1.attribute_provenance["evidence_requirement"][0].column_header == "Evidence to inspect"

    r2 = next(r for r in result.requirements if r.source_identifier == "DA-R2")
    assert r2.requirement_text == "Archive eligible records"
    assert r2.action == "archive" and r2.object == "eligible records"
    assert r2.evidence_requirement == "Batch manifest and archive inventory"
    assert all(value != "DA-R2" for value in (r2.action, r2.object, r2.scope))


@pytest.mark.parametrize(
    "headers,row,source_identifier,expected_text,expected_action,expected_object,expected_evidence",
    [
        (
            ["Evidence Required", "Control Description", "Control Reference"],
            ["Approval trail", "Verify count and checksum", "CTRL-4"],
            "CTRL-4",
            "Verify count and checksum",
            "verify",
            "count and checksum",
            "Approval trail",
        ),
        (
            ["Control Expectation"],
            ["Archive eligible records"],
            None,
            "Archive eligible records",
            "archive",
            "eligible records",
            None,
        ),
    ],
)
def test_requirement_expectation_header_order_and_optional_columns(
    headers, row, source_identifier, expected_text, expected_action, expected_object, expected_evidence
):
    table = (
        "| " + " | ".join(headers) + " |\n"
        "| " + " | ".join("---" for _ in headers) + " |\n"
        "| " + " | ".join(row) + " |\n"
    )
    result = ControlExtractionPipeline().run_bytes(table.encode(), "expectation_columns.md")

    assert len(result.requirements) == 1
    requirement = result.requirements[0]
    assert requirement.source_identifier == source_identifier
    assert requirement.requirement_text == expected_text
    assert requirement.action == expected_action
    assert requirement.object == expected_object
    assert requirement.evidence_requirement == expected_evidence
    if source_identifier is not None:
        assert all(value != source_identifier for value in (requirement.action, requirement.object, requirement.scope))


def test_control_id_and_prose_requirement_table_remain_separately_traceable():
    text = (
        "# Data controls\n"
        "Customer records must be reviewed quarterly.\n\n"
        "| Control ID | Control Expectation | Evidence Required |\n"
        "| --- | --- | --- |\n"
        "| CTRL-9 | Retain transaction records for 7 years | Retention schedule |\n"
    )
    result = ControlExtractionPipeline().run_bytes(text.encode(), "prose_and_table.md")

    prose = next(r for r in result.requirements if "reviewed quarterly" in r.requirement_text.lower())
    table = next(r for r in result.requirements if r.source_identifier == "CTRL-9")
    assert prose.action_lemma == "review"
    assert prose.frequency == "quarterly"
    assert table.requirement_text == "Retain transaction records for 7 years"
    assert table.action == "retain" and table.object == "transaction records"
    assert len(table.source_fragments) == 1
    assert table.source_fragments[0].table_id == "tbl-1"
    assert table.source_fragments[0].row_index == 1
    assert table.attribute_provenance["source_identifier"][0].column_header == "Control ID"
    assert table.attribute_provenance["requirement_text"][0].column_header == "Control Expectation"


def test_da01_table_requirements_preserve_source_expectations_and_cell_provenance():
    sample = (
        Path(__file__).parent.parent
        / "ai_controls_unstructured_sample_evidence"
        / "data_archival"
        / "DA-01_retention_and_disposition_policy.pdf"
    )
    result = ControlExtractionPipeline().run_file(sample)

    expected = {
        "DA-R1": ("Retain transaction records for 7 years", "retained", "Customer transaction records"),
        "DA-R2": ("Archive eligible records", "transferred", "Records reaching the archival threshold"),
        "DA-R3": ("Two distinct deletion approvals", "require", "two distinct approvals"),
        "DA-R4": ("Verify count and checksum", "have", "verified SHA-256 checksum manifest"),
    }
    assert len(result.requirements) == 10
    for identifier, (summary, action, obj) in expected.items():
        requirement, = [r for r in result.requirements if r.source_identifier == identifier]
        assert requirement.action == action and obj in requirement.object
        assert requirement.modality == ModalityType.MANDATORY
        assert summary in [ref.text for ref in requirement.attribute_provenance["requirement_text"]]
        assert requirement.original_requirement_text in requirement.requirement_text
        assert requirement.attribute_provenance["source_identifier"][0].text == identifier
        assert requirement.attribute_provenance["evidence_requirement"][0].column_header == "Evidence to inspect"
        assert any(ref.table_id for ref in requirement.source_fragments)
        assert any(not ref.table_id for ref in requirement.source_fragments)
        assert requirement.evidence_requirement and not requirement.evidence_requirement.startswith("s ")
        if identifier == "DA-R1":
            assert requirement.evidence_requirement == "Record dates and retention schedule"
            assert requirement.retention_period == "seven years"
            assert "transaction close date" in requirement.retention_start_point
        if identifier == "DA-R3":
            assert "Records Owner and the Compliance Reviewer" in requirement.approval_requirement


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
