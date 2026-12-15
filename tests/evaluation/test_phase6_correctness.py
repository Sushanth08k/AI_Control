"""Phase 6 evaluation-correctness fixes. Each fix has a positive case (the engine still decides
when the evidence decides) and a negative or insufficient-evidence case (no PASS or FAIL that
the evidence does not establish)."""
from __future__ import annotations

from typing import List, Optional

from src.evaluation.compiler import RequirementIRCompiler
from src.evaluation.evaluator import AtomStatus, ControlEvaluator, Verdict
from src.evaluation.evidence import EvidenceAtom, EvidenceProvenance, EvidenceSourceRole, EvidenceType
from src.models import ControlRequirement, ModalityType

AS_OF = "2026-11-28"


def _req(req_id: str, text: str, **fields) -> ControlRequirement:
    fields.setdefault("modality", ModalityType.MANDATORY)
    return ControlRequirement(requirement_id=req_id, requirement_text=text, **fields)


def _ir(req: ControlRequirement):
    return RequirementIRCompiler().compile_all([req])[0]


def _db(entity: str, **values) -> List[EvidenceAtom]:
    return [
        EvidenceAtom(
            entity_id=entity, attribute=k, value=v, source_id="bank_core.db", aspect="DATA",
            source_role=EvidenceSourceRole.EXECUTION,
            provenance=EvidenceProvenance(source_id="bank_core.db", source_type="sqlite",
                                          source_role=EvidenceSourceRole.EXECUTION,
                                          table_name="db_vulnerabilities", primary_key=entity),
        )
        for k, v in values.items()
    ]


def _log(entity: str, line: str, line_no: int, **kv) -> List[EvidenceAtom]:
    return [
        EvidenceAtom(
            entity_id=entity, attribute=k, value=v, source_id="scanner.log", aspect="LOG",
            source_role=EvidenceSourceRole.EXECUTION, event_time="2026-11-28T02:00:00Z",
            provenance=EvidenceProvenance(source_id="scanner.log", source_path="scanner.log", source_type="log",
                                          source_role=EvidenceSourceRole.EXECUTION, line_number=line_no, quote=line),
        )
        for k, v in kv.items()
    ]


def _data_status(result) -> AtomStatus:
    return next(a.status for a in result.atom_results if a.aspect == "DATA")


# ---------------------------------------------------------------- fix 1: record presence


def test_fix1_record_presence_alone_is_unknown():
    ir = _ir(_req("R1", "Findings must be reviewed by the Security Operations team.",
                  actor="Security Operations team", action="reviewed", object="Findings"))
    atoms = _db("VULN-008", severity="CRITICAL", status="CLOSED", discovered_at="2026-08-26",
                patched_at="2026-08-28")
    result = ControlEvaluator().evaluate(ir, "VULN-008", atoms, as_of=AS_OF)
    assert _data_status(result) == AtomStatus.UNKNOWN
    assert result.verdict == Verdict.INCONCLUSIVE


def test_fix1_attribute_that_decides_still_decides():
    ir = _ir(_req("R1b", "Critical findings must be remediated within 7 calendar days.",
                  action="remediated", scope="Critical findings", deadline="within 7 calendar days"))
    on_time = _db("VULN-X", severity="CRITICAL", status="PATCHED", discovered_at="2026-11-01", patched_at="2026-11-05")
    late = _db("VULN-Y", severity="CRITICAL", status="PATCHED", discovered_at="2026-11-01", patched_at="2026-11-20")
    assert _data_status(ControlEvaluator().evaluate(ir, "VULN-X", on_time, as_of=AS_OF)) == AtomStatus.SATISFIED
    assert ControlEvaluator().evaluate(ir, "VULN-Y", late, as_of=AS_OF).verdict == Verdict.FAIL


# ---------------------------------------------------------------- fix 2: log relevance


def _log_status(result) -> AtomStatus:
    return next(a.status for a in result.atom_results if a.aspect == "LOG")


def test_fix2_log_naming_entity_only_is_unknown():
    ir = _ir(_req("R2", "Findings must be remediated within 30 calendar days.",
                  action="remediated", scope="Findings", deadline="within 30 calendar days"))
    line = "2026-11-28T02:06:43Z INFO scan_id=VULN-ASMT-2026-11 asset=DB-TEST-02 finding=V-1002 severity=HIGH"
    atoms = _log("V-1002", line, 4, finding="V-1002", severity="HIGH", asset="DB-TEST-02")
    result = ControlEvaluator().evaluate(ir, "V-1002", atoms, as_of=AS_OF)
    log = next(a for a in result.atom_results if a.aspect == "LOG")
    assert log.status == AtomStatus.UNKNOWN
    assert "none records the required action" in log.explanation
    assert result.verdict != Verdict.PASS


def test_fix2_log_recording_the_action_satisfies_with_line_provenance():
    ir = _ir(_req("R2b", "Findings must be remediated within 30 calendar days.", action="remediated",
                  scope="Findings", deadline="within 30 calendar days"))
    hit = "2026-11-28T03:00:00Z INFO finding=V-2001 event=remediated actor=asset_owner"
    miss = "2026-11-28T02:00:00Z INFO finding=V-2001 severity=HIGH"
    atoms = _log("V-2001", hit, 9, event="remediated") + _log("V-2001", miss, 3, severity="HIGH")
    result = ControlEvaluator().evaluate(ir, "V-2001", atoms, as_of=AS_OF)
    log = next(a for a in result.atom_results if a.aspect == "LOG")
    assert log.status == AtomStatus.SATISFIED
    assert "scanner.log:9" in log.explanation and "scanner.log:3" not in log.explanation
    hit_ids = {a.atom_id for a in atoms if a.provenance.line_number == 9}
    assert set(log.evidence_atom_ids) == hit_ids


def test_fix2_prohibited_action_in_log_is_not_a_pass():
    ir = _ir(_req("R2c", "Records under legal hold must not be destroyed for seven years.", action="destroyed",
                  modality=ModalityType.PROHIBITION, retention_period="7 years"))
    atoms = _log("ACC-1", "2026-11-28T03:00:00Z WARN account=ACC-1 event=destroyed", 5, event="destroyed")
    result = ControlEvaluator().evaluate(ir, "ACC-1", atoms, as_of=AS_OF)
    logs = [a for a in result.atom_results if a.aspect == "LOG"]
    assert logs and all(a.status == AtomStatus.UNKNOWN and "prohibited action" in a.explanation for a in logs)
    assert result.verdict != Verdict.PASS


# ---------------------------------------------------------------- fix 3: status applicability


def test_fix3_open_finding_does_not_fail_unrelated_requirement():
    ir = _ir(_req("R3", "Findings must be reviewed by the Security Operations team.",
                  actor="Security Operations team", action="reviewed", object="Findings"))
    atoms = _db("VULN-001", severity="CRITICAL", status="OPEN", discovered_at="2026-10-02",
                exception_expires_at="2026-10-30")
    result = ControlEvaluator().evaluate(ir, "VULN-001", atoms, as_of=AS_OF)
    assert _data_status(result) == AtomStatus.UNKNOWN
    assert result.verdict == Verdict.INCONCLUSIVE  # neither FAIL nor a PASS by default


def test_fix3_open_finding_still_fails_remediation_requirement():
    # A remediation duty with a deadline: overdue OPEN items and lapsed exceptions still FAIL.
    ir = _ir(_req("R3b", "Findings must be remediated or covered by an approved exception within 30 calendar days.",
                  action="remediated or covered", object="Findings", deadline="within 30 calendar days"))
    open_atoms = _db("VULN-002", severity="HIGH", status="OPEN", discovered_at="2026-09-21")
    result = ControlEvaluator().evaluate(ir, "VULN-002", open_atoms, as_of=AS_OF)
    assert _data_status(result) == AtomStatus.VIOLATED and result.verdict == Verdict.FAIL
    expired = _db("VULN-007", severity="HIGH", status="OPEN", discovered_at="2026-09-01",
                  exception_expires_at="2026-11-01")
    assert ControlEvaluator().evaluate(ir, "VULN-007", expired, as_of=AS_OF).verdict == Verdict.FAIL


def test_fix3_closed_finding_is_not_passed_by_relevance_alone():
    ir = _ir(_req("R3c", "Findings must be remediated or covered by an approved exception.",
                  action="remediated", object="Findings"))
    atoms = _db("VULN-008", severity="CRITICAL", status="CLOSED", discovered_at="2026-08-26")
    assert ControlEvaluator().evaluate(ir, "VULN-008", atoms, as_of=AS_OF).verdict != Verdict.PASS


# ---------------------------------------------------------------- fix 4: severity applicability


def _tier_req():
    return _ir(_req("R4", "Medium findings must be addressed within 60 calendar days.", action="addressed",
                    scope="Medium findings", deadline="within 60 calendar days"))


def test_fix4_nonmatching_severity_gets_neither_pass_nor_fail():
    ir = _tier_req()
    # Critical finding, open and long overdue: before the fix it was judged against the
    # Medium 60-day target (PASS when fresh, FAIL when old) although the target is not its own.
    fresh = _db("VULN-001", severity="CRITICAL", status="OPEN", discovered_at="2026-11-20")
    old = _db("VULN-002", severity="CRITICAL", status="OPEN", discovered_at="2026-06-01")
    for entity, atoms in (("VULN-001", fresh), ("VULN-002", old)):
        result = ControlEvaluator().evaluate(ir, entity, atoms, as_of=AS_OF)
        assert result.verdict == Verdict.INCONCLUSIVE
        assert all("Not applicable" in a.explanation for a in result.atom_results)


def test_fix4_matching_severity_is_still_evaluated():
    ir = _tier_req()
    late = _db("VULN-006", severity="MEDIUM", status="OPEN", discovered_at="2026-06-01")
    on_time = _db("VULN-009", severity="MEDIUM", status="PATCHED", discovered_at="2026-10-01",
                  patched_at="2026-10-20")
    assert ControlEvaluator().evaluate(ir, "VULN-006", late, as_of=AS_OF).verdict == Verdict.FAIL
    assert _data_status(ControlEvaluator().evaluate(ir, "VULN-009", on_time, as_of=AS_OF)) == AtomStatus.SATISFIED


def test_fix4_unknown_severity_or_unscoped_requirement_is_unchanged():
    ir = _tier_req()
    no_sev = _db("VULN-010", status="OPEN", discovered_at="2026-06-01")
    assert ControlEvaluator().evaluate(ir, "VULN-010", no_sev, as_of=AS_OF).verdict == Verdict.FAIL
    unscoped = _ir(_req("R4b", "Findings must be addressed within 60 calendar days.", action="addressed",
                        scope="Findings", deadline="within 60 calendar days"))
    crit = _db("VULN-011", severity="CRITICAL", status="OPEN", discovered_at="2026-06-01")
    assert ControlEvaluator().evaluate(unscoped, "VULN-011", crit, as_of=AS_OF).verdict == Verdict.FAIL


# ---------------------------------------------------------------- fix 5: validation evidence


def _validation_req():
    return _ir(_req("R5", "A finding cannot be marked remediated solely because the ticket was closed; "
                          "validation evidence is required.", action="marked remediated", object="finding"))


def test_fix5_vuln_008_closed_without_validation_fails():
    # VULN-008 as stored in bank_core.db: CLOSED, patched, remediation_verified=0, no evidence.
    atoms = _db("VULN-008", severity="CRITICAL", status="CLOSED", discovered_at="2026-08-26",
                patched_at="2026-08-28", remediation_verified=0)
    result = ControlEvaluator().evaluate(_validation_req(), "VULN-008", atoms, as_of=AS_OF)
    assert _data_status(result) == AtomStatus.VIOLATED
    assert result.verdict == Verdict.FAIL  # was PASS before Phase 6


def test_fix5_verified_with_evidence_satisfies_data_check():
    atoms = _db("VULN-005", severity="HIGH", status="PATCHED", discovered_at="2026-09-01",
                patched_at="2026-09-10", remediation_verified=1,
                verification_evidence="SCAN-VERIFY-3100: Rescan confirmed patched in v15.4")
    result = ControlEvaluator().evaluate(_validation_req(), "VULN-005", atoms, as_of=AS_OF)
    data = next(a for a in result.atom_results if a.aspect == "DATA")
    assert data.status == AtomStatus.SATISFIED and "SCAN-VERIFY-3100" in data.explanation


def test_fix5_flag_without_evidence_reference_is_unknown():
    atoms = _db("VULN-012", severity="LOW", status="CLOSED", discovered_at="2026-09-01",
                patched_at="2026-09-10", remediation_verified=1)
    result = ControlEvaluator().evaluate(_validation_req(), "VULN-012", atoms, as_of=AS_OF)
    assert _data_status(result) == AtomStatus.UNKNOWN and result.verdict != Verdict.PASS


def test_fix5_open_finding_is_not_failed_by_validation_requirement():
    atoms = _db("VULN-001", severity="CRITICAL", status="OPEN", discovered_at="2026-10-02",
                remediation_verified=1)
    result = ControlEvaluator().evaluate(_validation_req(), "VULN-001", atoms, as_of=AS_OF)
    assert _data_status(result) == AtomStatus.UNKNOWN and result.verdict == Verdict.INCONCLUSIVE


def test_fix5_binder_selects_verification_evidence():
    from src.evaluation.binder import SchemaBinder

    columns = SchemaBinder.DEFAULT_HINTS["vulnerability"][2]
    assert "remediation_verified" in columns and "verification_evidence" in columns


def test_fix5_passing_mention_of_validation_is_not_a_validation_demand():
    ir = _ir(_req("R5b", "Critical findings must be remediated within 7 calendar days. The clock starts when "
                         "a finding is validated, not when it is first reported.", action="remediated",
                  scope="Critical", deadline="within 7 calendar days"))
    atoms = _db("VULN-008", severity="CRITICAL", status="CLOSED", discovered_at="2026-08-26",
                patched_at="2026-08-28", remediation_verified=0)
    data = next(a for a in ControlEvaluator().evaluate(ir, "VULN-008", atoms, as_of=AS_OF).atom_results
                if a.aspect == "DATA")
    assert data.status == AtomStatus.SATISFIED  # judged on the 7-day target, as before


def test_fix4_table_row_scope_and_non_severity_wording():
    row = _ir(_req("R4c", "High findings must be remediated within 30 calendar days.", action="remediated",
                   scope="High", deadline="within 30 calendar days"))
    crit = _db("VULN-001", severity="CRITICAL", status="OPEN", discovered_at="2026-06-01")
    assert ControlEvaluator().evaluate(row, "VULN-001", crit, as_of=AS_OF).verdict == Verdict.INCONCLUSIVE
    services = _ir(_req("R4d", "Vulnerabilities affecting critical business services must be remediated "
                               "within 30 calendar days.", action="remediated",
                        scope="Vulnerabilities affecting critical business services",
                        deadline="within 30 calendar days"))
    high = _db("VULN-003", severity="HIGH", status="OPEN", discovered_at="2026-06-01")
    assert ControlEvaluator().evaluate(services, "VULN-003", high, as_of=AS_OF).verdict == Verdict.FAIL


# ------------------------------------------- fix 3 correction: status needs a remediation duty

_UNRELATED = [
    ("R3d", "An exception must identify the finding, business justification, compensating controls, "
            "approver, approval date, and expiry date.", "identify"),
    ("R3e", "Security Operations must produce a monthly vulnerability report showing open findings by "
            "severity, overdue items and remediation performance.", "produce"),
    ("R3f", "Exception approvals must be retained as evidence.", "retained"),
    ("R3g", "Exceptions for Critical or High findings require approval from the Head of Information "
            "Security.", "approved"),
    ("R3h", "The Technology Asset Owner is accountable for ensuring that an approved remediation plan is "
            "assigned to a named technical owner.", "assigned"),
]


def test_fix3b_open_or_in_progress_status_does_not_fail_unrelated_requirements():
    for req_id, text, action in _UNRELATED:
        ir = _ir(_req(req_id, text, action=action))
        for status in ("OPEN", "IN_PROGRESS"):
            for extra in ({}, {"exception_expires_at": "2026-11-04"}):
                atoms = _db("V-1001", severity="CRITICAL", status=status, discovered_at="2026-11-10", **extra)
                result = ControlEvaluator().evaluate(ir, "V-1001", atoms, as_of=AS_OF)
                assert _data_status(result) == AtomStatus.UNKNOWN, (req_id, status, extra)
                assert result.verdict == Verdict.INCONCLUSIVE, (req_id, status, extra)


def test_fix3b_breached_remediation_deadline_still_fails_for_open_and_in_progress():
    ir = _ir(_req("R3i", "Critical findings must be remediated within 7 calendar days.", action="remediated",
                  scope="Critical", deadline="within 7 calendar days"))
    for status in ("OPEN", "IN_PROGRESS"):
        atoms = _db("V-1001", severity="CRITICAL", status=status, discovered_at="2026-11-10")
        assert ControlEvaluator().evaluate(ir, "V-1001", atoms, as_of=AS_OF).verdict == Verdict.FAIL
    within = _db("V-1001", severity="CRITICAL", status="OPEN", discovered_at="2026-11-25")
    assert ControlEvaluator().evaluate(ir, "V-1001", within, as_of=AS_OF).verdict != Verdict.FAIL


def test_fix3b_lapsed_exception_fails_only_a_remediation_obligation():
    duty = _ir(_req("R3j", "Critical findings must be remediated or covered by an approved exception within 7 calendar days.",
                    action="remediated or covered", deadline="within 7 calendar days"))
    atoms = _db("VULN-007", severity="CRITICAL", status="IN_PROGRESS", discovered_at="2026-09-15",
                exception_expires_at="2026-11-04")
    result = ControlEvaluator().evaluate(duty, "VULN-007", atoms, as_of=AS_OF)
    assert _data_status(result) == AtomStatus.VIOLATED and "Exception expired" in result.atom_results[0].explanation


def test_fix3b_permission_to_close_is_not_a_duty_to_close():
    ir = _ir(_req("R3k", "A remediation ticket may be closed only after a verification scan confirms the fix.",
                  action="closed", modality=ModalityType.OPTIONAL))
    atoms = _db("V-1001", severity="CRITICAL", status="OPEN", discovered_at="2026-11-10")
    assert ControlEvaluator().evaluate(ir, "V-1001", atoms, as_of=AS_OF).verdict != Verdict.FAIL


def test_fix3b_closed_unvalidated_behaviour_is_preserved():
    ir = _ir(_req("R3l", "A finding cannot be marked remediated solely because a ticket was closed; "
                         "validation evidence is required.", action="required"))
    atoms = _db("V-1003", severity="MEDIUM", status="CLOSED", discovered_at="2026-10-15", remediation_verified=0)
    result = ControlEvaluator().evaluate(ir, "V-1003", atoms, as_of=AS_OF)
    assert _data_status(result) == AtomStatus.VIOLATED and result.verdict == Verdict.FAIL


def test_fix3b_lapsed_exception_still_counts_against_a_time_limited_requirement():
    # REQ-046 behaviour is tracked separately; the correction must not turn this FAIL into a PASS.
    ir = _ir(_req("R3m", "No exception may exceed 90 calendar days.", action="exceed",
                  deadline="90 calendar days"))
    atoms = _db("VULN-007", severity="HIGH", status="OPEN", discovered_at="2026-09-01",
                exception_expires_at="2026-11-04")
    assert ControlEvaluator().evaluate(ir, "VULN-007", atoms, as_of=AS_OF).verdict != Verdict.PASS


# ------------------------- fix 3C: expiry, open status without deadline, exception duration


def test_fix3c_disjunctive_duty_without_deadline_is_inconclusive_not_fail():
    # TECH-024 REQ-059: "assigned, remediated or submitted for exception approval within the required period".
    ir = _ir(_req("R3n", "Ensures findings are assigned, remediated or submitted for exception approval within "
                         "the required period.", action="ensure or assigned or remediated or submitted"))
    for status, extra in (("OPEN", {}), ("IN_PROGRESS", {}), ("OPEN", {"exception_status": "APPROVED",
                                                                     "exception_expires_at": "2026-11-04"})):
        atoms = _db("V-1001", severity="CRITICAL", status=status, discovered_at="2026-11-10", **extra)
        result = ControlEvaluator().evaluate(ir, "V-1001", atoms, as_of=AS_OF)
        assert _data_status(result) == AtomStatus.UNKNOWN and result.verdict == Verdict.INCONCLUSIVE


def test_fix3c_lapsed_exception_does_not_fail_a_conditional_reassessment_duty():
    # TECH-024 REQ-049: the trigger (control failure / internet exposure) is not evidenced by expiry.
    ir = _ir(_req("R3o", "If the compensating control fails or the affected asset becomes internet-facing, the "
                         "exception must be reassessed within one business day.", action="reassessed",
                  object="exception", deadline="within one business day",
                  condition="If the compensating control fails or the affected asset becomes internet-facing"))
    atoms = _db("VULN-007", severity="CRITICAL", status="OPEN", discovered_at="2026-09-15",
                exception_status="APPROVED", exception_expires_at="2026-11-04")
    assert ControlEvaluator().evaluate(ir, "VULN-007", atoms, as_of=AS_OF).verdict == Verdict.INCONCLUSIVE


def _exception_limit():
    return _ir(_req("R3p", "No exception may exceed 90 calendar days.", action="exceed",
                    modality=ModalityType.PROHIBITION, deadline="90 calendar days"))


def test_fix3c_exception_limit_is_not_measured_from_discovery():
    ir = _exception_limit()
    none = _db("VULN-001", severity="CRITICAL", status="OPEN", discovered_at="2026-10-02", exception_status="NONE")
    patched = _db("VULN-005", severity="HIGH", status="PATCHED", discovered_at="2026-09-10",
                  patched_at="2026-09-28", exception_status="NONE")
    no_start = _db("VULN-007", severity="CRITICAL", status="OPEN", discovered_at="2026-09-15",
                   exception_status="APPROVED", exception_id="EXC-2026-0042", exception_expires_at="2026-11-04")
    for entity, atoms in (("VULN-001", none), ("VULN-005", patched), ("VULN-007", no_start)):
        result = ControlEvaluator().evaluate(ir, entity, atoms, as_of=AS_OF)
        assert _data_status(result) == AtomStatus.UNKNOWN, entity
        assert result.verdict == Verdict.INCONCLUSIVE, entity


def test_fix3c_exception_limit_is_decided_when_the_exception_dates_are_known():
    ir = _exception_limit()
    long = _db("VULN-009", severity="HIGH", status="OPEN", discovered_at="2026-01-05", exception_status="APPROVED",
               exception_approved_at="2026-01-10", exception_expires_at="2026-06-30")
    short = _db("VULN-010", severity="HIGH", status="OPEN", discovered_at="2026-09-01", exception_status="APPROVED",
                exception_approved_at="2026-09-05", exception_expires_at="2026-11-30")
    assert _data_status(ControlEvaluator().evaluate(ir, "VULN-009", long, as_of=AS_OF)) == AtomStatus.VIOLATED
    assert _data_status(ControlEvaluator().evaluate(ir, "VULN-010", short, as_of=AS_OF)) == AtomStatus.SATISFIED
