"""Targeted tests for the association improvements (proposals 5, 2, 1 and 4).

Each case is a failure example from the error analysis, using the policy's own wording.
"""
import pytest

from src import association as A
from src.association import explain_pair


@pytest.fixture(autouse=True)
def all_stages():
    saved = set(A.ENABLED)
    A.ENABLED.clear()
    A.ENABLED.update(A.ALL_STAGES)
    yield
    A.ENABLED.clear()
    A.ENABLED.update(saved)


# --- Proposal 5: qualifier veto only for genuine sibling categories --------------------
def test_required_vs_final_disposal_approval_is_not_a_hard_conflict():
    # DATA-017 D1: previously vetoed to p = 0
    f = explain_pair("No record may be permanently deleted before the required approval has been recorded.",
                     "Final disposal approval must be obtained from an authorized Data Governance approver.")
    assert f["qual_conflict"] == 0


def test_critical_service_vs_critical_severity_row_is_not_a_hard_conflict():
    # TECH-024 T1: "standard target" vs "remediation target" was treated as rival categories
    f = explain_pair("Severity: Critical; Remediation target: 7 calendar days; Required action: remediate or isolate.",
                     "Where a vulnerability affects a critical service and the standard target cannot be met, "
                     "the owner must request an exception.",
                     context=["Severity: High; Remediation target: 30 calendar days; Required action: remediate."])
    assert f["qual_conflict"] == 0


def test_severity_siblings_remain_a_hard_conflict():
    f = explain_pair("Critical findings must be remediated within 7 calendar days.",
                     "Exceptions for High findings require approval from the Head of Vulnerability Management.",
                     context=["High findings must be remediated within 30 calendar days."])
    assert f["qual_conflict"] == 1


def test_table_row_values_form_sibling_categories():
    frames = A.parse_frames(["Tier: Gold; Owner: Ops", "Tier: Silver; Owner: Ops"], lambda t: set(t.lower().split()))
    cats = A.sibling_categories(frames, ["Tier: Gold; Owner: Ops", "Tier: Silver; Owner: Ops"])
    assert any({"gold", "silver"} <= c for c in cats)


# --- Proposal 2: evidence stages --------------------------------------------------------
def test_existence_evidence_does_not_match_an_exercise_obligation():
    # BCP-055 B2: "Current continuity and disaster recovery plans" proves the plans exist
    anchor = "Critical business continuity and disaster recovery plans must be exercised at least annually."
    wrong = explain_pair(anchor, "Current continuity and disaster recovery plans.", target_kind="evidence",
                         anchor_section="7", target_section="9")
    right = explain_pair(anchor, "Exercise plans, attendance, results and action logs.", target_kind="evidence",
                         anchor_section="7", target_section="9")
    assert wrong["stage_mismatch"] == 1 and wrong["stage_match"] == 0
    assert right["stage_match"] == 1


def test_post_incident_evidence_does_not_match_intake_and_triage():
    # IR-042 I5
    f = explain_pair("Security Operations must record each reported event, assign a unique incident reference "
                     "and perform initial triage.", "Post-incident reports and corrective action tracking.",
                     target_kind="evidence", anchor_section="4", target_section="9")
    assert f["stage_mismatch"] == 1


def test_leaver_notifications_match_disabling_access():
    # SEC-021 S3 (missed in the baseline)
    f = explain_pair("Terminated users' access must be disabled promptly in accordance with the termination "
                     "classification and HR instruction.", "Joiner, mover and leaver notifications and completion evidence.",
                     target_kind="evidence", anchor_section="7", target_section="9")
    assert f["stage_match"] == 1


def test_obligation_can_need_several_evidence_stages():
    f = A.parse_frames(["Technology owners must maintain and test disaster recovery procedures."], lambda t: set())[0]
    assert {"existence", "execution"} <= f.req_stages


def test_stage_is_a_feature_not_a_veto():
    m = A.AssociationModel(weights=A.np.zeros(len(A.FEATURES)))
    assert m.prob({"stage_mismatch": 1.0}) == 0.5


# --- Proposal 1: dependency test --------------------------------------------------------
def test_key_rotation_and_compromise_revocation_are_sibling_obligations():
    rot = "Keys must be rotated according to approved cryptoperiods, vendor guidance and risk assessment."
    rev = ("Keys suspected of compromise must be revoked or replaced promptly, and affected data protection "
           "must be reassessed.")
    assert explain_pair(rot, rev)["sibling_obligation"] == 1
    assert explain_pair(rev, rot)["sibling_obligation"] == 1


def test_encryption_at_rest_and_in_transit_are_sibling_obligations():
    f = explain_pair("Sensitive and confidential information must be encrypted at rest using bank-approved "
                     "cryptographic algorithms and configurations.",
                     "Sensitive information transmitted over untrusted or external networks must use approved "
                     "secure transport protocols.")
    assert f["sibling_obligation"] == 1


def test_continuity_plans_and_third_party_dependencies_are_separate_duties():
    # BCP-055 B5: "notification arrangements are documented" is not an escalation
    f = explain_pair("Critical business units must maintain documented continuity plans describing activation "
                     "criteria, decision authority, roles, workarounds, communications and recovery steps.",
                     "Business owners must identify critical third-party dependencies and confirm that continuity "
                     "commitments, recovery objectives and notification arrangements are documented.",
                     anchor_section="4", target_section="8")
    assert f["_rel"] != "escalation"
    assert f["sibling_obligation"] == 1


def test_supporting_obligations_are_not_marked_as_siblings():
    anchor = "Normal changes require documented impact assessment and approval before implementation."
    approval = explain_pair(anchor, "Approval must be recorded in the change record before implementation, except "
                            "for the emergency process in Section 8.", anchor_section="3.2", target_section="5")
    assess = explain_pair(anchor, "The assessment must consider affected services, security, data, dependencies, "
                          "customer impact, rollback feasibility.", anchor_section="3.2", target_section="4")
    for f in (approval, assess):
        assert f["dep_object"] == 1 and f["sibling_obligation"] == 0


def test_explicit_section_reference_is_a_dependency():
    f = explain_pair("If the target cannot be met, the owner must request a time-bound exception under Section 7.",
                     "Exceptions must be approved before the target date.", anchor_section="4", target_section="7")
    assert f["dep_explicit_ref"] == 1


def test_closure_rationale_depends_on_incident_closure():
    # IR-042 I2: nominalisation of the obligation's verb (close -> closure)
    f = explain_pair("An incident may be closed only when containment and recovery are complete.",
                     "Closure rationale must be recorded.", anchor_section="8", target_section="8")
    assert f["dep_nominal"] == 1 and f["sibling_obligation"] == 0


def test_actor_penalty_is_replaced_when_actor_swap_is_on():
    from src.cross_section import Unit
    assert "actor_swap" in A.ENABLED
    f = explain_pair("The archival eligibility assessment must be performed by Data Governance.",
                     "The database administration team must prepare an archival eligibility report.")
    assert f["other_obligation"] == 0


# --- Proposal 4: approval frames, clause typing, back-references ------------------------
def test_approval_frame_reads_what_is_approved_and_by_whom():
    f = A.parse_frames(["Recovery objectives must be approved by the accountable business owner."],
                       lambda t: set())[0]
    assert "objectiv" in f.approved and {"business", "owner"} & f.approver


def test_disposal_approval_matches_permanent_deletion():
    # DATA-017 D1: delete / dispose share one key
    f = explain_pair("No record may be permanently deleted before the required approval has been recorded.",
                     "Final disposal approval must be obtained from an authorized Data Governance approver.")
    assert f["approval_object_match"] == 1 and f["approval_needed"] == 1


def test_retrospective_approval_clause_is_not_typed_as_deadline():
    # SEC-021 S2: "...; retrospective approval must be obtained within two business days"
    f = explain_pair("Emergency access may be used only to restore service, address a security incident or "
                     "prevent material customer harm.",
                     "The user must record the reason, systems accessed and actions performed; retrospective "
                     "approval must be obtained within two business days.")
    assert f["_rel"] == "approval"


def test_clauses_are_split_at_semicolons():
    f = A.parse_frames(["The user must record the reason; approval must be obtained within two days."],
                       lambda t: set(t.lower().split()))[0]
    assert len(f.clauses) == 2


def test_definite_back_reference_is_resolved_in_section():
    # IR-042 I3: "The incident record must ..." refers to the obligation that introduces the record
    f = explain_pair("Security Operations must record each reported event in an incident record.",
                     "The incident record must document the rationale for classification and all material decisions.",
                     anchor_section="5", target_section="5")
    assert f["dep_backref"] == 1


def test_ambiguous_back_reference_is_shared_not_guessed():
    f = explain_pair("Security Operations must open an incident record for each event.",
                     "The incident record must document the rationale for classification.",
                     anchor_section="5", target_section="5",
                     context=["Investigators must update the incident record after containment."])
    assert f["dep_backref"] == 0.5


def test_stages_off_reproduce_the_old_features():
    A.ENABLED.clear()
    f = explain_pair("No record may be permanently deleted before the required approval has been recorded.",
                     "Final disposal approval must be obtained from an authorized Data Governance approver.")
    new = ("qual_conflict_soft", "stage_match", "stage_mismatch", "evidence_object_match", "dep_object", "dep_nominal",
           "dep_qualifies", "dep_explicit_ref", "dep_backref", "sibling_obligation", "approval_object_match",
           "approval_needed")
    assert all(f[n] == 0 for n in new)
    assert f["qual_conflict"] == 1   # the old, broad veto


# --- Refinements found on the tuning policies -------------------------------------------
def test_thing_acted_on_named_inside_a_later_rule_is_a_dependency():
    # DATA-017 D4 and CHG-042 C2 (tuning): b mentions what a acts on, outside b's own subject
    f = explain_pair("A cryptographic hash, such as SHA-256, must be generated for each archival package.",
                     "After transfer, the integrity of the archived package must be verified by recalculating the hash.")
    g = explain_pair("The implementation owner must ensure that test results are recorded before production deployment.",
                     "An emergency change must not be used to bypass the requirement to retain test results.")
    assert f["dep_object"] == 1 and g["dep_object"] == 1 and g["sibling_obligation"] == 0


def test_rule_about_something_the_obligation_introduces_is_a_dependency():
    # VM-01 V1 (tuning): "covered by an approved exception" -> "An exception must identify ..."
    f = explain_pair("Critical findings must be remediated or covered by an approved exception within 7 days.",
                     "An exception must identify the finding, business justification, compensating controls, approver "
                     "and expiry date.")
    assert f["dep_object"] == 1 and f["sibling_obligation"] == 0


def test_table_row_is_never_a_sibling_obligation():
    f = explain_pair("Record category: Customer transaction records; Minimum retention period: 5 years",
                     "Records must not be archived for disposal merely because they have exceeded the retention period.")
    assert f["sibling_obligation"] == 0


def test_generic_evidence_head_takes_its_modifier_stage():
    # "Data integrity verification results" is completion evidence for "must be verified"
    f = explain_pair("After transfer, the integrity of the archived package must be verified by recalculating the hash.",
                     "Data integrity verification results", target_kind="evidence")
    g = explain_pair("The archival eligibility assessment must be performed at least once every calendar quarter.",
                     "Quarterly archival eligibility reports", target_kind="evidence")
    assert f["stage_match"] == 1 and g["stage_match"] == 1
