"""Stage H: requirements are linked to their pieces in other sections."""
from pathlib import Path

import pytest

from src.cross_section import CrossSectionAssembler, _split_role_line, terms
from src.pipeline import ControlExtractionPipeline

FIXTURE = Path(__file__).parent / "fixtures" / "cross_section_policy.md"


@pytest.fixture(scope="module")
def result():
    return ControlExtractionPipeline(use_embeddings=False).run_file(FIXTURE)


def _req(result, phrase):
    return next(r for r in result.requirements if phrase.casefold() in r.requirement_text.casefold())


def _linked(req):
    return " | ".join(l.text for l in req.cross_section_context)


def test_actor_inferred_from_roles_section(result):
    req = _req(result, "Critical patches must be installed")
    assert req.actor and "server operations" in req.actor.casefold()
    assert req.review_required
    assert any(ref.extraction_method == "cross_section_role" for ref in req.attribute_provenance["actor"])


def test_exception_and_approval_rules_linked_across_sections(result):
    req = _req(result, "Critical patches must be installed")
    linked = _linked(req)
    assert "require approval from the Chief Information Security Officer" in linked
    assert all(l.section != "6" or l.role == "actor" for l in req.cross_section_context)


def test_explicit_section_reference_resolved(result):
    req = _req(result, "request a time-bound exception under Section 4")
    refs = [l for l in req.cross_section_context if l.role == "reference"]
    assert {l.section for l in refs} == {"4"}
    assert len(refs) == 2


def test_evidence_item_assigned_to_activity(result):
    req = _req(result, "may be closed only after a compliance scan")
    assert "Compliance scan results" in _linked(req)


def test_extracted_fields_are_not_rewritten(result):
    req = _req(result, "Critical patches must be installed")
    assert req.exceptions == []  # linked text lives in cross_section_context only


def test_pass_can_be_disabled():
    res = ControlExtractionPipeline(use_embeddings=False, cross_section=False).run_file(FIXTURE)
    assert all(not r.cross_section_context for r in res.requirements)


def test_role_line_split_and_terms():
    assert _split_role_line("Security Operations Detects, triages and preserves evidence.") == (
        "Security Operations", "Detects, triages and preserves evidence.")
    assert _split_role_line("Incident Manager Coordinates response and closure.")[0] == "Incident Manager"
    assert terms("records were deleted") & terms("disposal of records") == {"dispos", "record"}
    assert CrossSectionAssembler().assemble is not None


# --- obligation recovery (src/obligation_recovery.py) ---------------------------------------

RECOVERY_DOC = """# Incident Policy

## 3. Severity

| Severity | Indicative impact | Initial escalation |
| --- | --- | --- |
| Critical | Major outage | Incident lead and executive escalation |
| Low | Minor issue | Security Operations queue |

## 4. Exceptions

An exception does not reset the remediation clock.

## 5. Monitoring and Evidence

The following evidence must be retained:

- Triage and containment records.

## 6. Roles and Responsibilities

Security Operations Detects, triages, investigates and preserves evidence.
"""


def _run_recovery():
    from src.pipeline import ControlExtractionPipeline
    return ControlExtractionPipeline(use_embeddings=False).run_bytes(RECOVERY_DOC.encode(), "recovery.md")


def test_table_without_lead_in_becomes_mandatory_rows():
    result = _run_recovery()
    rows = [r for r in result.requirements if "Critical" in (r.original_requirement_text or "")
            or "Security Operations queue" in (r.original_requirement_text or "")]
    assert len(rows) == 2
    assert all(r.modality.value == "unknown" and r.review_required for r in rows)
    assert not [f for f in result.unresolved_fragments if f.table_id]


def test_non_modal_binding_rule_is_recovered():
    result = _run_recovery()
    hits = [r for r in result.requirements if "does not reset the remediation clock" in r.requirement_text]
    assert hits and hits[0].modality.value == "unknown" and hits[0].review_required


def test_unbulleted_role_line_becomes_duty_and_evidence_item_is_not_a_command():
    result = _run_recovery()
    duties = [r for r in result.requirements if "Detects, triages" in r.requirement_text]
    assert duties and duties[0].actor == "Security Operations"
    assert not [r for r in result.requirements if r.requirement_text.startswith("Triage and containment")]


# --- relation-aware association (src/association.py) -----------------------------------------

def test_sentence_relation_types_come_from_syntax():
    from src.association import parse_frames, primary_relation
    from src.cross_section import terms
    texts = [
        "Exceptions for Critical findings require approval from the Head of Information Security.",
        "Where an account is reopened after closure, the retention calculation must restart.",
        "A remediation ticket may be closed only after a verification scan confirms the fix.",
        "Overdue findings must be escalated to the Chief Information Security Officer.",
    ]
    rels = [primary_relation(f.relations, "requirement") for f in parse_frames(texts, terms)]
    # "Exceptions ... require approval from X": the main verb makes it an approval rule.
    assert rels == ["approval", "condition", "closure", "escalation"]


def test_distinguishing_qualifier_conflict_is_detected():
    from src.association import discriminating_modifiers, modifier_families, parse_frames
    from src.cross_section import terms
    frames = parse_frames([
        "Critical findings must be remediated within 7 calendar days.",
        "High findings must be remediated within 30 calendar days.",
        "Medium or Low exceptions require approval from the Vulnerability Manager.",
    ], terms)
    disc = discriminating_modifiers(frames)
    assert {"critical", "high"} <= disc["finding"]
    fam = next(f for f in modifier_families(disc) if "critical" in f)
    assert {"critical", "high"} <= fam
    assert {"medium", "low"} <= set().union(*frames[2].mods.values())


def test_learned_association_keeps_severity_siblings_apart():
    from src.pipeline import ControlExtractionPipeline
    text = """# Vulnerability Policy

## 3. Remediation

Critical findings must be remediated within 7 calendar days.

High findings must be remediated within 30 calendar days.

## 7. Exceptions

Exceptions for Critical findings require approval from the Chief Information Security Officer.

Exceptions for High findings require approval from the Head of Vulnerability Management.
"""
    result = ControlExtractionPipeline(use_embeddings=False).run_bytes(text.encode(), "vm.md")
    crit = next(r for r in result.requirements if r.requirement_text.startswith("Critical findings"))
    linked = [l.text for l in crit.cross_section_context if l.role != "actor"]
    assert not any(t.startswith("Exceptions for High") for t in linked)
