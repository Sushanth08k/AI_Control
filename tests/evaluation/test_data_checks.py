import pytest

from src.evaluation.compiler import RequirementIRCompiler
from src.evaluation.evaluator import ControlEvaluator, Verdict
from src.evaluation.evidence import EvidenceAtom, EvidenceProvenance
from src.models import ControlRequirement, ModalityType


def compile_rule(checks=None):
    requirement = ControlRequirement(
        requirement_id="R1", requirement_text="Kiosks must disable guest mode.",
        action="disable", scope="Kiosks", modality=ModalityType.MANDATORY,
    )
    return RequirementIRCompiler(boolean_checks={"R1": checks or {}}).compile_all([requirement])[0]


def observation(value, field="guest_mode", requirement="R1"):
    return EvidenceAtom(entity_id="K1", requirement_id=requirement, attribute=field,
                        value=value, source_id="settings",
                        provenance=EvidenceProvenance(source_id="settings"))


def evaluate(rule, *atoms):
    return ControlEvaluator().evaluate(rule, "K1", list(atoms), as_of="2026-01-01")


@pytest.mark.parametrize("value", [True, False, None, "ok", 10])
def test_unbound_record_never_passes(value):
    result = evaluate(compile_rule(), observation(value))
    assert result.verdict == Verdict.INCONCLUSIVE
    assert "No supported" in result.atom_results[0].explanation


@pytest.mark.parametrize(("value", "expected"), [
    (True, Verdict.FAIL), (False, Verdict.PASS), ("false", Verdict.INCONCLUSIVE),
    (0, Verdict.INCONCLUSIVE), (None, Verdict.INCONCLUSIVE),
])
def test_boolean_binding(value, expected):
    atom = observation(value)
    result = evaluate(compile_rule({"guest_mode": False}), atom, observation(True, "other"))
    assert result.verdict == expected
    assert result.atom_results[0].evidence_atom_ids == [atom.atom_id]


def test_scope_and_conflict():
    rule = compile_rule({"guest_mode": False})
    for atoms in ([], [observation(False, requirement="R2")], [observation(False, "other")],
                  [observation(False), observation(True)]):
        assert evaluate(rule, *atoms).verdict == Verdict.INCONCLUSIVE


def test_all_checks_required():
    rule = compile_rule({"guest_mode": False, "locked": True})
    assert evaluate(rule, observation(False)).verdict == Verdict.INCONCLUSIVE
    assert evaluate(rule, observation(True)).verdict == Verdict.FAIL
    assert evaluate(rule, observation(False), observation(True, "locked")).verdict == Verdict.PASS


@pytest.mark.parametrize(("field", "count", "expected"), [
    ("checksum_match", 8, Verdict.PASS),
    ("checksum_match", 7, Verdict.FAIL),
    ("checksum_match", 9, Verdict.INCONCLUSIVE),
    ("message", 8, Verdict.INCONCLUSIVE),
])
def test_log_requires_a_supported_check(field, count, expected):
    rule = compile_rule()
    rule.atoms[0].aspect = "LOG"
    rule.atoms[0].predicate = "verify"
    rule.sufficiency_profile.required_aspects = ["LOG"]
    log = observation(count, field)
    log.aspect = "LOG"
    assert evaluate(rule, log, observation(8, "transferred_count")).verdict == expected
