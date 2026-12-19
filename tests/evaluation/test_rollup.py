from src.evaluation.agents.orchestrator import OrchestrationReport
from src.evaluation.evaluator import AtomStatus, EvaluatedAtom, EvaluationResult, Verdict
from src.evaluation.rollup import policy_verdict, requirement_verdict
from src.evaluation.runner import EvaluationRecord


def _record(req, entity, verdict, atoms=(), explanation=""):
    result = EvaluationResult(
        requirement_id=req, entity_id=entity, verdict=Verdict(verdict), as_of="2026-11-28",
        atom_results=[EvaluatedAtom(atom_id=f"{req}:a{i}", aspect=asp, status=AtomStatus(st), explanation=ex)
                      for i, (asp, st, ex) in enumerate(atoms)],
        explanation_text=explanation or f"{req}/{entity} {verdict}",
    )
    return EvaluationRecord(requirement_id=req, domain="data_archival", entity_id=entity,
                            report=OrchestrationReport(mode="M1", result=result))


def test_any_entity_failure_fails_the_requirement():
    v = requirement_verdict("R1", [_record("R1", "E1", "PASS"), _record("R1", "E2", "FAIL"),
                                   _record("R1", "E3", "INCONCLUSIVE")])
    assert v.verdict == "FAIL"
    assert v.deciding_entities == ["E2"]
    assert "1 of 3" in v.reason and "E2" in v.reason


def test_undecided_entity_without_failure_is_inconclusive_with_open_aspects():
    v = requirement_verdict("R1", [
        _record("R1", "E1", "PASS"),
        _record("R1", "E2", "INCONCLUSIVE", [("DATA", "SATISFIED", ""), ("LOG", "UNKNOWN", "no log")]),
    ])
    assert v.verdict == "INCONCLUSIVE"
    assert v.deciding_entities == ["E2"]
    assert v.open_aspects == {"LOG": 1}


def test_all_pass_passes():
    v = requirement_verdict("R1", [_record("R1", "E1", "PASS"), _record("R1", "E2", "PASS")])
    assert v.verdict == "PASS" and v.counts["PASS"] == 2


def test_out_of_scope_entities_are_not_counted():
    out = _record("R1", "E2", "INCONCLUSIVE", [("DATA", "UNKNOWN", "Not applicable: covers critical findings")])
    v = requirement_verdict("R1", [_record("R1", "E1", "PASS"), out])
    assert v.verdict == "PASS"
    assert [e.applicable for e in v.entities] == [True, False]
    only_out = requirement_verdict("R1", [out])
    assert only_out.verdict == "NON_EVALUABLE"


def test_requirement_without_records_is_non_evaluable():
    assert requirement_verdict("R9", []).verdict == "NON_EVALUABLE"


def test_policy_verdict_rules():
    records = [_record("R1", "E1", "PASS"), _record("R2", "E1", "INCONCLUSIVE"), _record("R3", "E1", "NON_EVALUABLE")]
    p = policy_verdict(records, ["R1", "R2", "R3", "R4"])
    assert p.verdict == "INCONCLUSIVE"
    assert p.deciding_requirements == ["R2"]
    assert [r.requirement_id for r in p.requirements] == ["R1", "R2", "R3", "R4"]
    assert p.counts == {"PASS": 1, "FAIL": 0, "INCONCLUSIVE": 1, "NON_EVALUABLE": 2}

    p = policy_verdict(records + [_record("R4", "E1", "FAIL")], ["R1", "R2", "R3", "R4"])
    assert p.verdict == "FAIL" and p.deciding_requirements == ["R4"]

    p = policy_verdict([_record("R1", "E1", "PASS"), _record("R3", "E1", "NON_EVALUABLE")], ["R1", "R3"])
    assert p.verdict == "PASS" and "1 non-evaluable" in p.reason

    assert policy_verdict([], ["R1"]).verdict == "NON_EVALUABLE"
