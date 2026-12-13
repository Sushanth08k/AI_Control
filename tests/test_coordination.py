"""Coordination must preserve the original evidence and independent restrictions."""
import pytest

from src.pipeline import ControlExtractionPipeline


@pytest.fixture(scope="module")
def extract():
    pipeline = ControlExtractionPipeline()
    return lambda s: pipeline.run_bytes(s.encode(), "coordination.txt").requirements


def test_list_items_do_not_become_commands(extract):
    req, = extract("Evidence must include asset inventories, access approvals, test results and patch status.")
    assert req.action_lemma == "include"
    assert "patch status" in req.object


def test_independent_passive_actions_have_one_original_source(extract):
    s = "Access must be provisioned from an approved request and validated against the authorized role profile."
    a, b = extract(s)
    assert a.action_lemma == "provision" and b.action_lemma == "validate"
    assert "validated" not in a.requirement_text and "provisioned" not in b.requirement_text
    assert all(q.original_requirement_text == q.source_fragments[0].text == s for q in (a, b))


def test_shared_scope_and_separate_roles(extract):
    q, = extract("Backup performance and recovery readiness must be reviewed at least quarterly.")
    assert q.object == "Backup performance and recovery readiness"
    roles = extract("Employees and contractors must report suspected security incidents promptly.")
    assert {q.actor.lower() for q in roles} == {"employees", "contractors"}
    assert len({q.requirement_text for q in roles}) == 2


def test_alternatives_and_independent_actions(extract):
    s = "Conflicting duties must be identified and prevented or mitigated through documented controls."
    a, b = extract(s)
    assert a.action_lemma == "identify"
    assert b.action_lemma == "prevent or mitigate"
    assert all(q.source_fragments[0].text == s for q in (a, b))
    q, = extract("Records must be deleted, anonymized or destroyed using approved methods.")
    assert q.action_lemma == "delete or anonymize or destroy"


def test_second_modal_has_its_own_subject(extract):
    s = "Backup jobs must be monitored for completion and failures must be investigated and resolved."
    monitor, investigate, resolve = extract(s)
    assert monitor.object == "Backup jobs"
    assert investigate.object == resolve.object == "failures"
    assert [q.action_lemma for q in (monitor, investigate, resolve)] == ["monitor", "investigate", "resolve"]


def test_trailing_condition_belongs_to_last_action(extract):
    text = ("Alerts must be triaged, assigned a severity and linked to an incident record "
            "where investigation confirms a security incident.")
    triage, assign, link = extract(text)
    assert triage.condition is None and assign.condition is None
    assert link.condition == "where investigation confirms a security incident"
    assert len({q.requirement_text for q in (triage, assign, link)}) == 3
    assert all(q.original_requirement_text == text for q in (triage, assign, link))


def test_approval_is_scoped_to_approval_action(extract):
    evidence, approval = extract("An extension must be supported by a risk assessment and approved by the Risk Officer.")
    assert "approved" not in evidence.requirement_text
    assert approval.actor == "Risk Officer"


def test_repeated_review_with_schedule_continuation(extract):
    text = ("Settlement officers must review unmatched payments. These reviews must occur every week. "
            "Settlement officers shall review unmatched payments weekly.")
    q, = extract(text)
    assert q.normalized_frequency == "weekly"
    assert len(q.source_fragments) == 3
