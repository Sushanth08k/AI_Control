"""Statements without a modal that exempt, limit or define part of a nearby rule.

Expected answers for POL-DATA-021 v1.2: each supporting sentence must be attached to the
requirement it qualifies instead of being left as an unclassified statement.
"""
from pathlib import Path

import pytest

from src.clause_parser import ClauseParser
from src.pipeline import ControlExtractionPipeline

POLICY = Path("datasets/demo/policies/standalone/POL-DATA-021_Transaction_Record_Retention_and_Archival_Policy.pdf")


@pytest.fixture(scope="module")
def requirements():
    result = ControlExtractionPipeline(use_embeddings=False).run_bytes(POLICY.read_bytes(), POLICY.name)
    return result


def find(result, start):
    found = [q for q in result.requirements if q.requirement_text.startswith(start)]
    assert len(found) == 1, (start, [q.requirement_text for q in result.requirements])
    return found[0]


@pytest.mark.parametrize(("requirement", "field", "statement"), [
    ("Disposition of archived transaction records", "exceptions",
     "Held records are never eligible for disposition (see Section 5)."),
    ("The Head of Records Management may approve an exception", "conditions",
     "No exception can shorten the seven-year retention period."),
    ("Customer transaction records must be retained", "conditions",
     "Where a record falls under more than one retention rule, the longest period applies."),
    ("Archived transaction records must be retained", "conditions",
     "Moving a record to the archive does not shorten its retention."),
    ("An archival batch with a count or checksum mismatch", "conditions",
     "A batch is complete when ArchiveStore holds the same number of records"),
])
def test_statement_attached(requirements, requirement, field, statement):
    values = getattr(find(requirements, requirement), field)
    assert any(v.startswith(statement) for v in values), values


@pytest.mark.parametrize(("requirement", "term"), [
    ("Records on an account under an active legal hold must not be archived", "legal hold"),
    ("Records on an account under an active legal hold must not be destroyed", "legal hold"),
    ("The Archive Operations Team must record each archival batch", "batch number"),
    ("The Head of Records Management must record the batch number", "batch number"),
])
def test_definition_attached(requirements, requirement, term):
    assert term in find(requirements, requirement).definitions


def test_statements_not_attached_elsewhere(requirements):
    # The exception limit belongs to the rule granting exceptions, not to the record-keeping rule.
    assert not find(requirements, "The Head of Records Management must record").conditions
    # The ineligibility exception does not leak onto the self-approval prohibition.
    assert not find(requirements, "The requester of a disposition").exceptions
    texts = [u.text for u in requirements.unclassified_statements]
    assert not any(t.startswith(("Held records", "No exception", "A legal hold", "A batch is complete"))
                   for t in texts)


def test_policy_scope_statement_is_not_a_definition(requirements):
    assert not any("policy" in q.definitions for q in requirements.requirements)


@pytest.mark.parametrize("sentence", [
    "Records on an account under an active legal hold must not be archived or destroyed, "
    "even when their retention period has ended.",
    "Backups must be kept, even if the system is retired.",
])
def test_even_when_is_not_a_condition(sentence):
    clause = ClauseParser().parse(sentence)
    assert not any("even" in c or c.startswith(("when", "if")) for c in clause.conditions)
    assert all(s.object is None or "even" not in s.object for s in clause.segments)


def test_before_in_a_prohibition_is_the_time_limit():
    clause = ClauseParser().parse(
        "A transaction record must not be archived before the seventh anniversary of its transaction date.")
    assert clause.conditions == []
    assert clause.dependencies == ["before the seventh anniversary of its transaction date"]
    ordered = ClauseParser().parse("Changes must be approved before deployment to production.")
    assert ordered.conditions == ["before deployment to production"]
