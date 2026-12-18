"""Recurring requirements ("each month", "every 90 days") are checked against dated occurrences."""
from pathlib import Path

import pytest

from src.db_connector import BankDatabaseRegistry
from src.evaluation.binder import SchemaBinder
from src.evaluation.compiler import RequirementIRCompiler
from src.evaluation.coverage import CoverageRegistry, SourceCoverage
from src.evaluation.evaluator import ControlEvaluator, Verdict
from src.evaluation.evidence import EvidenceAtom, EvidenceProvenance
from src.evaluation.normalize import parse_frequency
from src.evaluation.runner import evaluate_requirement_m1
from src.models import ControlRequirement, ModalityType

DEMO_DB = Path(__file__).resolve().parents[2] / "datasets" / "demo" / "data_archival" / "db"
SOURCE = "bank_archive.db"


def compile_rule(frequency="each month", scope="one archival batch", action="run", text=None):
    requirement = ControlRequirement(
        requirement_id="R1",
        requirement_text=text or f"The Archive Operations Team must {action} {scope} {frequency}.",
        action=action, scope=scope, frequency=frequency, modality=ModalityType.MANDATORY,
    )
    return RequirementIRCompiler().compile_all([requirement])[0]


def occurrence(when, key=None):
    return EvidenceAtom(
        entity_id="*", requirement_id="R1", attribute="occurrence", value=key or f"ARC-{when}",
        event_time=when, source_id=SOURCE,
        provenance=EvidenceProvenance(source_id=SOURCE, entity_mapping="occurrence_of:archival batch"),
    )


def verified_coverage():
    coverage = CoverageRegistry()
    coverage.register(SourceCoverage(
        source_id=SOURCE, source_scope="*", entities_covered=["*"],
        time_window_start="2020-01-01T00:00:00", time_window_end="2030-01-01T00:00:00",
        event_types=["occurrence"], completeness="complete", exhaustively_scanned=True,
        scan_status="success", coverage_verified=True,
    ))
    return coverage


def evaluate(rule, dates, as_of="2026-12-18", coverage=None):
    result = ControlEvaluator(coverage).evaluate(rule, "ARC-1", [occurrence(d) for d in dates], as_of=as_of)
    return result, next(a for a in result.atom_results if a.aspect == "DATA")


@pytest.mark.parametrize(("text", "value", "unit", "calendar"), [
    ("every month", 1, "month", "calendar"),
    ("each quarter", 1, "quarter", "calendar"),
    ("once a year", 1, "year", "calendar"),
    ("every other week", 2, "week", "calendar"),
    ("monthly", 1, "month", "calendar"),
    ("every 90 days", 90, "day", "calendar"),
    ("every 5 business days", 5, "day", "business"),
    ("periodically", None, None, "calendar"),
])
def test_frequency_parsing(text, value, unit, calendar):
    frequency = parse_frequency(text)
    assert (frequency.interval_value, frequency.interval_unit, frequency.calendar_type) == (value, unit, calendar)


MONTHLY = ["2026-08-31T22:15:00+00:00", "2026-09-30T22:15:00", "2026-10-30", "2026-11-20"]


def test_every_completed_month_covered_passes():
    result, data = evaluate(compile_rule(), MONTHLY)
    assert result.verdict == Verdict.PASS
    assert "2026-08 to 2026-11" in data.explanation and "2026-12 is in progress" in data.explanation
    assert len(data.evidence_atom_ids) == 4


@pytest.mark.parametrize(("coverage", "verdict"), [(None, Verdict.INCONCLUSIVE), ("verified", Verdict.FAIL)])
def test_missed_month_fails_only_with_verified_coverage(coverage, verdict):
    dates = [d for d in MONTHLY if not d.startswith("2026-10")]
    result, data = evaluate(compile_rule(), dates, coverage=verified_coverage() if coverage else None)
    assert result.verdict == verdict
    assert "1 of 4 completed month(s): 2026-10" in data.explanation


def test_current_period_alone_is_not_judged():
    result, data = evaluate(compile_rule(), ["2026-12-02"])
    assert result.verdict == Verdict.INCONCLUSIVE
    assert "still in progress" in data.explanation


def test_later_occurrences_are_ignored():
    result, data = evaluate(compile_rule(), MONTHLY, as_of="2026-10-15", coverage=verified_coverage())
    assert result.verdict == Verdict.PASS
    assert "2 occurrence(s) after 2026-10-15 were not counted" in data.explanation


def test_quarterly_calendar_periods():
    rule = compile_rule("every quarter")
    assert evaluate(rule, ["2026-01-05", "2026-06-30", "2026-07-01"])[0].verdict == Verdict.PASS
    result, data = evaluate(rule, ["2026-01-05", "2026-07-01"], coverage=verified_coverage())
    assert result.verdict == Verdict.FAIL and "2026-Q2" in data.explanation


@pytest.mark.parametrize(("dates", "coverage", "verdict"), [
    (["2026-03-01", "2026-05-20", "2026-08-10", "2026-11-01"], None, Verdict.PASS),
    (["2026-03-01", "2026-07-01", "2026-09-01"], "verified", Verdict.FAIL),  # 122-day gap
    (["2026-03-01", "2026-05-20", "2026-08-10"], "verified", Verdict.FAIL),  # overdue since 2026-11-08
    (["2026-03-01", "2026-05-20", "2026-08-10"], None, Verdict.INCONCLUSIVE),
])
def test_rolling_interval(dates, coverage, verdict):
    rule = compile_rule("every 90 days")
    assert evaluate(rule, dates, coverage=verified_coverage() if coverage else None)[0].verdict == verdict


@pytest.mark.parametrize("frequency", ["periodically", "every 5 business days"])
def test_indefinite_or_business_frequency_is_unknown(frequency):
    result, _ = evaluate(compile_rule(frequency), MONTHLY)
    assert result.verdict == Verdict.INCONCLUSIVE


def test_no_occurrence_records_is_unknown():
    result, data = evaluate(compile_rule("every month", "integrity monitoring of ArchiveStore"), [])
    assert result.verdict == Verdict.INCONCLUSIVE


@pytest.mark.parametrize(("rule", "expected"), [
    (compile_rule(), "archival batch"),
    (compile_rule("every month", "integrity monitoring of ArchiveStore"), None),
    (compile_rule(None, text="The Archive Operations Team must run one archival batch."), None),
])
def test_binder_attaches_occurrences_only_when_named(rule, expected):
    binding = SchemaBinder().bind(rule, entity_id="ARC-2026-038")
    assert binding is not None and binding.target_tables == ["transactions_archive"]
    assert (binding.occurrence.name if binding.occurrence else None) == expected


@pytest.mark.skipif(not DEMO_DB.exists(), reason="demo databases not built")
def test_demo_database_monthly_archival_passes():
    report = evaluate_requirement_m1(compile_rule(), "ARC-2026-040", BankDatabaseRegistry(DEMO_DB),
                                     as_of="2026-12-18")
    data = next(a for a in report.result.atom_results if a.aspect == "DATA")
    assert report.result.verdict == Verdict.PASS, data.explanation
    assert "2026-08 to 2026-11" in data.explanation
    occurrences = [a for a in report.evidence_atoms if a.attribute == "occurrence"]
    assert len(occurrences) == 5 and all(a.entity_id == "*" for a in occurrences)
