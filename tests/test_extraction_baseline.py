from types import SimpleNamespace as Item

import pytest

from bench.extraction_baseline import MANIFEST, load_external_evaluation_dataset, score


def policy(name):
    _, cases = load_external_evaluation_dataset(MANIFEST)
    return next(c for c in cases if c.case_id == name)


def prediction(text, number=1):
    return Item(document_names=["shipping.txt"], requirement_id=f"REQ-{number}",
                original_requirement_text=text, requirement_text=text,
                source_fragments=[Item(text=text, document_name="shipping.txt")],
                actor="Drivers", modality="must", action_lemma="report",
                object="damaged parcels", normalized_deadline="within 2 business days")


def test_wrong_time_unit_is_an_error_even_when_anchor_matches():
    case = policy("shipping")
    case.expected_requirements = [case.expected_requirements[2]]
    req = prediction("Drivers must report damaged parcels within two calendar days.")
    counts, errors = score(case, Item(requirements=[req]))
    assert counts["matched"] == 1 and counts["complete"] == 0
    assert counts["found"] == 1 and "normalized_deadline" in errors[0]
    req.normalized_deadline = "within 2 calendar days"
    req.source_fragments[0].document_name = "other.txt"
    assert score(case, Item(requirements=[req]))[0]["found"] == 0


def test_duplicates_and_merges_do_not_inflate_recall():
    case = policy("shipping")
    case.expected_requirements = case.expected_requirements[2:4]
    a = "Drivers must report damaged parcels."
    b = "Supervisors must report damaged parcels."
    counts, errors = score(case, Item(requirements=[prediction(a), prediction(a, 2)]))
    assert (counts["matched"], counts["produced"]) == (1, 2)
    assert any("possible split" in e for e in errors)
    counts, errors = score(case, Item(requirements=[prediction(a + " " + b)]))
    assert counts["matched"] == 1
    assert any("possible merge" in e for e in errors)


def test_missing_outputs_count_against_field_and_cell_coverage():
    counts, _ = score(policy("equipment"), Item(requirements=[]))
    assert counts["total:actor"] == 3 and counts["correct:actor"] == 0
    assert counts["cells"] == 6 and counts["located"] == 0


def test_invalid_annotation_is_rejected():
    case = policy("shipping")
    case.expected_requirements[0].anchor_substring = "invented clause"
    with pytest.raises(ValueError, match="Missing source"):
        score(case, Item(requirements=[]))
