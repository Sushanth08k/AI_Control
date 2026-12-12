from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.associator import CrossContextAssociator
from src.models import AttributeType, ModalityType, RequirementFragment


def _mk_frag(
    fid: str,
    text: str,
    *,
    doc_id: str = "doc-1",
    is_anchor: bool = True,
    kind: str = "obligation",
    sec: str = "sec-1",
    modality: ModalityType = ModalityType.MANDATORY,
    actor: Optional[str] = None,
    action: Optional[str] = None,
    action_lemma: Optional[str] = None,
    obj: Optional[str] = None,
) -> RequirementFragment:
    attrs: Dict[str, str] = {"modality": modality.value}
    if actor:
        attrs["actor"] = actor
    if action:
        attrs["action"] = action
    if obj:
        attrs["object"] = obj
    return RequirementFragment(
        fragment_id=fid,
        document_id=doc_id,
        document_name=f"{doc_id}.txt",
        text=text,
        page=1,
        section_id=sec,
        section_number=sec.replace("sec-", ""),
        block_id=f"blk-{fid}",
        order_index=0,
        primary_attribute=AttributeType.ACTION,
        is_anchor=is_anchor,
        fragment_kind=kind,
        action_lemma=action_lemma,
        attributes=attrs,
    )


def build_semantic_ground_truth() -> List[Dict[str, Any]]:
    """
    Annotated ground-truth cases across partner-derived scenarios, known 6-type pairs,
    unseen conceptual pairs, topical-only distractors, contradictions, and cross-document cases.
    Split strictly by case/document family into dev (for threshold check) and test (untouched).
    """
    cases: List[Dict[str, Any]] = [
        # ---- DEV SPLIT ----
        {
            "case_id": "SEM-DEV-01", "split": "dev", "source_type": "partner-provided-provisional",
            "category": "known_6_type", "rel_group": "backup_to_log_retention",
            "anchor": _mk_frag("A1", "All production databases must be backed up daily.", doc_id="partner-doc3", action="backed up", action_lemma="backup", obj="production databases"),
            "frag": _mk_frag("F1", "Backup logs must be retained for 90 days.", doc_id="partner-doc3", sec="sec-2", action="retained", action_lemma="retain", obj="backup logs"),
            "gold_label": "positive", "gold_anchor_id": "A1",
        },
        {
            "case_id": "SEM-DEV-02", "split": "dev", "source_type": "generated",
            "category": "topical_only", "rel_group": "topical_distractor",
            "anchor": _mk_frag("A2", "Production databases must be backed up daily.", doc_id="dev-2", action="backed up", action_lemma="backup", obj="production databases"),
            "frag": _mk_frag("F2", "Production databases must be monitored continuously.", doc_id="dev-2", sec="sec-2", action="monitored", action_lemma="monitor", obj="production databases"),
            "gold_label": "unrelated", "gold_anchor_id": None,
        },
        {
            "case_id": "SEM-DEV-03", "split": "dev", "source_type": "generated",
            "category": "contradictory", "rel_group": "action_contradiction",
            "anchor": _mk_frag("A3", "Production databases must be backed up daily.", doc_id="dev-3", action="backed up", action_lemma="backup", obj="production databases"),
            "frag": _mk_frag("F3", "Production databases must be deleted after 30 days.", doc_id="dev-3", sec="sec-2", action="deleted", action_lemma="delete", obj="production databases"),
            "gold_label": "contradictory", "gold_anchor_id": None,
        },
        {
            "case_id": "SEM-DEV-04", "split": "dev", "source_type": "generated",
            "category": "unseen_type", "rel_group": "unseen_key_rotation_custody",
            "anchor": _mk_frag("A4", "Encryption keys must be rotated every 90 days.", doc_id="dev-4", action="rotated", action_lemma="rotate", obj="encryption keys"),
            "frag": _mk_frag("F4", "Encryption key rotation records must be retained for 5 years.", doc_id="dev-4", sec="sec-2", action="retained", action_lemma="retain", obj="encryption key rotation records"),
            "gold_label": "positive", "gold_anchor_id": "A4",
        },
        {
            "case_id": "SEM-DEV-05", "split": "dev", "source_type": "generated",
            "category": "cross_document", "rel_group": "cross_doc_blocked",
            "anchor": _mk_frag("A5", "All production databases must be backed up daily.", doc_id="dev-5a", action="backed up", action_lemma="backup"),
            "frag": _mk_frag("F5", "Backup logs must be retained for 90 days.", doc_id="dev-5b", action="retained", action_lemma="retain"),
            "gold_label": "unrelated", "gold_anchor_id": None,
        },
        # ---- TEST SPLIT (untouched during design/calibration) ----
        {
            "case_id": "SEM-TEST-01", "split": "test", "source_type": "partner-provided-provisional",
            "category": "known_6_type", "rel_group": "access_management_to_review",
            "anchor": _mk_frag("TA1", "Privileged access must be provisioned only with manager approval.", doc_id="partner-doc1", action="provisioned", action_lemma="provision", obj="privileged access"),
            "frag": _mk_frag("TF1", "Privileged access reviews must be conducted every quarter.", doc_id="partner-doc1", sec="sec-2", action="conducted", action_lemma="conduct", obj="privileged access reviews"),
            "gold_label": "positive", "gold_anchor_id": "TA1",
        },
        {
            "case_id": "SEM-TEST-02", "split": "test", "source_type": "partner-provided-provisional",
            "category": "known_6_type", "rel_group": "vulnerability_to_remediation",
            "anchor": _mk_frag("TA2", "Vulnerability scans must be executed weekly on production hosts.", doc_id="partner-vm01", action="executed", action_lemma="execute", obj="vulnerability scans"),
            "frag": _mk_frag("TF2", "Critical vulnerabilities must be remediated within 7 days.", doc_id="partner-vm01", sec="sec-2", action="remediated", action_lemma="remediate", obj="critical vulnerabilities"),
            "gold_label": "positive", "gold_anchor_id": "TA2",
        },
        {
            "case_id": "SEM-TEST-03", "split": "test", "source_type": "partner-provided-provisional",
            "category": "known_6_type", "rel_group": "archival_to_retention",
            "anchor": _mk_frag("TA3", "Eligible transaction records must be archived monthly.", doc_id="partner-da01", action="archived", action_lemma="archive", obj="eligible transaction records"),
            "frag": _mk_frag("TF3", "Archived records must be retained for 7 years.", doc_id="partner-da01", sec="sec-2", action="retained", action_lemma="retain", obj="archived records"),
            "gold_label": "positive", "gold_anchor_id": "TA3",
        },
        {
            "case_id": "SEM-TEST-04", "split": "test", "source_type": "generated",
            "category": "unseen_type", "rel_group": "unseen_change_rollback",
            "anchor": _mk_frag("TA4", "Production change deployments must be documented in the change ticket.", doc_id="test-c4", action="documented", action_lemma="document", obj="production change deployments"),
            "frag": _mk_frag("TF4", "Production change rollback plans must be verified prior to release.", doc_id="test-c4", sec="sec-2", action="verified", action_lemma="verify", obj="production change rollback plans"),
            "gold_label": "positive", "gold_anchor_id": "TA4",
        },
        {
            "case_id": "SEM-TEST-05", "split": "test", "source_type": "generated",
            "category": "unseen_type", "rel_group": "unseen_incident_report",
            "anchor": _mk_frag("TA5", "Security incidents must be contained immediately by the response team.", doc_id="test-c5", action="contained", action_lemma="contain", obj="security incidents"),
            "frag": _mk_frag("TF5", "Post-incident assessment reports for security incidents must be submitted within 48 hours.", doc_id="test-c5", sec="sec-2", action="submitted", action_lemma="submit", obj="post-incident assessment reports"),
            "gold_label": "positive", "gold_anchor_id": "TA5",
        },
        {
            "case_id": "SEM-TEST-06", "split": "test", "source_type": "generated",
            "category": "unseen_type", "rel_group": "unseen_vendor_assessment",
            "anchor": _mk_frag("TA6", "Third-party vendor onboarding must be approved by Procurement.", doc_id="test-c6", action="approved", action_lemma="approve", obj="third-party vendor onboarding"),
            "frag": _mk_frag("TF6", "Vendor security due-diligence assessments must be retained for 5 years.", doc_id="test-c6", sec="sec-2", action="retained", action_lemma="retain", obj="vendor security due-diligence assessments"),
            "gold_label": "positive", "gold_anchor_id": "TA6",
        },
        {
            "case_id": "SEM-TEST-07", "split": "test", "source_type": "generated",
            "category": "topical_only", "rel_group": "topical_distractor",
            "anchor": _mk_frag("TA7", "Production databases must be backed up daily.", doc_id="test-c7", action="backed up", action_lemma="backup", obj="production databases"),
            "frag": _mk_frag("TF7", "Production databases must be monitored continuously.", doc_id="test-c7", sec="sec-2", action="monitored", action_lemma="monitor", obj="production databases"),
            "gold_label": "unrelated", "gold_anchor_id": None,
        },
        {
            "case_id": "SEM-TEST-08", "split": "test", "source_type": "generated",
            "category": "contradictory", "rel_group": "action_contradiction",
            "anchor": _mk_frag("TA8", "Production databases must be backed up daily.", doc_id="test-c8", action="backed up", action_lemma="backup", obj="production databases"),
            "frag": _mk_frag("TF8", "Production databases must be purged after 30 days.", doc_id="test-c8", sec="sec-2", action="purged", action_lemma="purge", obj="production databases"),
            "gold_label": "contradictory", "gold_anchor_id": None,
        },
        {
            "case_id": "SEM-TEST-09", "split": "test", "source_type": "generated",
            "category": "tier_mismatch", "rel_group": "guard_tier",
            "anchor": _mk_frag("TA9", "All production databases must be backed up daily.", doc_id="test-c9", action="backed up", action_lemma="backup"),
            "frag": _mk_frag("TF9", "Staging backup logs must be retained for 90 days.", doc_id="test-c9", sec="sec-2", action="retained", action_lemma="retain"),
            "gold_label": "unrelated", "gold_anchor_id": None,
        },
        {
            "case_id": "SEM-TEST-10", "split": "test", "source_type": "generated",
            "category": "modality_mismatch", "rel_group": "guard_modality",
            "anchor": _mk_frag("TA10", "All production databases must be backed up daily.", doc_id="test-c10", modality=ModalityType.MANDATORY, action="backed up", action_lemma="backup"),
            "frag": _mk_frag("TF10", "Backup logs should be retained for 90 days.", doc_id="test-c10", sec="sec-2", modality=ModalityType.RECOMMENDED, action="retained", action_lemma="retain"),
            "gold_label": "unrelated", "gold_anchor_id": None,
        },
        {
            "case_id": "SEM-TEST-11", "split": "test", "source_type": "generated",
            "category": "cross_document", "rel_group": "cross_doc_blocked",
            "anchor": _mk_frag("TA11", "All production databases must be backed up daily.", doc_id="test-c11a", action="backed up", action_lemma="backup"),
            "frag": _mk_frag("TF11", "Backup logs must be retained for 90 days.", doc_id="test-c11b", action="retained", action_lemma="retain"),
            "gold_label": "unrelated", "gold_anchor_id": None,
        },
        {
            "case_id": "SEM-TEST-12", "split": "test", "source_type": "generated",
            "category": "actor_mismatch", "rel_group": "guard_actor",
            "anchor": _mk_frag("TA12", "All production databases must be backed up daily.", doc_id="test-c12", actor="DBA Team", action="backed up", action_lemma="backup"),
            "frag": _mk_frag("TF12", "Backup logs must be retained for 90 days.", doc_id="test-c12", sec="sec-2", actor="Facilities Team", action="retained", action_lemma="retain"),
            "gold_label": "unrelated", "gold_anchor_id": None,
        },
    ]
    return cases


def _run_variant(cases: List[Dict[str, Any]], variant: str) -> Dict[str, Any]:
    tp = fp = fn = tn = unresolved = 0
    by_cat: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0})
    errors: List[Dict[str, str]] = []

    for c in cases:
        anchor = c["anchor"]
        frag = c["frag"]
        is_pos = c["gold_label"] == "positive"
        pred_anchor: Optional[str] = None

        if variant == "similarity_only":
            vec = TfidfVectorizer(stop_words="english")
            mat = vec.fit_transform([anchor.text, frag.text])
            sim = float(cosine_similarity(mat[0:1], mat[1:2])[0][0])
            if sim >= 0.15:
                pred_anchor = anchor.fragment_id
        else:
            if variant == "no_semantic":
                assoc = CrossContextAssociator(enable_semantic_evidence=False)
            elif variant == "six_type_only":
                assoc = CrossContextAssociator(enable_semantic_evidence=True, enable_general_semantic=False)
            else:
                assoc = CrossContextAssociator(enable_semantic_evidence=True, enable_general_semantic=True)
            _, _, rels, _ = assoc.associate_detailed([anchor, frag], None)
            sem = [r for r in rels if r.evidence_type == "SEMANTIC_RELATIONSHIP"]
            if sem:
                pred_anchor = sem[0].target_fragment_id

        by_cat[c["category"]]["total"] += 1
        if pred_anchor is None:
            unresolved += 1

        if is_pos and pred_anchor == c["gold_anchor_id"]:
            tp += 1
            by_cat[c["category"]]["correct"] += 1
        elif is_pos and pred_anchor != c["gold_anchor_id"]:
            fn += 1
            errors.append({"case_id": c["case_id"], "type": "missed_positive", "category": c["category"], "text": frag.text})
        elif not is_pos and pred_anchor is not None:
            fp += 1
            errors.append({"case_id": c["case_id"], "type": "false_association", "category": c["category"], "text": frag.text})
        else:
            tn += 1
            by_cat[c["category"]]["correct"] += 1

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    neg_total = fp + tn
    far = fp / neg_total if neg_total > 0 else 0.0
    unres_rate = unresolved / len(cases) if cases else 0.0

    return {
        "total": len(cases),
        "correct_associations": tp,
        "incorrect_associations": fp,
        "missed_associations": fn,
        "true_negatives": tn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "false_association_rate": round(far, 4),
        "unresolved_rate": round(unres_rate, 4),
        "by_category": {k: dict(v) for k, v in by_cat.items()},
        "errors": errors,
    }


def main() -> None:
    all_cases = build_semantic_ground_truth()
    dev_cases = [c for c in all_cases if c["split"] == "dev"]
    test_cases = [c for c in all_cases if c["split"] == "test"]

    results = {
        "dataset": {
            "total": len(all_cases),
            "dev_count": len(dev_cases),
            "test_count": len(test_cases),
            "partner_derived_count": sum(1 for c in all_cases if "partner" in c["source_type"]),
            "generated_count": sum(1 for c in all_cases if c["source_type"] == "generated"),
        },
        "test_variants": {
            v: _run_variant(test_cases, v)
            for v in ("no_semantic", "six_type_only", "hybrid_improved", "similarity_only")
        },
    }
    out_p = ROOT / "results" / "semantic_association_eval.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
