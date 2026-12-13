from __future__ import annotations

import math
import re
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from bench.doc_gen.generator import (
    GoldDependency,
    GoldFragmentLink,
    GoldRequirement,
)
from src.models import ControlRequirement, RequirementDependency

TOKEN_RE = re.compile(r"[a-z0-9]+")


def _stem(tok: str) -> str:
    for suf in ("ations", "ation", "ments", "ment", "ings", "ing", "ied", "ed", "es", "s"):
        if len(tok) > len(suf) + 3 and tok.endswith(suf):
            return tok[:-len(suf)]
    return tok


def _tokens(s: Optional[str]) -> set[str]:
    if not s:
        return set()
    return {_stem(t) for t in TOKEN_RE.findall(s.lower())}


def strict_match(pred: Optional[str], gold: Optional[str]) -> bool:
    p = " ".join((pred or "").lower().split())
    g = " ".join((gold or "").lower().split())
    return bool(p and g and p == g)


def soft_match(pred: Optional[str], gold: Optional[str], threshold: float = 0.50) -> bool:
    tp = _tokens(pred)
    tg = _tokens(gold)
    if not tp or not tg:
        return False
    inter = len(tp & tg)
    union = len(tp | tg)
    return (inter / union) >= threshold or (inter / len(tg)) >= threshold


def _pair_requirements(
    preds: Sequence[ControlRequirement],
    golds: Sequence[GoldRequirement],
) -> List[Tuple[Optional[ControlRequirement], Optional[GoldRequirement]]]:
    """Greedy maximum-overlap bipartite pairing between predicted and gold requirements."""
    used_p: set[int] = set()
    used_g: set[int] = set()
    scored: List[Tuple[float, int, int]] = []
    for pi, p in enumerate(preds):
        pt = _tokens(f"{p.actor} {p.action} {p.object} {p.scope} {p.requirement_text}")
        for gi, g in enumerate(golds):
            gt = _tokens(f"{g.actor} {g.action} {g.object} {g.scope} {g.exact_quote}")
            if not pt or not gt:
                continue
            jacc = len(pt & gt) / len(pt | gt)
            if jacc > 0.15:
                scored.append((jacc, pi, gi))
    scored.sort(reverse=True)
    pairs: List[Tuple[Optional[ControlRequirement], Optional[GoldRequirement]]] = []
    for _, pi, gi in scored:
        if pi not in used_p and gi not in used_g:
            used_p.add(pi)
            used_g.add(gi)
            pairs.append((preds[pi], golds[gi]))
    for pi, p in enumerate(preds):
        if pi not in used_p:
            pairs.append((p, None))
    for gi, g in enumerate(golds):
        if gi not in used_g:
            pairs.append((None, g))
    return pairs


def compute_ma_extraction_metrics(
    preds: Sequence[ControlRequirement],
    golds: Sequence[GoldRequirement],
    raw_doc_texts: Sequence[str],
) -> Dict[str, Any]:
    """Compute M-A: per-field strict/soft P/R/F1, requirement-level F1, and exact-quote anchoring."""
    fields = ("actor", "modality", "action", "object", "scope", "frequency", "deadline", "condition", "exception", "approval_requirement")
    pairs = _pair_requirements(preds, golds)
    joined_corpus = "\n".join(raw_doc_texts).lower()

    per_field: Dict[str, Dict[str, float]] = {}
    for fld in fields:
        tp_s = tp_soft = fp = fn = 0
        for p, g in pairs:
            pv = getattr(p, fld, None) if p is not None else None
            if fld == "modality" and pv is not None:
                pv = pv.value if hasattr(pv, "value") else str(pv)
            gv = getattr(g, fld, None) if g is not None else None
            if pv and gv:
                if strict_match(str(pv), str(gv)):
                    tp_s += 1
                    tp_soft += 1
                elif soft_match(str(pv), str(gv)):
                    tp_soft += 1
                else:
                    fp += 1
                    fn += 1
            elif pv and not gv:
                fp += 1
            elif gv and not pv:
                fn += 1

        def _prf(tp: int) -> Tuple[float, float, float]:
            pr = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rc = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0
            return round(pr, 4), round(rc, 4), round(f1, 4)

        sp, sr, sf1 = _prf(tp_s)
        fp_s, fr_s, ff1 = _prf(tp_soft)
        per_field[fld] = {
            "strict_p": sp, "strict_r": sr, "strict_f1": sf1,
            "soft_p": fp_s, "soft_r": fr_s, "soft_f1": ff1,
        }

    # Requirement-level F1 (all non-empty gold key fields match softly)
    req_tp = 0
    for p, g in pairs:
        if p is None or g is None:
            continue
        ok = True
        for kf in ("actor", "modality", "action", "object", "scope"):
            gv = getattr(g, kf, None)
            if gv:
                pv = getattr(p, kf, None)
                if kf == "modality" and pv is not None:
                    pv = pv.value if hasattr(pv, "value") else str(pv)
                if not soft_match(str(pv or ""), str(gv)):
                    ok = False
                    break
        if ok:
            req_tp += 1

    req_p = req_tp / len(preds) if preds else 0.0
    req_r = req_tp / len(golds) if golds else 0.0
    req_f1 = (2 * req_p * req_r / (req_p + req_r)) if (req_p + req_r) > 0 else 0.0

    # Exact-quote anchoring rate
    anchored = 0
    for p in preds:
        quote = (p.original_requirement_text or p.requirement_text or "").strip().lower()
        if quote and (quote[:40] in joined_corpus or any(w in joined_corpus for w in [quote])):
            anchored += 1
    anchor_rate = anchored / len(preds) if preds else 0.0

    return {
        "requirement_p": round(req_p, 4),
        "requirement_r": round(req_r, 4),
        "requirement_f1": round(req_f1, 4),
        "exact_quote_anchoring_rate": round(anchor_rate, 4),
        "per_field": per_field,
    }


def compute_mb_association_metrics(
    pred_links: Sequence[Tuple[str, Optional[str], str]],  # (frag_text, pred_req_id, category)
    gold_links: Sequence[GoldFragmentLink],
) -> Dict[str, Any]:
    """Compute M-B: fragment-to-anchor accuracy, false attachment, unresolved-correctly."""
    gold_by_txt = {g.fragment_text.strip().lower(): g for g in gold_links}
    correct = wrong = unresolved = true_anchorless = correct_anchorless = 0
    by_cat: Dict[str, Dict[str, int]] = {}

    for txt, pred_id, cat in pred_links:
        g = gold_by_txt.get(txt.strip().lower())
        if g is None:
            continue
        c_stat = by_cat.setdefault(g.category, {"total": 0, "correct": 0})
        c_stat["total"] += 1
        if g.target_req_id is None:
            true_anchorless += 1
            if pred_id is None:
                correct_anchorless += 1
                correct += 1
                c_stat["correct"] += 1
            else:
                wrong += 1
        else:
            if pred_id is None:
                unresolved += 1
            elif pred_id == g.target_req_id:
                correct += 1
                c_stat["correct"] += 1
            else:
                wrong += 1

    total = max(len(gold_links), 1)
    cat_acc = {k: round(v["correct"] / max(v["total"], 1), 4) for k, v in by_cat.items()}
    return {
        "association_accuracy": round(correct / total, 4),
        "false_attachment_rate": round(wrong / total, 4),
        "unresolved_rate": round(unresolved / total, 4),
        "unresolved_correctly_rate": round(correct_anchorless / max(true_anchorless, 1), 4),
        "by_category": cat_acc,
    }


def compute_md_graph_metrics(
    pred_deps: Sequence[RequirementDependency],
    gold_deps: Sequence[GoldDependency],
    req_id_map: Dict[str, str],  # pred_req_id -> gold_req_id
) -> Dict[str, Any]:
    """Compute M-D: dependency edge P/R/F1, spurious-edge rate, provenance completeness."""
    gold_set = {(g.source_req_id, g.target_req_id, g.relation) for g in gold_deps}
    pred_mapped: List[Tuple[str, str, str]] = []
    unmapped_spurious = 0
    prov_ok = 0
    for d in pred_deps:
        sg = req_id_map.get(d.source_requirement_id)
        tg = req_id_map.get(d.target_requirement_id)
        rel = d.relationship_type.value if hasattr(d.relationship_type, "value") else str(d.relationship_type)
        if sg and tg:
            pred_mapped.append((sg, tg, rel))
        else:
            unmapped_spurious += 1
        if getattr(d, "explanation", None) or getattr(d, "rationale", None):
            prov_ok += 1

    pred_set = set(pred_mapped)
    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set) + unmapped_spurious
    fn = len(gold_set - pred_set)
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    spurious_rate = fp / max(len(pred_deps), 1) if pred_deps else 0.0
    redundant = max(0, len(pred_mapped) - len(pred_set)) / max(len(pred_mapped), 1)
    return {
        "edge_precision": round(p, 4),
        "edge_recall": round(r, 4),
        "edge_f1": round(f1, 4),
        "spurious_edge_rate": round(spurious_rate, 4),
        "redundant_edge_rate": round(redundant, 4),
        "provenance_completeness": round(prov_ok / max(len(pred_deps), 1), 4) if pred_deps else 1.0,
    }


def compute_me_confidence_metrics(
    confidences: Sequence[float],
    correctness: Sequence[int],  # 1 if requirement correct, 0 if erroneous
    review_flags: Sequence[bool],
) -> Dict[str, Any]:
    """Compute M-E: 10-bin ECE, AUROC for detecting errors, and review-queue curve."""
    n = len(confidences)
    if n == 0:
        return {"ece": 0.0, "auroc": 0.5, "review_capture_at_40pct": 0.0, "review_flag_precision": 0.0, "reliability_bins": []}

    # 10-bin ECE
    bins = []
    ece = 0.0
    for b in range(10):
        lo, hi = b / 10.0, (b + 1) / 10.0
        idxs = [i for i, c in enumerate(confidences) if (lo <= c < hi or (b == 9 and c == 1.0))]
        if idxs:
            avg_c = sum(confidences[i] for i in idxs) / len(idxs)
            avg_acc = sum(correctness[i] for i in idxs) / len(idxs)
            ece += (len(idxs) / n) * abs(avg_acc - avg_c)
            bins.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": len(idxs), "avg_conf": round(avg_c, 4), "avg_acc": round(avg_acc, 4)})

    # AUROC for detecting errors (lower confidence = higher error score)
    err_scores = [(1.0 - c, 1 - y) for c, y in zip(confidences, correctness)]
    pos = [s for s, e in err_scores if e == 1]
    neg = [s for s, e in err_scores if e == 0]
    if pos and neg:
        wins = sum((1.0 if p > ng else (0.5 if p == ng else 0.0)) for p in pos for ng in neg)
        auroc = wins / (len(pos) * len(neg))
    else:
        auroc = 0.5

    # Review-queue curve: sort ascending by confidence (review_required first)
    ordered = sorted(zip(review_flags, confidences, correctness), key=lambda x: (not x[0], x[1]))
    total_err = sum(1 - y for y in correctness)
    curve = []
    for k_pct in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
        k = max(1, int(round(k_pct * n)))
        captured = sum(1 - x[2] for x in ordered[:k])
        curve.append({"review_frac": k_pct, "error_capture": round(captured / max(total_err, 1), 4)})

    flagged = [(rf, y) for rf, y in zip(review_flags, correctness) if rf]
    rev_prec = sum(1 - y for _, y in flagged) / len(flagged) if flagged else 0.0
    cap_40 = next((pt["error_capture"] for pt in curve if pt["review_frac"] == 0.4), 0.0)

    return {
        "ece": round(ece, 4),
        "auroc": round(auroc, 4),
        "review_capture_at_40pct": cap_40,
        "review_flag_precision": round(rev_prec, 4),
        "reliability_bins": bins,
        "review_curve": curve,
    }


def library_bootstrap_ci(
    unit_scores: Sequence[float],
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Resample by library/control document (not item) for 95% bootstrap CI."""
    n = len(unit_scores)
    if n == 0:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = [unit_scores[rng.randrange(n)] for _ in range(n)]
        means.append(sum(s) / n)
    means.sort()
    return round(sum(unit_scores) / n, 4), round(means[int(0.025 * n_boot)], 4), round(means[int(0.975 * n_boot)], 4)
