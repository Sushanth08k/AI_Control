from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from bench.generator import GeneratedBenchmarkCase


def export_annotation_sheet(
    cases: List[GeneratedBenchmarkCase],
    output_path: Path,
    sample_size: int = 30,
) -> Path:
    """Export stratified human annotation sheet without system outputs or fault metadata."""
    by_fault: Dict[str, List[GeneratedBenchmarkCase]] = defaultdict(list)
    for c in cases:
        by_fault[c.fault_type].append(c)

    selected: List[GeneratedBenchmarkCase] = []
    fault_keys = sorted(by_fault.keys())
    idx = 0
    while len(selected) < sample_size and fault_keys:
        added_any = False
        for fk in fault_keys:
            if idx < len(by_fault[fk]):
                selected.append(by_fault[fk][idx])
                added_any = True
                if len(selected) >= sample_size:
                    break
        if not added_any:
            break
        idx += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "case_id",
        "split",
        "control_family",
        "entity_id",
        "requirement_text",
        "evidence_excerpts",
        "annotator_verdict",
        "annotator_notes",
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for c in selected:
            excerpts = [
                {
                    "atom_id": a.atom_id,
                    "source": a.provenance.source_id,
                    "quote": a.provenance.quote,
                    "value": a.value,
                }
                for a in c.atoms
            ]
            writer.writerow(
                {
                    "case_id": c.case_id,
                    "split": c.split,
                    "control_family": c.control_family,
                    "entity_id": c.entity_id,
                    "requirement_text": c.requirement.requirement_text,
                    "evidence_excerpts": json.dumps(excerpts),
                    "annotator_verdict": "",
                    "annotator_notes": "",
                }
            )
    return output_path


def compute_cohens_kappa(labels_a: List[str], labels_b: List[str]) -> float:
    """Compute Cohen's kappa inter-annotator agreement."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Label lists must have equal length.")
    n = len(labels_a)
    if n == 0:
        return 0.0
    po = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    categories = sorted(set(labels_a) | set(labels_b))
    pe = 0.0
    for cat in categories:
        pa = sum(1 for a in labels_a if a == cat) / n
        pb = sum(1 for b in labels_b if b == cat) / n
        pe += pa * pb
    if pe >= 1.0:
        return 1.0 if po >= 1.0 else 0.0
    return round((po - pe) / (1.0 - pe), 4)
