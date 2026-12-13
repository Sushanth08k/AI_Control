"""Strict, source-anchored diagnostics for single-policy development cases."""
from collections import Counter
from pathlib import Path
import re

import networkx as nx

from src.graph_evaluation import load_external_evaluation_dataset
from src.models import ControlRequirement

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "datasets/dev/extraction_baseline/manifest.json"


def norm(value):
    return " ".join(str(getattr(value, "value", value) or "").casefold().split()).rstrip(".")


def contains(text, phrase):
    return bool(re.search(r"(?<!\w)" + re.escape(norm(phrase)) + r"(?!\w)", norm(text)))


def score(case, result):
    """Match unique anchor phrases once, without using the field scores to select winners."""
    path, = map(Path, case.document_paths)
    raw = path.read_text(encoding="utf8")
    gold = case.expected_requirements
    predictions = result.requirements
    graph = nx.Graph()
    for i, rule in enumerate(gold):
        if not rule.anchor_substring or not all(
            contains(raw, text) for text in [rule.anchor_substring, *rule.expected_source_substrings]
        ):
            raise ValueError(f"Missing source anchor or quote for {rule.expected_id}")
        for j, req in enumerate(predictions):
            if req.document_names != [path.name]:
                continue
            primary = contains(req.original_requirement_text, rule.anchor_substring)
            rendered = contains(req.requirement_text, rule.anchor_substring)
            if primary or rendered:
                # Break equal phrase matches by output order, never by expected fields.
                scale = (len(predictions) + 1) ** 2
                graph.add_edge(("gold", i), ("pred", j), weight=scale * (2 * primary + rendered) + j)
    matches = nx.max_weight_matching(graph, maxcardinality=True)
    links = {a: b for u, v in matches for a, b in ((u, v), (v, u))}
    stats = Counter(expected=len(gold), produced=len(predictions), matched=len(matches))
    errors = []
    for node, degree in graph.degree:
        if degree > 1:
            kind, idx = node
            if kind == "gold":
                errors.append(f"{gold[idx].expected_id} has {degree} candidate outputs (possible split or duplicate)")
            else:
                errors.append(f"{predictions[idx].requirement_id} matches {degree} anchors (possible merge)")
    for j, req in enumerate(predictions):
        if ("pred", j) not in links:
            errors.append(f"Extra {req.requirement_id} / {req.requirement_text}")
    for i, rule in enumerate(gold):
        match = links.get(("gold", i))
        req = predictions[match[1]] if match else None
        label = rule.expected_id
        if req is None:
            errors.append(f"Missed {label} / {rule.anchor_substring}")
        else:
            label += " / " + req.requirement_id
        failures = []
        for key, expected in rule.expected_attributes.items():
            if key not in ControlRequirement.model_fields:
                raise ValueError(f"Unknown field {key}")
            actual = getattr(req, key, None)
            ok = req is not None and norm(actual) == norm(expected)
            stats["total:" + key] += 1
            stats["correct:" + key] += int(ok)
            if not ok:
                failures.append(f"{key} expected {expected or '[empty]'}, got {actual or '[empty]'}")
        for quote in rule.expected_source_substrings:
            stats["quotes"] += 1
            if req and any(s.document_name == path.name and contains(s.text, quote)
                           for s in req.source_fragments):
                stats["found"] += 1
            else:
                failures.append(f"missing source / {quote}")
        for cell in rule.expected_provenance:
            stats["cells"] += 1
            refs = req.attribute_provenance.get(cell["attribute"], []) if req else []
            if any(all(getattr(ref, k) == v for k, v in cell.items() if k != "attribute")
                   for ref in refs):
                stats["located"] += 1
            else:
                failures.append(f"missing cell / {cell['column_header']} row {cell['row_index']}")
        if req and not failures:
            stats["complete"] += 1
        elif req:
            errors.extend(f"{label} / {failure}" for failure in failures)
    return stats, errors


def report(results):
    total = Counter()
    rows = []
    details = []
    for case, result in results:
        stats, errors = score(case, result)
        total.update(stats)
        rows.append(f"| {case.case_id} | " + " | ".join(str(stats[k]) for k in
                    ("expected", "produced", "matched", "complete")) + " |")
        if errors:
            details.extend(["", "### " + case.case_id, "", *["- " + e for e in errors]])
    def ratio(a, b):
        return f"{a}/{b} ({a/b:.1%})" if b else "N/A"
    hits, gold, count = total["matched"], total["expected"], total["produced"]
    lines = [
        "# Requirement extraction baseline", "",
        "Development cases with provisional, assistant-authored labels. No independent human adjudication.",
        "These results measure this fixture set only. A match identifies a source anchor. "
        "Complete means every annotated field, source phrase and cell passed for that anchor.", "",
        "| Policy | Expected | Produced | Matched | Complete |", "|---|---:|---:|---:|---:|", *rows, "",
        f"- Anchor precision {ratio(hits, count)}",
        f"- Anchor recall {ratio(hits, gold)}",
        f"- Anchor F1 {ratio(2*hits, gold+count)}",
        f"- Complete on annotated checks {ratio(total['complete'], gold)}",
        f"- Required source phrases recovered {ratio(total['found'], total['quotes'])}",
        f"- Required table cells located {ratio(total['located'], total['cells'])}", "",
        "## Exact field checks", "", "| Field | Correct / annotated |", "|---|---:|",
    ]
    for key in sorted(k[6:] for k in total if k.startswith("total:")):
        lines.append(f"| {key} | {ratio(total['correct:'+key], total['total:'+key])} |")
    lines += ["", "## Review queue", *details, "",
              "Reproduce with `python -m bench.extraction_baseline`. See "
              "[scoring notes](../datasets/dev/extraction_baseline/README.md)."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    from src.pipeline import ControlExtractionPipeline

    pipeline = ControlExtractionPipeline()
    _, cases = load_external_evaluation_dataset(MANIFEST, split="dev")
    output = report((case, pipeline.run_files(case.document_paths)) for case in cases)
    (ROOT / "docs/extraction_baseline.md").write_text(output, encoding="utf8")
    print(output)
