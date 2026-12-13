"""Score selected source-based relationships and local qualifiers."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from bench.banking_comparison import ROOT, candidates, evaluate, norm

DATA = Path(__file__).resolve().parents[1] / "datasets/dev/relationships"


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


def score(result, dataset):
    evaluate([], result)  # Same document and fragment provenance checks as the banking run.
    rules = result["requirements"]
    labels = {c["id"]: c for c in read("labels.json")["clauses"]}
    edges = {(e["source_requirement_id"], e["relationship_type"], e["target_requirement_id"]): e
             for e in result["dependencies"]}
    with (DATA / f"{dataset}.csv").open(encoding="utf8", newline="") as f:
        checks = list(csv.DictReader(f))
    counts, passed, rows, misses = Counter(), Counter(), [], []
    for check in checks:
        def resolve(key):
            if dataset == "banking":
                return list(candidates(labels[key], rules))
            return [q for q in rules if q["source_fragments"][0]["document_name"] == check["file"]
                    and norm(key) in norm(q["source_fragments"][0]["text"])]

        source, kind, target = (check[k] for k in ("source", "kind", "target"))
        left = resolve(source)
        right = [] if kind == "LOCAL" else resolve(target)
        ids = lambda group: [q["requirement_id"] for q in group]
        negative = kind.startswith("NO_")
        relation = kind.removeprefix("NO_")
        category = "Negative controls" if negative else kind
        counts[category] += 1
        if not left or (kind != "LOCAL" and not right):
            status = "Missing anchor"
        elif not negative and (len(left) != 1 or len(right) > 1):
            status = "Ambiguous anchor"
        elif kind == "LOCAL":
            q = left[0]
            refs = q["attribute_provenance"].get("exception", [])
            ok = norm(target) in norm(q["exception"]) and any(
                norm(target) in norm(ref["text"]) for ref in refs)
            status = "Pass" if ok else "Missing qualifier or citation"
        else:
            pairs = {(a, b) for a in ids(left) for b in ids(right) if a != b}
            if relation == "CONFLICTS_WITH":
                pairs |= {(b, a) for a, b in pairs}
            found = any((a, relation, b) in edges for a, b in pairs)
            status = ("Collapsed anchors" if not pairs else "Pass" if found != negative
                      else "Unexpected link" if negative else "Missing link")
            if status == "Pass" and not negative:
                edge = next(edges[a, relation, b] for a, b in pairs if (a, relation, b) in edges)
                if edge.get("review_only"):
                    status = f"Review only ({edge['semantic_similarity']}) — {edge['applicability']}"
                    if edge.get("applicable_action"):
                        status += f" • Only {edge['applicable_action']} in {edge['applicable_requirement_id']}"
        passed[category] += status == "Pass"
        if status != "Pass" and dataset == "banking":
            for key in [source] + ([] if kind == "LOCAL" else [target]):
                if key not in misses:
                    misses.append(key)
        name = check.get("file", "")
        rows.append(f"| {name} {source} | {kind} | {target} | {', '.join(ids(left))} / "
                    f"{', '.join(ids(right))} | {status} |")
    return [", ".join(f"{k} {passed[k]}/{v}" for k, v in counts.items()), "",
            "| Source | Expected | Target or wording | Requirement IDs | Result |",
            "|---|---|---|---|---|", *rows, "",
            *(["### Source passages for review or missed checks", ""] if misses else []),
            *(f"- **{key}** ({labels[key]['file']}, page {labels[key]['page']}) "
              f"{labels[key]['target']} — {labels[key]['quote']}" for key in misses), ""]


def scope_checks(result):
    """Score action selection separately from approval to automate a link."""
    labels = {c["id"]: c for c in read("labels.json")["clauses"]}
    rows = ["## Action scope of conditional suggestions", "",
            "A match requires the directed pair, action, condition, both citations and review-only status. "
            "These checks do not approve automated application.", "",
            "| Source | Target | Expected action | Expected condition | Result |",
            "|---|---|---|---|---|"]
    with (DATA / "action_scope.csv").open(encoding="utf8", newline="") as stream:
        for check in csv.DictReader(stream):
            left, right = (list(candidates(labels[check[k]], result["requirements"]))
                           for k in ("source", "target"))
            valid = False
            if len(left) == len(right) == 1:
                a, b = left[0], right[0]
                owner = a if check["governed"] == check["source"] else b
                valid = any(
                    e["source_requirement_id"] == a["requirement_id"]
                    and e["target_requirement_id"] == b["requirement_id"]
                    and e["relationship_type"] == check["kind"]
                    and e.get("applicable_requirement_id") == owner["requirement_id"]
                    and e.get("applicable_action") == check["action"]
                    and norm(check["condition"]) in norm(e.get("applicability"))
                    and e.get("review_only") and e["review_required"]
                    and all(e.get(f"{side}_fragment_id") == rule["source_fragments"][0]["fragment_id"]
                            and rule["source_fragments"][0]["text"] in e["evidence"]
                            for side, rule in (("source", a), ("target", b)))
                    for e in result["dependencies"])
            rows.append(f"| {check['source']} | {check['target']} | {check['action']} | "
                        f"{check['condition']} | {'Match' if valid else 'Inspect'} |")
    return rows + [""]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Re-extract the synthetic policies")
    if parser.parse_args().refresh:
        from src.pipeline import ControlExtractionPipeline
        files = [(p.read_bytes(), p.name) for p in sorted(DATA.glob("*.txt"))]
        run = ControlExtractionPipeline().run_bytes_batch(files)
        (ROOT / "synthetic.json").write_text(run.model_dump_json(indent=2), encoding="utf8")
    report = ["# Relationship review", "",
              "These are selected development checks. Unlisted pairs are unscored. "
              "A generic RELATED_TO link does not satisfy a directed prerequisite or exception. "
              "LOCAL requires the qualifier in both the exception field and its cited source.", "",
              "Banking IDs refer to [source annotations](all_checks.csv). "
              "The backup hold applies to routine deletion only. The four severity links "
              "apply when remediation occurs. Mitigation alone does not trigger that wording. "
              "Review-only links show cosine similarity and are excluded from both pass counts "
              "and automated evaluation.", ""]
    report.extend(scope_checks(read("extraction.json")))
    if (ROOT / "pre_embeddings.json").exists():
        def related(file):
            return {(e["source_requirement_id"], e["target_requirement_id"])
                    for e in read(file)["dependencies"] if e["relationship_type"] == "RELATED_TO"}
        before = related("pre_embeddings.json")
        current = related("extraction.json")
        report.extend(["## Changes in general associations", "",
                       f"Compared with the [earlier run](pre_embeddings.json), {len(before - current)} "
                       f"directed RELATED_TO pairs disappeared and {len(current - before)} appeared. "
                       "The selected checks do not assess these changes. These associations do not "
                       "establish prerequisites or exceptions.", ""])
    for title, dataset, file in [
        ("Ten banking policies", "banking", "extraction.json"),
        ("Synthetic policies on first use", "synthetic", "synthetic_first_run.json"),
        ("Synthetic policies after development", "synthetic", "synthetic.json"),
    ]:
        report.extend([f"## [{title}]({file})", "", *score(read(file), dataset)])
    (ROOT / "relationships.md").write_text("\n".join(report), encoding="utf8")


if __name__ == "__main__":
    main()
