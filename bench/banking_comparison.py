"""Compare two isolated extractions with the same source-based banking labels."""
import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path
from collections import Counter
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1] / "output/banking_controls"


def norm(value):
    return " ".join((value or "").casefold().split()).rstrip(".")


def candidates(label, rules):
    for rule in rules:
        primary = rule["source_fragments"][0]
        if primary["document_name"] != label["file"] or primary["page"] != label["page"]:
            continue
        quote, source = norm(label["quote"]), norm(primary["text"])
        if not source or not (source in quote or quote in source):
            continue
        target = norm(label["target"])
        if target and not re.search(r"(?<!\w)" + re.escape(target) + r"(?!\w)", norm(rule["requirement_text"])):
            continue
        yield rule


def evaluate(labels, result):
    rules = result["requirements"]
    ids = {q["requirement_id"]: q["document_ids"][0] for q in rules}
    fragments = {f["fragment_id"]: f["document_id"] for f in result["fragments"]}
    for rule in rules:
        doc, = rule["document_ids"]
        refs = rule["source_fragments"] + [s for group in rule["attribute_provenance"].values() for s in group]
        assert all(s["document_id"] == doc == fragments[s["fragment_id"]] for s in refs)
    for edge in result["dependencies"]:
        assert ids[edge["source_requirement_id"]] == ids[edge["target_requirement_id"]]
    for edge in result["fragment_relationships"]:
        if edge["target_fragment_id"]:
            assert fragments[edge["source_fragment_id"]] == fragments[edge["target_fragment_id"]]

    counts = Counter(outputs=len(rules), flagged=sum(q["review_required"] for q in rules),
                     unresolved=len(result["unresolved_fragments"]))
    wording = Counter((q["document_ids"][0], norm(q["requirement_text"])) for q in rules)
    counts["repeated"] = sum(n > 1 for n in wording.values())
    counts.update("edge_" + edge["relationship_type"] for edge in result["dependencies"])
    details = {}
    for label in labels:
        matched = list(candidates(label, rules))
        counts["source"] += bool(matched)
        counts["multiple"] += len(matched) > 1
        missing = []
        for action in label["actions"].split("+"):
            modal = {"!": "must_not", "?": "may"}.get(action[0], "must")
            variants = action.lstrip("!?").split("/")
            counts["actions"] += 1
            if any(q["modality"] == modal and all(v in norm(q["action_lemma"]).split() for v in variants)
                   for q in matched):
                counts["action_hits"] += 1
            else:
                missing.append(action)
        fields = label["fields"]
        def exact(rule):
            return all(norm(rule[k]) == norm(v) for k, v in fields.items())
        if fields:
            counts["checks"] += 1
            counts["exact"] += len(matched) == 1 and exact(matched[0])
        if label["target"]:
            counts["original"] += len(matched) == 1 and exact(matched[0])
        for key, value in fields.items():
            counts["fields"] += 1
            counts["correct"] += len(matched) == 1 and norm(matched[0][key]) == norm(value)
        status = "no anchor" if not matched else "multiple" if len(matched) > 1 else "matched"
        if missing:
            status += ", inspect " + ", ".join(missing)
        if fields and matched and not any(map(exact, matched)):
            status += ", fields differ"
        details[label["id"]] = status + " " + ", ".join(q["requirement_id"] for q in matched)
    return counts, details


def extract_archive(archive, hashes):
    from src.pipeline import ControlExtractionPipeline

    with ZipFile(archive) as source:
        items = []
        for name, digest in hashes.items():
            data = source.read(name)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"{name} differs from the annotated PDF")
            items.append((data, name))
    return ControlExtractionPipeline().run_bytes_batch(items).model_dump(mode="json")


def write_review(labels, result):
    """Keep the short review and the requirement list aligned with the JSON IDs."""
    lines = ["# Banking policies | selected checks", "",
             "[All 225 annotations and results](comparison.md) · [Source labels](annotations.json) · "
             "[Selected fields](comparison.csv) · [Full extraction](extraction.json) · "
             "[Requirements](requirements.md)", "",
             "The original 26 provisional checks use the same matching rules as the larger comparison. "
             "Each requires one candidate with the target in its rendered wording, the correct primary "
             "source and matching annotated fields. This is a development sample, not an accuracy estimate.", "",
             "| Document | Fragments | Candidates | Flagged | Matching checks |",
             "|---|---:|---:|---:|---:|"]
    details = []
    full = ["# Extracted requirement candidates", "", "[Review](review.md)", ""]
    rows = []

    def row(*values):
        return "| " + " | ".join(" ".join(str(x).split()).replace("|", "\\|") if x is not None else "-"
                                 for x in values) + " |"

    for doc in result["document_results"]:
        name, key = doc["document_name"], doc["document_id"]
        local = [q for q in result["requirements"] if q["document_ids"] == [key]]
        tests = [label for label in labels if label["file"] == name and label["target"]]
        details.extend(["## " + key, "", name, ""])
        full.extend(["## " + key, "", "| ID | Page | Wording | Actor | Action | Scope | Timing | Review reasons |",
                     "|---|---|---|---|---|---|---|---|"])
        for q in local:
            timing = " / ".join(q[k] for k in ("normalized_frequency", "normalized_deadline",
                                               "normalized_retention_period") if q[k])
            full.append(row(q["requirement_id"], q["source_fragments"][0]["page"], q["requirement_text"],
                            q["actor"], q["action"], q["scope"], timing, ", ".join(q["review_reasons"])))
        full.append("")
        passed = 0
        for check in tests:
            found = list(candidates(check, local))
            fields = check["fields"]
            if not found:
                status = "No source match"
            elif len(found) > 1:
                status = "Multiple candidates"
            elif all(norm(found[0][k]) == norm(v) for k, v in fields.items()):
                status = "Match"
                passed += 1
            else:
                status = "Field difference"
            details.extend([f"### Page {check['page']} · {check['target']} · {status}", "",
                            "> " + check["quote"], "", "| Field | Expected | Extracted |", "|---|---|---|"])
            for field, expected in fields.items():
                actual = " / ".join(q["requirement_id"] + " " + (q[field] or "[empty]") for q in found)
                details.append(row(field, expected, actual))
                rows.append([key, check["page"], check["target"], status, field, expected, actual, check["quote"]])
            details.append("")
        lines.append(row(key, doc["num_fragments"], len(local), sum(q["review_required"] for q in local),
                         f"{passed} / {len(tests)}"))
    (ROOT / "review.md").write_text("\n".join(lines + [""] + details), encoding="utf8")
    (ROOT / "requirements.md").write_text("\n".join(full), encoding="utf8")
    with (ROOT / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Document", "Page", "Target", "Status", "Field", "Expected", "Extracted", "Source"])
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Re-extract the annotated PDFs before comparing")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "labels.json").read_text(encoding="utf8"))
    labels = manifest["clauses"]
    runs = []
    for folder in [ROOT / "before", ROOT / "before_coordination", ROOT / "before_actions", ROOT]:
        file = folder / "extraction.json"
        if args.archive and folder == ROOT:
            result = extract_archive(args.archive, manifest["sha256"])
            runs.append(evaluate(labels, result))
            file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
        else:
            result = json.loads(file.read_text(encoding="utf8"))
            runs.append(evaluate(labels, result))
    a, prior, prev, b = [r[0] for r in runs]
    lines = ["# Ten banking policies | extraction comparison", "",
             "Provisional development labels. The same ten PDFs were used to design and test the changes. "
             "Counts are diagnostic and do not measure accuracy on unseen documents.", "",
             "| Measure | Original | Before coordination | Before action changes | Current |", "|---|---:|---:|---:|---:|"]
    for title, key, divisor in [
        ("Output requirements", "outputs", None), ("Review flags", "flagged", None),
        ("Repeated wording groups within one document", "repeated", None),
        ("Unresolved fragments", "unresolved", None), ("Source and target found", "source", len(labels)),
        ("Multiple candidates", "multiple", None), ("Action and modality hits", "action_hits", a["actions"]),
        ("Selected field matches", "correct", a["fields"]), ("Unique match with all selected fields", "exact", a["checks"]),
        ("Original targeted checks with scope in rendered text", "original", 26),
        ("Prerequisite links", "edge_PREREQUISITE_OF", None),
        ("Exception links", "edge_EXCEPTION_TO", None),
        ("Conflict links", "edge_CONFLICTS_WITH", None),
        ("Related links", "edge_RELATED_TO", None)]:
        suffix = f" / {divisor}" if divisor else ""
        lines.append(f"| {title} | {a[key]}{suffix} | {prior[key]}{suffix} | {prev[key]}{suffix} | {b[key]}{suffix} |")
    lines += ["", "## Reading the annotations", "",
              "Link counts measure graph size, not correctness. A rule can carry its own exception without an edge to another rule.", "",
              "Repeated wording groups count distinct rendered sentences that appear more than once in a file, "
              "ignoring case, whitespace and terminal periods. They do not detect paraphrases. "
              "Multiple candidates count annotations with more than one linked requirement. "
              "For example, employees and contractors can have separate reporting duties under one sentence.", "",
              "Sections 1 and 2 supply purpose and scope. Sections 3 through 9 are labeled by source sentence, "
              "with separate entries for distinct schedules. An entry can contain several actions. "
              "The + symbol joins duties, / preserves alternatives, ! means prohibited and ? means permitted. "
              "Unmarked actions are mandatory. Only listed fields are checked.", "",
              "Each candidate must cite the same file and page in its primary fragment. The quote and source must "
              "contain one another in either direction. Where specified, the target must occur in the rendered wording. "
              "This last check differs from the earlier source-only report. A candidate can support multiple labels. "
              "Action checks look for the annotated lemma and modality, with all alternatives on the same candidate. "
              "Field checks require a unique candidate and equality ignoring case, spacing and final periods. "
              "A miss can be a wording difference. Multiple candidates can represent valid coordinated actions.", "",
              "Both runs passed document identity checks for source references, field provenance, fragment links "
              "and requirement dependencies. Run `python -m bench.banking_comparison` to compare saved results. "
              "Use `--archive path/to/policies.zip` to rerun the extractor on the original PDFs after hash verification.", "",
              "[Spreadsheet with all labels](all_checks.csv) · [Requirement details](requirements.md)", "",
              "[Labels](labels.json) · [Original output](before/extraction.json) · "
              "[Before coordination](before_coordination/extraction.json) · [Before action changes](before_actions/extraction.json) / [Updated output](extraction.json)", ""]
    previous = None
    for label in labels:
        if previous != label["file"]:
            previous = label["file"]
            lines += ["## " + previous, "", "| ID / page / section | Source | Expected | Before action changes | Current |",
                      "|---|---|---|---|---|"]
        key = label["id"]
        expected = [label["actions"], label["target"]] + [f"{k} = {v}" for k, v in label["fields"].items()]
        lines.append(f"| {key} / {label['page']} / {label['section']} | {label['quote']} | "
                     + " · ".join(filter(None, expected)) + f" | {runs[2][1][key]} | {runs[3][1][key]} |")
    (ROOT / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    with io.StringIO(newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ID", "PDF", "Page", "Section", "Source", "Target", "Actions", "Expected fields",
                         "Original", "Before coordination", "Before actions", "After", "Current field values"])
        for label in labels:
            actual = {q["requirement_id"]: {k: q[k] for k in label["fields"]}
                      for q in candidates(label, result["requirements"])}
            writer.writerow([label[k] for k in ("id", "file", "page", "section", "quote", "target", "actions")]
                            + [json.dumps(label["fields"])] + [run[1][label["id"]] for run in runs]
                            + [json.dumps(actual)])
        path = ROOT / "all_checks.csv"
        data = stream.getvalue().encode("utf-8-sig")
        if not path.exists() or path.read_bytes() != data:
            path.write_bytes(data)
    write_review(labels, result)
    print("\n".join(lines[:15]))


if __name__ == "__main__":
    main()
