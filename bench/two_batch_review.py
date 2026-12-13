"""Compare both policy batches against their saved pre-change extractions."""
import csv
import json

from bench.banking_comparison import ROOT, evaluate


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    new = ROOT.parent / "holdout"
    labels = load(ROOT / "labels.json")["clauses"]
    before, after = (evaluate(labels, load(ROOT / file)) for file in ("before_six.json", "extraction.json"))
    report = ["# Two banking batches", "", "## Original ten policies", "",
              "| Check | Before | Updated |", "|---|---:|---:|"]
    for key, title in [("source", "Source targets / 225"), ("action_hits", "Action and modality / 263"),
                       ("correct", "Field matches / 72"), ("repeated", "Repeated wording groups"),
                       ("unresolved", "Unresolved fragments"), ("flagged", "Review flags")]:
        report.append(f"| {title} | {before[0][key]} | {after[0][key]} |")
    report += ["", "## Additional ten policies", "",
               "[First run](review.md) · [Updated results](updated/review.md) · [Row comparison](changes.csv)", "",
               "| Check | Before | Updated |", "|---|---:|---:|"]
    batches = []
    for folder, filename in [(new, "first_run.json"), (new / "updated", "extraction.json")]:
        result = load(folder / filename)
        counts, _ = evaluate([], result)
        with (folder / "annotations.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        counts["sentences"] = sum(bool(x["ids"]) and x["actions"] != "-" for x in rows)
        counts["actions"] = sum(int(x["recovered"]) for x in rows)
        counts["roles"] = sum(any("role assignment" in reason for reason in q["review_reasons"])
                              for q in result["requirements"])
        batches.append((counts, rows))
    for key, title in [("sentences", "Duty sentences / 177"), ("actions", "Action checks / 244"),
                       ("outputs", "Reconstructed requirements"), ("repeated", "Repeated wording groups"),
                       ("unresolved", "Unresolved fragments"), ("flagged", "Review flags"),
                       ("roles", "Flags for inferred role assignments")]:
        report.append(f"| {title} | {batches[0][0][key]} | {batches[1][0][key]} |")
    with (new / "changes.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["File", "Section", "Source", "Expected", "Before", "After", "Remaining differences"])
        for a, b in zip(batches[0][1], batches[1][1], strict=True):
            assert all(a[k] == b[k] for k in ("file", "section", "quote", "actions"))
            writer.writerow([a["file"], a["section"], a["quote"], a["actions"],
                             a["extracted"], b["extracted"], b["missing"]])
    report += ["", "Both batches are now development data. The two scoring methods differ. "
               "The additional batch measures source coverage and predicate wording, including prohibition polarity. "
               "It does not independently validate actors, conditions, timing, or obligation boundaries. "
               "Repeated wording is a diagnostic and cannot establish semantic uniqueness.", ""]
    (new / "comparison.md").write_text("\n".join(report), encoding="utf8")


if __name__ == "__main__":
    main()
