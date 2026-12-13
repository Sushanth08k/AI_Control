"""Score frozen source labels against the first run, without changing the extractor."""
import csv
import json
import re
from pathlib import Path

from bench.banking_comparison import evaluate

ROOT = Path(__file__).resolve().parents[1] / "output/holdout"


def words(text):
    return " ".join(re.findall(r"\w+", (text or "").casefold()))


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    folder = ROOT / "updated" if args.archive else ROOT
    labels = json.loads((ROOT / "labels.json").read_text(encoding="utf8"))["rows"]
    if args.archive:
        from bench.banking_comparison import extract_archive
        folder.mkdir(exist_ok=True)
        result = extract_archive(args.archive, json.loads((ROOT / "labels.json").read_text())["hashes"])
        (folder / "extraction.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    else:
        result = json.loads((ROOT / "first_run.json").read_text(encoding="utf8"))
    counts, _ = evaluate([], result)
    hits = [[] for _ in labels]
    unmatched = []
    for rule in result["requirements"]:
        ref = rule["source_fragments"][0]
        text = words(ref["text"])
        options = [i for i, row in enumerate(labels)
                   if row["file"] == ref["document_name"] and str(row["section"]) == str(ref["section"])
                   and (words(row["quote"]) == text or
                        (len(text.split()) >= 4 and f" {text} " in f" {words(row['quote'])} "))]
        if len(options) == 1:
            hits[options[0]].append(rule)
        else:
            unmatched.append(rule)

    details = []
    for row, rules in zip(labels, hits):
        actions = row["actions"].split("+") if row["actions"] != "-" else []
        seen = [(words(r["action_lemma"]), r["modality"]) for r in rules]
        missing = []
        for action in actions:
            target = action.lstrip("!").replace("backup", "back up")
            if not any(all(v in lemma.split() or (v == "back up" and lemma in ("backup", "back up"))
                               for v in target.split("/"))
                       and (modal == "must_not") == action.startswith("!")
                       for lemma, modal in seen):
                missing.append(action)
        details.append(dict(**row, ids=" ".join(r["requirement_id"] for r in rules),
                            extracted=" | ".join(f"{m} {v}" for v, m in seen),
                            missing="+".join(missing), expected=len(actions), recovered=len(actions)-len(missing)))
    with (folder / "annotations.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=details[0])
        writer.writeheader()
        writer.writerows(details)
    report = ["# Ten additional banking policies | first run", "",
              "[Annotations and predictions](annotations.csv) · [Frozen labels](labels.json) · [Full trace](first_run.json)", "",
              "Provisional labels prepared from the PDFs before inspecting predictions. The policies share a template. "
              "These checks measure source sentence detection and action wording, not complete requirement correctness.", "",
              "| Group | TP | FP | FN | Precision | Recall | F1 | Action hits |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]

    def summarize(title, group):
        tp = sum(bool(x["ids"]) and bool(x["expected"]) for x in group)
        fp = sum(bool(x["ids"]) and not x["expected"] for x in group)
        fn = sum(not x["ids"] and bool(x["expected"]) for x in group)
        p, r = tp / max(1, tp+fp), tp / max(1, tp+fn)
        f1 = 2*tp / max(1, 2*tp+fp+fn)
        report.append(f"| {title} | {tp} | {fp} | {fn} | {p:.1%} | {r:.1%} | {f1:.1%} | "
                      f"{sum(x['recovered'] for x in group)}/{sum(x['expected'] for x in group)} |")

    summarize("All labeled sentences", details)
    summarize("Policy-specific sections 3–8", [x for x in details if x["section"] <= 8])
    summarize("Shared roles and governance 9–10", [x for x in details if x["section"] >= 9])
    for name in sorted({x["file"] for x in details}):
        summarize(name.split("_")[0], [x for x in details if x["file"] == name])
    report += ["", f"Extracted {counts['outputs']} requirements. {counts['flagged']} flagged for review, "
               f"{counts['unresolved']} unresolved fragments and {counts['repeated']} repeated wording groups. "
               f"{len(unmatched)} outputs could not be mapped uniquely and are excluded from precision.", "",
               "The unit is one labeled sentence in sections 3–10. A primary citation must match the document and section "
               "and cover the sentence or a unique excerpt of at least four words. Multiple predictions count once. "
               "Evidence lists are negative examples. Section 9 role statements are labeled as duties. "
               "Action checks count + as separate predicates, / as alternatives that must both survive, and ! as prohibition. "
               "They check lemma wording and prohibition polarity, not complete modality, scope or timing.", "",
               "## Unmapped outputs", ""]
    report.extend(f"- {r['requirement_id']} {r['requirement_text']}" for r in unmatched)
    report += ["", "## Missing or differing predicates in sections 3–8", ""]
    report.extend(f"- **{x['file'].split('_')[0]} §{x['section']}** {x['quote']} — check \x60{x['missing']}\x60"
                  for x in details if x["section"] <= 8 and x["missing"])
    if args.archive:
        report[0] = "# Ten additional banking policies | after development"
        report[2] = "[Updated annotations](annotations.csv) · [Original labels](../labels.json) · [Updated trace](extraction.json)"
    (folder / "review.md").write_text("\n".join(report)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
