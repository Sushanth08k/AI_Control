"""Compare saved control sections without replacing original batch scores."""
import csv
import json
from pathlib import Path

import networkx as nx

from bench.first20_metrics import contains, norm


def controls(row):
    return str(row["section"]) in {"3", "4", "5", "6", "7", "8"}


def score(labels, result):
    rules = [q for q in result["requirements"] if controls(q["source_fragments"][0])]
    graph = nx.Graph()
    expected = []
    for row in filter(controls, labels):
        actions = row["actions"].split("+") if "actions" in row else [row["action"]]
        for action in actions:
            if action == "-":
                continue
            modal = row.get("modality", {"!": "must_not", "?": "may"}.get(action[0], "must"))
            expected.append((row["file"], row["section"], action, modal, row["quote"]))
            for rule in rules:
                source = rule["source_fragments"][0]
                if source["document_name"] != row["file"] or str(source["section"]) != str(row["section"]):
                    continue
                text = norm(source["text"])
                if text != norm(row["quote"]) and not (len(text.split()) >= 4 and contains(row["quote"], text)):
                    continue
                lemma = norm(rule["action_lemma"]).replace("back up", "backup")
                if rule["modality"] == modal and all(contains(lemma, v) for v in action.lstrip("!?").split("/")):
                    graph.add_edge(len(expected) - 1, rule["requirement_id"])
    pairs = nx.max_weight_matching(graph, maxcardinality=True)
    linked = {item for pair in pairs for item in pair}
    errors = [("miss", *row) for i, row in enumerate(expected) if i not in linked]
    for rule in rules:
        if rule["requirement_id"] not in linked:
            source = rule["source_fragments"][0]
            errors.append(("unmatched", source["document_name"], source["section"],
                           rule["action_lemma"], rule["modality"], source["text"]))
    return len(pairs), len(rules), len(expected), errors


def main():
    root = Path("output")
    lines = ["# Control actions in sections 3 through 8", "",
             "Development data. One-to-one matching on document, section, source passage, action and modality.",
             "Excludes role and governance sections. Does not measure actor, object or condition accuracy.", "",
             "| Batch | Run | Matches | Predictions | Expected | Precision | Recall | F1 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for batch, gold, baseline in [(3, "gold", "first_run"), (4, "labels", "extraction")]:
        folder = root / f"batch{batch}"
        labels = json.loads((folder / f"{gold}.json").read_text(encoding="utf8"))["rows"]
        for run in [baseline, "p1_p4"]:
            result = json.loads((folder / f"{run}.json").read_text(encoding="utf8"))
            tp, n, m, errors = score(labels, result)
            lines.append(f"| {batch} | {run} | {tp} | {n} | {m} | {tp/n:.2%} | {tp/m:.2%} | {2*tp/(m+n):.2%} |")
            if run == "p1_p4":
                with (folder / "p1_p4_errors.csv").open("w", encoding="utf8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["status", "file", "section", "action", "modality", "source"])
                    writer.writerows(errors)
    (root / "command_review.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
