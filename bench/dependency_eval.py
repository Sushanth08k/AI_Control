"""Score the requirement-to-requirement connections (dependencies) the pipeline emits.

The text benchmarks only check what each requirement says; they never check the
RELATED_TO / EXCEPTION_TO / CONSTRAINS edges between requirements. This scores
those edges against hand labels in datasets/dev/cross_section/dependency_labels.tsv.

Each labelled edge is yes (a reviewer would want it), no (only shared topic words),
or unsure (excluded from precision). Precision = yes / (yes + no).

Edges the pipeline produces that have no label are listed as UNLABELLED; label them
before trusting the numbers. Labelled edges the pipeline no longer produces are
counted as dropped, split by label, so a change that removes good edges shows up.

    python -m bench.dependency_eval --pdf-dir DIR [--disable rule,rule] [--show no]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "datasets" / "dev" / "cross_section" / "dependency_labels.tsv"


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().casefold()


def origin(explanation: str) -> str:
    m = re.match(r"semantic relationship: (\S+?): ", explanation)
    if m:
        return "semantic_relationship/" + re.sub(r":TAX-\d+->TAX-\d+", "", m[1])
    if explanation.startswith("by-product of"):
        return "derived_object"
    if "imposes a hold" in explanation:
        return "dependency_graph/hold_constraint"
    if "extends/modifies" in explanation:
        return "dependency_graph/modifies"
    if "exception/bypass" in explanation:
        return "dependency_graph/exception"
    return "other"


def load_labels(path: Path = LABELS) -> dict:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return {(r["doc"], r["type"], _norm(r["source_text"]), _norm(r["target_text"])): r for r in rows}


def edges(result, doc: str) -> list[dict]:
    text = {q.requirement_id: q.requirement_text for q in result.requirements}
    out = []
    for d in result.dependencies:
        src = text.get(d.source_requirement_id, d.source_requirement_id)
        tgt = text.get(d.target_requirement_id, d.target_requirement_id)
        out.append({"doc": doc, "type": d.relationship_type.value, "origin": origin(d.explanation),
                    "src": src, "tgt": tgt, "key": (doc, d.relationship_type.value, _norm(src), _norm(tgt))})
    return out


def score(produced: list[dict], labels: dict, docs: set[str]) -> dict:
    by_origin: dict = defaultdict(Counter)
    unlabelled, seen = [], set()
    for e in produced:
        row = labels.get(e["key"])
        if row is None:
            unlabelled.append(e)
            continue
        seen.add(e["key"])
        by_origin[e["origin"]][row["label"]] += 1
        by_origin["ALL"][row["label"]] += 1
    dropped = Counter(r["label"] for k, r in labels.items() if k[0] in docs and k not in seen)
    return {"by_origin": {k: dict(v) for k, v in by_origin.items()}, "dropped": dict(dropped),
            "unlabelled": [{k: v for k, v in e.items() if k != "key"} for e in unlabelled]}


def _precision(c: dict) -> str:
    y, n = c.get("yes", 0), c.get("no", 0)
    return f"{y}/{y + n} = {y / (y + n):.0%}" if y + n else "n/a"


def report(s: dict) -> str:
    lines = ["| origin | edges | yes | no | unsure | precision |", "|---|---:|---:|---:|---:|---:|"]
    rows = sorted(s["by_origin"].items(), key=lambda kv: (kv[0] == "ALL", -sum(kv[1].values())))
    for name, c in rows:
        lines.append(f"| {name} | {sum(c.values())} | {c.get('yes', 0)} | {c.get('no', 0)} | "
                     f"{c.get('unsure', 0)} | {_precision(c)} |")
    d = s["dropped"]
    lines.append(f"\nLabelled edges no longer produced: yes {d.get('yes', 0)}, no {d.get('no', 0)}, "
                 f"unsure {d.get('unsure', 0)}")
    lines.append(f"Unlabelled edges produced: {len(s['unlabelled'])}")
    for e in s["unlabelled"][:30]:
        lines.append(f"  - {e['doc']} {e['type']} [{e['origin']}]: {e['src'][:80]} -> {e['tgt'][:80]}")
    return "\n".join(lines)


def main(argv=None) -> int:
    from bench.cross_section_eval import GOLD
    from bench.rule_ablation import scorable_documents
    from src.pipeline import ControlExtractionPipeline

    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", type=Path, help="folder holding gold PDFs missing from their recorded path")
    ap.add_argument("--disable", default="", help="comma-separated pass-1 rules to switch off")
    ap.add_argument("--show", choices=["yes", "no", "unsure"], help="also list produced edges with this label")
    ap.add_argument("--json", type=Path, help="write the full result here")
    args = ap.parse_args(argv)

    labels = load_labels()
    gold = json.loads(GOLD.read_text(encoding="utf-8"))
    docs, skipped = scorable_documents(gold, args.pdf_dir)
    docs = {d: p for d, p in docs.items() if any(k[0] == d for k in labels)}
    for d, why in skipped.items():
        print(f"skip {d}: {why}", file=sys.stderr)
    if not docs:
        ap.error("no labelled documents found: pass --pdf-dir with the gold PDFs")

    pipe = ControlExtractionPipeline()
    pipe.associator.disabled_rules = {r for r in args.disable.split(",") if r}
    produced = []
    for doc, path in docs.items():
        produced += edges(pipe.run_file(path), doc)
    s = score(produced, labels, set(docs))
    print(f"documents: {', '.join(docs)}" + (f"; rules off: {args.disable}" if args.disable else ""))
    print(report(s))
    if args.show:
        for e in produced:
            row = labels.get(e["key"])
            if row and row["label"] == args.show:
                print(f"  [{e['origin']}] {e['src'][:90]} -> {e['tgt'][:90]}  ({row['note']})")
    if args.json:
        args.json.write_text(json.dumps(s, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
