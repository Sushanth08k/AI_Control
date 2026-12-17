"""Switch off each fragment-association rule in turn and measure what it is worth.

    python -m bench.rule_ablation --pdf-dir DIR [--rules qualifier,anaphora] [--out results/rule_ablation]

For each variant (all rules on, then each rule of src.associator.RULES off) the
pipeline is rerun on every scorable document and graded by the existing scorers,
unchanged:

* bench.cross_section_eval: phrase recall of hand-labelled requirement context
  before and after the cross-section assembly pass, actor accuracy, link precision
  lower bound, and obligation recall, per split (dev = tuned on, heldout = not);
* bench.extraction_baseline: anchor matches, fully correct requirements and field
  checks on the five text fixtures.

A document is scored only if its source file is found (at the gold path, or by
file name in --pdf-dir) and at least 80% of its labelled phrases occur in the file's
text, so a different document that happens to share an ID is never graded. The
report also counts requirements whose content changed against the all-on run:
a rule whose removal changes nothing on any document is not exercised by this data.
Nothing in src/ or datasets/ is written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_PHRASE_COVERAGE = 0.8


def _plain(s: str) -> str:
    return " ".join(re.sub(r"[^\w%]+", " ", (s or "").casefold()).split())


def _file_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        import pymupdf
        with pymupdf.open(path) as doc:
            return " ".join(p.get_text() for p in doc)
    return path.read_text(encoding="utf-8", errors="replace")


def scorable_documents(gold: dict, pdf_dir: Path | None):
    """Return {doc_id: path} for documents present on disk whose text matches the labels."""
    docs, skipped = {}, {}
    for doc, meta in gold["documents"].items():
        candidates = [ROOT / meta["path"]]
        if pdf_dir:
            candidates.append(pdf_dir / Path(meta["path"]).name)
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            skipped[doc] = "source file not found"
            continue
        items = [i for i in gold["items"] if i["doc"] == doc]
        phrases = [i["anchor"] for i in items] + [l["phrase"] for i in items for l in i["links"]]
        text = _plain(_file_text(path))
        coverage = sum(_plain(p) in text for p in phrases) / max(1, len(phrases))
        if coverage < MIN_PHRASE_COVERAGE:
            skipped[doc] = f"only {coverage:.0%} of labelled phrases occur in {path.name}: different document"
            continue
        docs[doc] = path
    return docs, skipped


def _fingerprints(results: dict) -> dict:
    """Content hash per requirement, keyed by document and anchor text, to count changed outputs."""
    out = {}
    for doc, data in results.items():
        for r in data["requirements"]:
            body = {k: r.get(k) for k in ("requirement_text", "actor", "modality", "action", "object", "condition",
                                          "exception", "frequency", "deadline", "retention_period",
                                          "approval_requirement", "evidence_requirement")}
            body["sources"] = sorted(f.get("fragment_id") for f in r.get("source_fragments", []))
            key = (doc, _plain(r.get("original_requirement_text") or r.get("requirement_text"))[:120])
            out.setdefault(key, []).append(hashlib.sha1(json.dumps(body, sort_keys=True).encode()).hexdigest())
    return {k: tuple(sorted(v)) for k, v in out.items()}


def changed(base: dict, other: dict) -> int:
    return sum(base.get(k) != other.get(k) for k in set(base) | set(other))


def run_variant(pipe, disabled, docs, gold, cases):
    from bench import cross_section_eval as X
    from bench.extraction_baseline import score as fixture_score

    pipe.associator.disabled_rules = set(disabled)
    raw = {doc: json.loads(pipe.run_file(path).model_dump_json()) for doc, path in docs.items()}
    sub = {**gold, "items": [i for i in gold["items"] if i["doc"] in docs]}
    before = X.score(sub, raw, use_graph=False)["summary"]
    assembled = X.apply_assembly(raw)
    after = X.score(sub, assembled, use_graph=False)["summary"]

    spec = json.loads(X.OBLIGATIONS.read_text(encoding="utf-8"))
    spec["documents"] = {d: v for d, v in spec["documents"].items() if d in docs}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_spec = Path(tmp) / "obligations.json"
        tmp_spec.write_text(json.dumps(spec), encoding="utf-8")
        saved, X.OBLIGATIONS = X.OBLIGATIONS, tmp_spec
        try:
            obligations = X.score_obligations(sub, assembled)["summary"]
        finally:
            X.OBLIGATIONS = saved

    fixtures = Counter()
    for case in cases:
        stats, _ = fixture_score(case, pipe.run_files(case.document_paths))
        fixtures.update(stats)
    field_total = sum(v for k, v in fixtures.items() if k.startswith("total:"))
    field_ok = sum(v for k, v in fixtures.items() if k.startswith("correct:"))
    return {
        "pass1": before, "final": after, "obligations": obligations,
        "fixtures": {"matched": fixtures["matched"], "expected": fixtures["expected"],
                     "produced": fixtures["produced"], "complete": fixtures["complete"],
                     "fields_correct": field_ok, "fields_total": field_total,
                     "quotes_found": fixtures["found"], "quotes": fixtures["quotes"]},
        "fingerprints": _fingerprints(assembled),
    }


def _n(frac: str) -> int:
    return int(str(frac).split("/")[0])


def headline(v: dict, split: str) -> dict:
    p1, fin = v["pass1"].get(split, {}), v["final"].get(split, {})
    ob = v["obligations"].get(split, {})
    return {
        "pass1_links": _n(p1.get("links_found", "0/0")) if p1 else None,
        "final_links": _n(fin.get("links_found", "0/0")) if fin else None,
        "actor": _n(fin.get("actor_correct", "0/0")) if fin else None,
        "anchors": fin.get("anchors_found"),
        "good_pred_links": _n(fin.get("pred_links_good", "0/0")) if fin else None,
        "obligations": _n(ob.get("obligations_found", "0/0")) if ob else None,
    }


def report(variants: dict, docs: dict, skipped: dict, gold: dict, seconds: float) -> str:
    base = variants["all_on"]
    splits = sorted({gold["documents"][d]["split"] for d in docs})
    lines = ["# Fragment-association rule ablation", "",
             "Each row switches one rule in `src/associator.py` off and reruns the pipeline. Numbers are the "
             "change against all rules on: negative means the rule was helping, positive means the pipeline "
             "did better without it. 'Changed reqs' counts requirements whose content differs from the all-on "
             "run on any document, including unlabelled ones.", "",
             "Labels are provisional (written during development, not independently reviewed). With this few "
             "documents a difference of one or two items is not evidence on its own.", "",
             "## Documents", ""]
    for d in docs:
        n = sum(1 for i in gold["items"] if i["doc"] == d)
        lines.append(f"- {d} ({gold['documents'][d]['split']}, {n} labelled requirements)")
    for d, why in skipped.items():
        lines.append(f"- ~~{d}~~ ({gold['documents'][d]['split']}) not scored: {why}")
    for split in splits:
        b = headline(base, split)
        p1, fin = base["pass1"][split], base["final"][split]
        lines += ["", f"## Split: {split}", "",
                  f"All rules on: context phrases found {p1['links_found']} after pass 1 and "
                  f"{fin['links_found']} after assembly; actor {fin['actor_correct']}; anchors "
                  f"{fin['anchors_found']}/{fin['items']}; obligations "
                  f"{base['obligations'].get(split, {}).get('obligations_found', 'not labelled')}; "
                  f"predicted links matching gold "
                  f"{fin['pred_links_good']}.", "",
                  "| Rule off | Pass-1 phrases | Final phrases | Actor | Anchors | Gold-matching links | Obligations |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for name, v in variants.items():
            if name == "all_on":
                continue
            h = headline(v, split)
            cells = [(h[k] - b[k]) if h[k] is not None and b[k] is not None else "n/a" for k in
                     ("pass1_links", "final_links", "actor", "anchors", "good_pred_links", "obligations")]
            lines.append(f"| {name} | " + " | ".join(f"{c:+d}" if isinstance(c, int) and c else ("0" if c == 0 else str(c))
                                                     for c in cells) + " |")
    bf = base["fixtures"]
    lines += ["", "## Text fixtures (dev) and changed output", "",
              f"All rules on: {bf['matched']}/{bf['expected']} anchors matched ({bf['produced']} produced), "
              f"{bf['complete']} complete, fields {bf['fields_correct']}/{bf['fields_total']}, "
              f"source quotes {bf['quotes_found']}/{bf['quotes']}.", "",
              "| Rule off | Matched | Produced | Complete | Fields correct | Quotes | Changed reqs (PDFs) |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, v in variants.items():
        if name == "all_on":
            continue
        f = v["fixtures"]
        d = [f[k] - bf[k] for k in ("matched", "produced", "complete", "fields_correct", "quotes_found")]
        lines.append(f"| {name} | " + " | ".join(f"{x:+d}" if x else "0" for x in d)
                     + f" | {changed(base['fingerprints'], v['fingerprints'])} |")
    lines += ["", f"Run time {seconds / 60:.1f} min. Reproduce with `python -m bench.rule_ablation --pdf-dir DIR`."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    from bench.cross_section_eval import GOLD
    from bench.extraction_baseline import MANIFEST
    from src.associator import RULES
    from src.graph_evaluation import load_external_evaluation_dataset
    from src.pipeline import ControlExtractionPipeline

    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", type=Path, help="folder holding gold PDFs missing from their recorded path")
    ap.add_argument("--rules", help="comma-separated subset of rules to ablate (default: all)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "rule_ablation")
    args = ap.parse_args(argv)
    rules = args.rules.split(",") if args.rules else list(RULES)
    unknown = set(rules) - set(RULES)
    if unknown:
        ap.error(f"unknown rules {sorted(unknown)}; choose from {', '.join(RULES)}")

    gold = json.loads(GOLD.read_text(encoding="utf-8"))
    docs, skipped = scorable_documents(gold, args.pdf_dir)
    if not docs:
        ap.error("no scorable documents: pass --pdf-dir with the gold PDFs")
    for d, why in skipped.items():
        print(f"skip {d}: {why}", file=sys.stderr)
    _, cases = load_external_evaluation_dataset(MANIFEST, split="dev")

    args.out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    pipe = ControlExtractionPipeline(cross_section=False)
    variants = {}
    for name, disabled in [("all_on", [])] + [(r, [r]) for r in rules]:
        t = time.time()
        variants[name] = run_variant(pipe, disabled, docs, gold, cases)
        print(f"{name}: {time.time() - t:.0f}s", file=sys.stderr)
        dump = {k: {kk: vv for kk, vv in v.items() if kk != "fingerprints"} for k, v in variants.items()}
        (args.out / "ablation.json").write_text(json.dumps(dump, indent=1), encoding="utf-8")
    text = report(variants, docs, skipped, gold, time.time() - start)
    (args.out / "report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
