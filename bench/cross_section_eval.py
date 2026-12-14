"""Score cross-section requirement reconstruction against a hand-labelled benchmark.

Usage (from the repository root):
    python -m bench.cross_section_eval                # baseline: pipeline output without the assembly pass
    python -m bench.cross_section_eval --graph        # also credit links one dependency edge away
    python -m bench.cross_section_eval --assemble     # apply src.cross_section to the cached output

Each gold item names an anchor obligation and the phrases from elsewhere in the
same policy that a complete reconstruction must carry. A phrase counts as found
when it occurs (case-insensitive, whitespace-normalised) in any text the
requirement carries: its wording, source fragments, field provenance, field
values or cross-section links. Extraction output is cached per document so the
expensive pipeline run happens once.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "datasets" / "dev" / "cross_section" / "gold.json"
CACHE = ROOT / "results" / "cross_section" / "cache"
OBLIGATIONS = ROOT / "datasets" / "dev" / "cross_section" / "obligations.json"
JUDGMENTS = ROOT / "datasets" / "dev" / "cross_section" / "link_judgments.json"
ROLE_EQUIV = {"constraint": {"constraint", "exception", "condition"}, "exception": {"exception", "constraint"},
              "condition": {"condition", "deadline", "constraint"}, "deadline": {"deadline", "condition"}}
BINDING = {"must", "must_not", "should"}


def score_obligations(gold: dict, results: Dict[str, dict]) -> dict:
    """Recall of expected obligations and count of misreads, per split."""
    spec = json.loads(OBLIGATIONS.read_text(encoding="utf-8"))
    per_split = defaultdict(lambda: defaultdict(int))
    missed = defaultdict(list)
    for doc, labels in spec["documents"].items():
        split = gold["documents"][doc]["split"]
        reqs = [r for r in results[doc]["requirements"] if not r.get("duplicate_of")]
        texts = [(r, "\n".join(norm(t) for t in [r.get("requirement_text"), r.get("original_requirement_text")]
                                 + [f.get("text") for f in r.get("source_fragments", [])
                                    if f.get("attribute") != "reference"] if t)) for r in reqs]
        S = per_split[split]
        for item in labels["expected"]:
            S["expected"] += 1
            ph = norm(item["phrase"])
            hits = [r for r, blob in texts if ph in blob]
            if item.get("binding"):
                # A binding rule counts as found if it was extracted as a requirement; the project
                # rule keeps modality 'unknown' when no modal verb is stated, so it must at least be
                # flagged for review. Separately count how many got an explicit binding modality.
                hits = [r for r in hits if r.get("modality") in BINDING or r.get("review_required")]
                S["binding_items"] += 1
                if any(r.get("modality") in BINDING for r in hits):
                    S["binding_modal"] += 1
            if hits:
                S["found"] += 1
            else:
                missed[doc].append(item["phrase"])
        for ph in labels.get("false", []):
            S["false_checks"] += 1
            if any(norm(ph) in norm(r.get("requirement_text")) for r in reqs):
                S["false_found"] += 1
                missed[doc].append("MISREAD STILL PRESENT: " + ph)
    out = {}
    for split, S in per_split.items():
        out[split] = {"obligation_recall": round(S["found"] / S["expected"], 3) if S["expected"] else None,
                      "obligations_found": f'{S["found"]}/{S["expected"]}',
                      "misreads_present": f'{S["false_found"]}/{S["false_checks"]}',
                      "binding_rules_with_explicit_modality": f'{S["binding_modal"]}/{S["binding_items"]}'}
    return {"summary": out, "missed": dict(missed)}


def norm(s: Optional[str]) -> str:
    s = (s or "").replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = re.sub(r"[•�]", " ", s)
    return re.sub(r"\s+", " ", s).strip().casefold().rstrip(".")


def load_result(doc_id: str, path: str, refresh: bool = False) -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    cached = CACHE / f"{doc_id}.json"
    if cached.exists() and not refresh:
        return json.loads(cached.read_text(encoding="utf-8"))
    from src.pipeline import ControlExtractionPipeline
    pipe = ControlExtractionPipeline(cross_section=False)
    res = pipe.run_file(ROOT / path)
    data = json.loads(res.model_dump_json())
    cached.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return data


def requirement_texts(req: dict) -> List[str]:
    out = [req.get("requirement_text"), req.get("original_requirement_text")]
    out += [f.get("text") for f in req.get("source_fragments", [])]
    for refs in (req.get("attribute_provenance") or {}).values():
        out += [f.get("text") for f in refs]
    for k in ("exceptions", "conditions", "evidence_items"):
        out += list(req.get(k) or [])
    out += [req.get("approval_requirement"), req.get("evidence_requirement"), req.get("exception"), req.get("condition")]
    out += [l.get("text") for l in req.get("cross_section_context") or []]
    return [norm(t) for t in out if t]


def find_anchor(reqs: List[dict], anchor: str) -> Optional[dict]:
    a = norm(anchor)
    for key in ("requirement_text", "original_requirement_text"):
        for r in reqs:
            if a in norm(r.get(key)):
                return r
    for r in reqs:
        if any(a in norm(f.get("text")) and f.get("attribute") in ("action", "action_and_scope")
               for f in r.get("source_fragments", [])):
            return r
    return None


def score(gold: dict, results: Dict[str, dict], use_graph: bool) -> dict:
    per_split = defaultdict(lambda: defaultdict(float))
    rows = []
    judged = {}
    if JUDGMENTS.exists():
        for k, v in json.loads(JUDGMENTS.read_text(encoding="utf-8"))["judgments"].items():
            judged[k] = [(norm(j["prefix"]), j["correct"]) for j in v]
    for item in gold["items"]:
        doc = item["doc"]
        split = gold["documents"][doc]["split"]
        data = results[doc]
        reqs = data["requirements"]
        by_id = {r["requirement_id"]: r for r in reqs}
        anchor = find_anchor(reqs, item["anchor"])
        S = per_split[split]
        S["items"] += 1
        S["links"] += len(item["links"])
        if item.get("actor"):
            S["actor_items"] += 1
        row = {"id": item["id"], "split": split, "anchor_found": anchor is not None, "found": [], "missed": []}
        if anchor is None:
            row["missed"] = [l["phrase"] for l in item["links"]]
            S["cross_links"] += len(item["links"])
            rows.append(row)
            continue
        S["anchors_found"] += 1
        anchor_sec = (anchor.get("source_fragments") or [{}])[0].get("section")
        texts = requirement_texts(anchor)
        if use_graph:
            nbrs = set()
            for e in data.get("dependencies", []):
                if e.get("source_requirement_id") == anchor["requirement_id"]:
                    nbrs.add(e.get("target_requirement_id"))
                if e.get("target_requirement_id") == anchor["requirement_id"]:
                    nbrs.add(e.get("source_requirement_id"))
            for n in nbrs:
                if n in by_id:
                    texts += requirement_texts(by_id[n])
        blob = "\n".join(texts)
        for l in item["links"]:
            cross = l.get("section") != anchor_sec
            S["cross_links"] += cross
            if norm(l["phrase"]) in blob:
                S["links_found"] += 1
                S["cross_found"] += cross
                row["found"].append(l["phrase"])
            else:
                row["missed"].append(l["phrase"])
        if item.get("actor"):
            actor = norm(anchor.get("actor"))
            ok = bool(actor) and any(norm(a) in actor for a in item["actor"])
            S["actor_correct"] += ok
            row["actor"] = anchor.get("actor")
            row["actor_ok"] = ok
        links = [k for k in anchor.get("cross_section_context") or [] if k.get("role") != "actor"]
        if links:
            gold_phr = [norm(l["phrase"]) for l in item["links"]]
            gold_role = {norm(l["phrase"]): l["role"] for l in item["links"]}
            good = 0
            for k in links:
                kt = norm(k.get("text"))
                hit = next((g for g in gold_phr if g in kt or kt in g), None)
                if hit:
                    good += 1
                    S["judged_links"] += 1
                    S["judged_good"] += 1
                    S["role_checked"] += 1
                    gr = gold_role[hit]
                    S["role_ok"] += k.get("role") in ROLE_EQUIV.get(gr, {gr})
                    continue
                verdict = next((c for pre, c in judged.get(item["id"], []) if kt.startswith(pre)), None)
                if verdict is None:
                    S["unjudged_links"] += 1
                else:
                    S["judged_links"] += 1
                    S["judged_good"] += verdict
            S["pred_links"] += len(links)
            S["pred_links_good"] += good
            row["pred_links"] = len(links)
            row["pred_links_good"] = good
        rows.append(row)

    def ratio(a, b):
        return round(a / b, 3) if b else None

    summary = {}
    for split, S in per_split.items():
        summary[split] = {
            "items": int(S["items"]),
            "anchors_found": int(S["anchors_found"]),
            "link_recall": ratio(S["links_found"], S["links"]),
            "links_found": f'{int(S["links_found"])}/{int(S["links"])}',
            "cross_section_recall": ratio(S["cross_found"], S["cross_links"]),
            "cross_found": f'{int(S["cross_found"])}/{int(S["cross_links"])}',
            "actor_accuracy": ratio(S["actor_correct"], S["actor_items"]),
            "actor_correct": f'{int(S["actor_correct"])}/{int(S["actor_items"])}',
            "link_precision_lower_bound": ratio(S["pred_links_good"], S["pred_links"]),
            "pred_links_good": f'{int(S["pred_links_good"])}/{int(S["pred_links"])}',
            "link_precision_judged": ratio(S["judged_good"], S["judged_links"]),
            "judged_good": f'{int(S["judged_good"])}/{int(S["judged_links"])} ({int(S["unjudged_links"])} unjudged)',
            "role_accuracy": ratio(S["role_ok"], S["role_checked"]),
            "role_ok": f'{int(S["role_ok"])}/{int(S["role_checked"])}',
        }
    return {"summary": summary, "items": rows}


def apply_assembly(results: Dict[str, dict], association: str = "learned") -> Dict[str, dict]:
    from src.cross_section import CrossSectionAssembler
    from src.models import ExtractionResult
    asm = CrossSectionAssembler(association=association)
    out = {}
    for doc, data in results.items():
        res = ExtractionResult.model_validate(data)
        asm.assemble(res)
        out[doc] = json.loads(res.model_dump_json())
    print(f"association: {asm.association}, similarity: {asm.similarity_kind}", file=sys.stderr)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", action="store_true", help="credit phrases found one dependency edge away")
    ap.add_argument("--assemble", action="store_true", help="apply the cross-section assembly pass")
    ap.add_argument("--association", choices=["learned", "lexical"], default="learned",
                    help="learned = relation-aware scorer (default); lexical = earlier shared-term rules")
    ap.add_argument("--refresh", action="store_true", help="re-run extraction instead of using the cache")
    ap.add_argument("-q", "--quiet", action="store_true")
    ap.add_argument("-o", "--output", help="write the full JSON report here")
    args = ap.parse_args(argv)

    gold = json.loads(GOLD.read_text(encoding="utf-8"))
    results = {doc: load_result(doc, meta["path"], args.refresh) for doc, meta in gold["documents"].items()}
    if args.assemble:
        results = apply_assembly(results, args.association)
    report = score(gold, results, args.graph)
    report["obligations"] = score_obligations(gold, results)
    print(json.dumps(report["summary"], indent=2))
    print(json.dumps(report["obligations"]["summary"], indent=2))
    if not args.quiet:
        for row in report["items"]:
            status = "" if row["anchor_found"] else "  ANCHOR NOT FOUND"
            actor = f' actor={row.get("actor")!r}{" ok" if row.get("actor_ok") else " WRONG"}' if "actor_ok" in row else ""
            pl = f' links {row["pred_links_good"]}/{row["pred_links"]} good' if "pred_links" in row else ""
            print(f'{row["id"]:3} {row["split"]:7} found {len(row["found"])}/{len(row["found"]) + len(row["missed"])}{actor}{pl}{status}')
            for m in row["missed"]:
                print(f"      missed: {m}")
        for doc, phrases in report["obligations"]["missed"].items():
            for ph in phrases:
                print(f"OBLIGATION {doc}: {ph}")
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
