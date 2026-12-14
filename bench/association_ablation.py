"""Evaluate association improvement stages one at a time and combined.

    python -m bench.association_ablation                     # all variants, MiniLM if installed
    python -m bench.association_ablation --variants baseline,final --out results/cross_section/ablation

For every variant the scorer is refit on the tuning (dev) policies only, acceptance
settings are chosen by leave-one-document-out cross-validation on those policies
(F0.5 = default, F1 = recall-heavy), and the result is scored on both splits.
Nothing here writes src/association_weights*.json; held-out labels are only read.

Precision counts a predicted link as correct when it matches a gold link or a hand
judgment in link_judgments.json. Links with no judgment are reported separately and
count as wrong in the lower-bound precision.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from bench.cross_section_eval import GOLD, JUDGMENTS, ROLE_EQUIV, find_anchor, load_result, norm

VARIANTS = {
    "baseline": set(),
    "p5_veto": {"veto"},
    "p2_stage": {"stage"},
    "p1_dependency": {"dependency"},
    "p4_approval_clause_backref": {"approval", "clause", "backref"},
    "combined": {"veto", "stage", "dependency", "approval", "clause", "backref"},
    "final": {"veto", "stage", "dependency", "approval", "clause", "backref", "actor_swap"},
}


def _cache_similarity():
    import src.association as A
    if getattr(A.Similarity, "_cached", False):
        return
    base = A.Similarity
    store = {}

    class Cached(base):
        _cached = True

        def __init__(self, texts):
            key = tuple(texts)
            if key in store:
                self.kind, self.matrix = store[key]
                return
            super().__init__(texts)
            store[key] = (self.kind, self.matrix)

    A.Similarity = Cached


def run_variant(name, stages, gold, judged, raw):
    import src.association as A
    from bench import train_association as T
    from src.cross_section import CrossSectionAssembler
    from src.models import ExtractionResult

    A.ENABLED.clear()
    A.ENABLED.update(stages)
    data = T.collect("dev")
    docs = sorted(data)
    models = {}
    for beta in (0.5, 1.0):
        totals = defaultdict(lambda: [0, 0, 0])
        for held in docs:
            w = T.fit([r for d in docs if d != held for r in data[d]])
            for g in T.GRID:
                tp, n, pos = T.evaluate(data[held], w, *g)
                t = totals[g]
                t[0] += tp; t[1] += n; t[2] += pos
        best = max(T.GRID, key=lambda g: (T.f_beta(*totals[g], beta=beta), totals[g][0]))
        w = T.fit([r for d in docs for r in data[d]])
        models[beta] = A.AssociationModel(w, *best, meta={"variant": name, "stages": sorted(stages),
                                                          "selection": f"F{beta:g} LODO on tuning policies",
                                                          "trained_on": docs, "similarity": T.SIM_KIND["kind"]})
    out = {"stages": sorted(stages), "similarity": T.SIM_KIND["kind"], "settings": {}, "links": {}}
    for beta, model in models.items():
        tag = "default_f05" if beta == 0.5 else "recall_f1"
        out["settings"][tag] = {"threshold": model.threshold, "competition": model.competition,
                                "max_links": model.max_links,
                                "weights": {n: round(float(x), 3) for n, x in zip(A.FEATURES, model.weights)}}
        rows = []
        for doc, data_doc in raw.items():
            res = ExtractionResult.model_validate(data_doc)
            CrossSectionAssembler(model=model).assemble(res)
            reqs = json.loads(res.model_dump_json())["requirements"]
            for it in gold["items"]:
                if it["doc"] != doc:
                    continue
                a = find_anchor(reqs, it["anchor"])
                split = gold["documents"][doc]["split"]
                asec = str(((a or {}).get("source_fragments") or [{}])[0].get("section") or "").split(".")[0]
                blob = "" if a is None else "\n".join(norm(t) for t in
                    [a.get("requirement_text"), a.get("original_requirement_text")]
                    + [f.get("text") for f in a.get("source_fragments", [])]
                    + [k.get("text") for k in a.get("cross_section_context") or []] if t)
                for l in it["links"]:
                    rows.append(dict(kind="gold", id=it["id"], doc=doc, split=split, role=l["role"],
                                     same=str(l["section"]).split(".")[0] == asec, phrase=l["phrase"],
                                     found=bool(a) and norm(l["phrase"]) in blob))
                for k in (a or {}).get("cross_section_context") or []:
                    if k["role"] == "actor":
                        continue
                    kt = norm(k["text"])
                    gl = next((l for l in it["links"] if norm(l["phrase"]) in kt or kt in norm(l["phrase"])), None)
                    if gl:
                        cls = "gold"
                    else:
                        v = next((c for pre, c in judged.get(it["id"], []) if kt.startswith(pre)), None)
                        cls = "judged_ok" if v == 1 else "judged_wrong" if v == 0 else "unjudged"
                    rows.append(dict(kind="pred", id=it["id"], doc=doc, split=split, role=k["role"],
                                     gold_role=gl["role"] if gl else None, cls=cls, text=k["text"], score=k["score"],
                                     same=str(k.get("section") or "").split(".")[0] == asec))
        out["links"][tag] = rows
    return out


def summarise(rows, split):
    g = [r for r in rows if r["kind"] == "gold" and r["split"] == split]
    p = [r for r in rows if r["kind"] == "pred" and r["split"] == split]
    ok = sum(r["cls"] in ("gold", "judged_ok") for r in p)
    unj = sum(r["cls"] == "unjudged" for r in p)
    found = sum(r["found"] for r in g)
    prec = ok / len(p) if p else 0.0
    judged_prec = ok / (len(p) - unj) if len(p) - unj else 0.0
    rec = found / len(g) if g else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    role_ok = sum(r["cls"] == "gold" and r["role"] in ROLE_EQUIV.get(r["gold_role"], {r["gold_role"]}) for r in p)
    by_role = defaultdict(lambda: [0, 0])
    for r in g:
        by_role[r["role"]][1] += 1; by_role[r["role"]][0] += r["found"]
    by_pred = defaultdict(lambda: [0, 0])
    for r in p:
        by_pred[r["role"]][1] += 1; by_pred[r["role"]][0] += r["cls"] in ("gold", "judged_ok")
    sec = {k: [sum(r["found"] for r in g if r["same"] == v), sum(1 for r in g if r["same"] == v)]
           for k, v in (("same_section", True), ("cross_section", False))}
    sec_p = {k: [sum(r["cls"] in ("gold", "judged_ok") for r in p if r["same"] == v), sum(1 for r in p if r["same"] == v)]
             for k, v in (("same_section", True), ("cross_section", False))}
    return {"precision_lower": round(prec, 3), "precision_judged_only": round(judged_prec, 3),
            "recall": round(rec, 3), "f1": round(f1, 3), "predicted": len(p), "correct": ok,
            "wrong_judged": sum(r["cls"] == "judged_wrong" for r in p), "unjudged": unj,
            "labelled_found": found, "labelled": len(g), "role_correct": role_ok,
            "recall_by_role": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_role.items())},
            "precision_by_predicted_role": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_pred.items())},
            "recall_by_section": {k: f"{v[0]}/{v[1]}" for k, v in sec.items()},
            "precision_by_section": {k: f"{v[0]}/{v[1]}" for k, v in sec_p.items()}}


def delta(base_rows, rows, split):
    def keyset(rs, good):
        return {(r["id"], norm(r["text"])[:80]) for r in rs if r["kind"] == "pred" and r["split"] == split
                and (r["cls"] in ("gold", "judged_ok")) == good}
    def found(rs):
        return {(r["id"], r["phrase"]) for r in rs if r["kind"] == "gold" and r["split"] == split and r["found"]}
    return {"true_links_recovered": len(keyset(rows, True) - keyset(base_rows, True)),
            "true_links_lost": len(keyset(base_rows, True) - keyset(rows, True)),
            "false_links_introduced": len(keyset(rows, False) - keyset(base_rows, False)),
            "false_links_removed": len(keyset(base_rows, False) - keyset(rows, False)),
            "labelled_links_gained": sorted(found(rows) - found(base_rows)),
            "labelled_links_lost": sorted(found(base_rows) - found(rows))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--out", default="results/cross_section/ablation")
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)
    _cache_similarity()
    gold = json.loads(GOLD.read_text(encoding="utf-8"))
    judged = {k: [(norm(j["prefix"]), j["correct"]) for j in v]
              for k, v in json.loads(JUDGMENTS.read_text(encoding="utf-8"))["judgments"].items()}
    raw = {d: load_result(d, m["path"]) for d, m in gold["documents"].items()}
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    results = {}
    names = args.variants.split(",")
    if "baseline" not in names:
        names = ["baseline"] + names
    for name in names:
        res = run_variant(name, VARIANTS[name], gold, judged, raw)
        results[name] = res
        (outdir / f"{name}{args.tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"[done] {name}", file=sys.stderr, flush=True)
    summary = {}
    for name, res in results.items():
        summary[name] = {"settings": {k: {x: v[x] for x in ("threshold", "competition", "max_links")}
                                      for k, v in res["settings"].items()}}
        for tag, rows in res["links"].items():
            for split in ("heldout", "dev"):
                s = summarise(rows, split)
                s["vs_baseline"] = delta(results["baseline"]["links"][tag], rows, split)
                summary[name][f"{tag}/{split}"] = s
    (outdir / f"summary{args.tag}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    for name, s in summary.items():
        for tag in ("default_f05", "recall_f1"):
            h, d = s[f"{tag}/heldout"], s[f"{tag}/dev"]
            print(f"{name:28s} {tag:11s} HELD P={h['precision_lower']:.2f} R={h['recall']:.2f} F1={h['f1']:.2f} "
                  f"(+{h['vs_baseline']['true_links_recovered']}/-{h['vs_baseline']['true_links_lost']} true, "
                  f"+{h['vs_baseline']['false_links_introduced']}/-{h['vs_baseline']['false_links_removed']} false, unj {h['unjudged']}) | "
                  f"DEV P={d['precision_lower']:.2f} R={d['recall']:.2f} F1={d['f1']:.2f} unj {d['unjudged']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
