"""Train the relation-aware association scorer (src/association.py) on the tuning split.

    python -m bench.train_association            # fit on dev, write src/association_weights.json
    python -m bench.train_association --report   # also print leave-one-document-out results

Pairs come from the gold anchors only: (anchor requirement, candidate fragment) is
positive when the fragment contains a gold supporting phrase for that anchor or was
judged a correct supporting link in link_judgments.json, and negative otherwise.
Held-out policies are never used here.

Acceptance settings (threshold, competition ratio, max links) are chosen by
leave-one-document-out cross-validation on the dev policies: for each setting the
model is refit on two dev policies and applied to the third.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

from bench.cross_section_eval import GOLD, JUDGMENTS, find_anchor, load_result, norm


SIM_KIND = {"kind": None}


def collect(split: str = "dev"):
    """Return {doc: [(anchor_uid, target_uid, feats, label, gold_item_id)]} for the split."""
    from src.cross_section import CrossSectionAssembler
    from src.models import ExtractionResult

    gold = json.loads(GOLD.read_text(encoding="utf-8"))
    judged = {k: [(norm(j["prefix"]), j["correct"]) for j in v]
              for k, v in json.loads(JUDGMENTS.read_text(encoding="utf-8"))["judgments"].items()} if JUDGMENTS.exists() else {}
    docs = [d for d, m in gold["documents"].items() if m["split"] == split]
    out = {}
    for doc in docs:
        data = load_result(doc, gold["documents"][doc]["path"])
        captured = {}

        def cap(d, anchors, pairs, by_uid):
            captured["pairs"], captured["by_uid"] = pairs, by_uid

        res = ExtractionResult.model_validate(data)
        asm = CrossSectionAssembler(capture=cap, model=None)
        asm.assemble(res)
        SIM_KIND["kind"] = asm.similarity_kind
        reqs = json.loads(res.model_dump_json())["requirements"]
        rows = []
        for item in gold["items"]:
            if item["doc"] != doc:
                continue
            anchor = find_anchor(reqs, item["anchor"])
            if anchor is None:
                continue
            aid = anchor["requirement_id"]
            phrases = [norm(l["phrase"]) for l in item["links"]]
            for (a, t), f in captured["pairs"].items():
                if a != aid:
                    continue
                tt = norm(captured["by_uid"][t].text)
                label = int(any(p in tt or (len(tt) > 15 and tt in p) for p in phrases))
                if not label:  # pooled judgments of links outside the gold list (dev only here)
                    label = next((c for pre, c in judged.get(item["id"], []) if tt.startswith(pre)), 0)
                rows.append((a, t, f, label, item["id"]))
        out[doc] = rows
    return out


def fit(rows) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    from src.association import vector
    X = np.vstack([vector(f) for _, _, f, _, _ in rows])
    y = np.array([l for _, _, _, l, _ in rows])
    clf = LogisticRegression(C=1.0, class_weight="balanced", fit_intercept=False, max_iter=2000)
    clf.fit(X, y)
    return clf.coef_[0]


def evaluate(rows, weights, threshold, competition, max_links) -> Tuple[int, int, int]:
    """(true links accepted, links accepted, gold-labelled positives available)."""
    from src.association import AssociationModel, select_links
    m = AssociationModel(weights, threshold, competition, max_links)
    probs = {(a, t): m.prob(f) for a, t, f, _, _ in rows}
    label = {(a, t): l for a, t, _, l, _ in rows}
    chosen = select_links(probs, m)
    tp = sum(label[(a, t)] for a, lst in chosen.items() for t, _ in lst)
    n = sum(len(lst) for lst in chosen.values())
    return tp, n, sum(label.values())


GRID = list(itertools.product([0.5, 0.6, 0.7, 0.8, 0.85, 0.9], [0.0, 0.5, 0.7, 0.85], [4, 6, 8]))


def f_beta(tp, n, pos, beta=1.0):
    p = tp / n if n else 0.0
    r = tp / pos if pos else 0.0
    return (1 + beta ** 2) * p * r / (beta ** 2 * p + r) if p + r else 0.0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--beta", type=float, default=0.5, help="F-beta used to choose acceptance settings")
    args = ap.parse_args(argv)
    from src.association import AssociationModel, FEATURES, weights_path

    data = collect("dev")
    docs = sorted(data)
    # Leave-one-document-out choice of acceptance settings.
    totals = defaultdict(lambda: [0, 0, 0])
    for held in docs:
        train = [r for d in docs if d != held for r in data[d]]
        w = fit(train)
        for g in GRID:
            tp, n, pos = evaluate(data[held], w, *g)
            t = totals[g]
            t[0] += tp; t[1] += n; t[2] += pos
    # F0.5 weights precision twice as much as recall: a wrong link sends a tester to an
    # unrelated rule, which is worse than a missed one (the brief: "prevent unrelated
    # obligations from being connected"). Use --beta 1 for the balanced setting.
    best = max(GRID, key=lambda g: (f_beta(*totals[g], beta=args.beta), totals[g][0]))
    tp, n, pos = totals[best]
    all_rows = [r for d in docs for r in data[d]]
    w = fit(all_rows)
    model = AssociationModel(w, *best, meta={
        "trained_on": docs, "selection": f"F{args.beta:g} on leave-one-document-out", "pairs": len(all_rows), "positives": int(sum(r[3] for r in all_rows)),
        "lodo_cv": {"accepted": n, "true": tp, "positives": pos,
                    "precision_vs_labels": round(tp / n, 3) if n else None,
                    "recall_vs_labels": round(tp / pos, 3) if pos else None},
        "note": "Precision is against gold labels that are not exhaustive, so it is a lower bound."})
    model.meta["similarity"] = SIM_KIND["kind"]
    from src.association import ENABLED
    model.meta["stages"] = sorted(ENABLED)
    model.save(weights_path(SIM_KIND["kind"]))
    print(json.dumps({"threshold": best[0], "competition": best[1], "max_links": best[2], **model.meta}, indent=2))
    if args.report:
        for name, wt in sorted(zip(FEATURES, w), key=lambda x: -abs(x[1])):
            print(f"  {name:24s} {wt:+.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
