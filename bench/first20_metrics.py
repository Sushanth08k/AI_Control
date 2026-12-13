"""Development metrics for the original two batches only."""
import re
import csv
from collections import Counter, defaultdict
import networkx as nx
from bench.first20_sources import batches, read, out
from bench.banking_comparison import evaluate


def norm(s):
    return " ".join(re.findall(r"\w+", (s or "").lower()))


def contains(text, phrase):
    return bool(norm(phrase)) and f" {norm(phrase)} " in f" {norm(text)} "


def ratio(x, n):
    return f"{x}/{n} ({x/n:.2%})" if n else "N/A"


def pr(label, tp, n, m):
    return f"| {label} | {tp} | {n} | {m} | {ratio(tp,n)} | {ratio(tp,m)} | {2*tp/(n+m):.2%} |"


def main(include_four=False):
    from src.models import ExtractionResult
    from src.evaluation.compiler import RequirementIRCompiler
    from src.evaluation.ir import RequirementIR
    from src.evaluation.evaluator import ControlEvaluator
    dest = out.parent/"combined" if include_four else out
    dest.mkdir(exist_ok=True)
    inputs = [(1,batches[0][0],batches[0][0]),(2,batches[1][0],batches[1][0]/"updated")]
    pages = read(out/"pages.json")
    if include_four:
        fourth = out.parent/"batch4"
        inputs.append((4,fourth,fourth))
        pages.update(read(fourth/"pages.json"))
    expected_audit = []
    readiness = Counter()
    for page in pages.values():
        page["reference"] = re.sub(r"POL-[\w-]+ \| [^\r\n]*\| Internal\s+Page \d+", " ", page["reference"])
        page["blocks"] = [b for b in page["blocks"] if not re.search(r"\| Internal Page \d+$", b)]
    metrics, audit, flags = [], [], []
    totals = Counter()
    fields = defaultdict(Counter)
    for i, folder, run in inputs:
        labels = read(folder/"labels.json")
        labels = labels.get("clauses") or labels["rows"]
        result = read(run/"extraction.json")
        typed = ExtractionResult.model_validate(result)
        compiled = RequirementIRCompiler().compile_all(typed.requirements, typed.dependencies)
        assert len(compiled) == len(typed.requirements)
        for item in compiled:
            RequirementIR.model_validate_json(item.model_dump_json())
            readiness[ControlEvaluator().evaluate(item,"NO_EVIDENCE",[],as_of="2026-12-13").verdict.value] += 1
        counts, _ = evaluate([], result)
        c = Counter(review=counts["flagged"], repeated=counts["repeated"])
        rules = result["requirements"]
        grid, detected = set(), set()
        for meta in result["policy_metadata_list"]:
            name = meta["document_name"]
            ref = " ".join(pages[name]["reference"].split())
            cover = ref.split("1. Purpose")[0]
            parts = re.split(r"(Document ID|Version|Document Owner|Applicable To|Classification|Effective Date|Review Cycle):",cover)
            assert len(parts)==15, name
            values = dict(zip(parts[1::2], parts[2::2]))
            for field, expected in zip(("document_id","policy_name","version","effective_date"),
                                       (values["Document ID"],parts[0],values["Version"],values["Effective Date"])):
                c["metadata"] += norm(meta[field]) == norm(expected)
            grid.update((name.split("_")[0],norm(k),norm(v)) for k,v in values.items())
        for t in result["tables"]:
            k, doc = t["headers"]
            detected.add((doc,norm(k),norm(doc)))
            detected.update((doc,norm(x[k]),norm(x[doc])) for x in t["rows"])
        c.update(grid=len(grid),tables=len(detected),cells=len(grid & detected))
        refs = {(l["file"],str(l["section"]),norm(l["quote"])) for l in labels if l["actions"]!="-"}
        c["sources"] = len(refs)
        discovered, membership = set(), set()
        for file, sec, quote in refs:
            c["text"] += contains(" ".join(pages[file]["blocks"]),quote)
            c["poppler"] += contains(pages[file]["reference"],quote)
        sections = {s["section_id"]:s["number"] for s in result["sections"]}
        def matches(file,sec,quote,f):
            return (file == f["document_name"] and sec == str(f.get("section_number",f.get("section")))
                    and (norm(f["text"]) == quote or
                         (len(norm(f["text"]).split())>=4 and contains(quote,f["text"]))))
        for f in result["fragments"]:
            key = next((x for x in sorted(refs) if matches(*x,f)),None)
            key = key or (f["document_name"],str(f["section_number"]),norm(f["text"]))
            discovered.add(key)
            if str(sections.get(f["section_id"])) == str(f["section_number"]):
                membership.add(key)
        c.update(pred_frag=len(discovered),frag=len(discovered & refs),context=len(membership & refs),
                 pred_context=len(membership))
        graph = nx.Graph()
        for j,l in enumerate(labels):
            if l["actions"]=="-":
                continue
            candidates = [q for q in rules if matches(l["file"],str(l["section"]),norm(l["quote"]),q["source_fragments"][0])
                          and (not l.get("target") or contains(q["requirement_text"],l["target"]))]
            for k,expected in l.get("fields",{}).items():
                values = [q[k] for q in candidates if q[k]]
                fields[k].update(expected=1,predicted=len(values),tp=int(any(norm(v)==norm(expected) for v in values)))
            for action in l["actions"].split("+"):
                c["expected"] += 1
                modal = {"!":"must_not","?":"may"}.get(action[0],"must")
                for q in candidates:
                    lemma = norm(q["action_lemma"]).replace("back up","backup")
                    if q["modality"]==modal and all(contains(lemma,v) for v in action.lstrip("!?").split("/")):
                        graph.add_edge((j,action),q["requirement_id"])
        linked = {key:value for a,b in nx.max_weight_matching(graph,maxcardinality=True)
                  for key,value in [(a,b) if isinstance(a,str) else (b,a)]}
        c.update(output=len(rules),tp=len(linked))
        inverse = {v:k for k,v in linked.items()}
        for j,l in enumerate(labels):
            if l["actions"] != "-":
                for action in l["actions"].split("+"):
                    expected_audit.append([i,l["file"],l["section"],l["quote"],l.get("target",""),
                                           action,inverse.get((j,action),"")])
        if i == 4:
            core = [q for q in rules if str(q["source_fragments"][0]["section"]) in list("345678")]
            metrics.append(pr("Batch 4 controls only",sum(q["requirement_id"] in linked for q in core),
                              len(core),sum(len(l["actions"].split("+")) for l in labels if int(l["section"])<=8)))
        for q in rules:
            ref = q["source_fragments"][0]
            citation = contains(pages[ref["document_name"]]["reference"],ref["text"])
            c["ref"] += citation
            key = linked.get(q["requirement_id"])
            ok = key is not None
            c["caught"] += int(not ok and q["review_required"])
            error = q["confidence"]-int(ok)
            flags.append((min(9,int(q["confidence"]*10)),error))
            audit.append([i,ref["document_name"],q["requirement_id"],q["requirement_text"],q["action_lemma"],
                          q["modality"],q["confidence"],q["review_required"],citation,ok,
                          labels[key[0]]["quote"] if ok else ""])
        metrics.extend([pr(f"Batch {i} passages",c["frag"],c["pred_frag"],c["sources"]),
                        pr(f"Batch {i} action + modality",c["tp"],c["output"],c["expected"])])
        totals.update(c)
    c = totals
    n = c["output"]
    bins = defaultdict(list)
    for bucket, error in flags:
        bins[bucket].append(error)
    ece = sum(abs(sum(vals)) for vals in bins.values())/n
    brier = sum(e*e for _,e in flags)/n
    with (dest/"expected.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.writer(f)
        w.writerow(["Batch","File","Section","Quote","Target","Expected","Matched ID"])
        w.writerows(expected_audit)
    with (dest/"audit.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.writer(f)
        w.writerow("Batch File ID Requirement Action Modality Confidence Review Cited Matched Expected_source".split())
        w.writerows(audit)
    report = ["# First 20 banking policies | development evaluation","",
              "[Prediction audit](audit.csv) · [Readiness](readiness.json) · [Database trace](database.json) · [File evidence trace](pilot.json)","",
              "The comparison strips recurring policy footers and page numbers. The combined scorer treats back up and backup as equivalent. "
              "The earlier Batch 1 action scorer counted those as different. Field scores normalize punctuation and use one match per label.","",
              "| Measure | TP | Predicted | Expected | Precision | Recall | F1 |",
              "|---|---:|---:|---:|---:|---:|---:|",*metrics,
              pr("Candidate source passages",c["frag"],c["pred_frag"],c["sources"]),
              pr("Requirements (action + modality)",c["tp"],n,c["expected"]),
              pr("Section membership proxy",c["context"],c["pred_context"],c["sources"]),
              pr("Metadata grid key/value pairs",c["cells"],c["tables"],c["grid"]),
              *[pr("Selected field "+k,v["tp"],v["predicted"],v["expected"]) for k,v in fields.items()],
              "", "## Scope and limitations","",
              f"- Source passage coverage in parsed text {ratio(c['text'],c['sources'])}. Independent Poppler match {ratio(c['poppler'],c['sources'])}. "
              f"Metadata {ratio(c['metadata'],4*len(pages))} for ID, title, version and effective date. Grid scoring includes two-column covers only.",
              f"- Primary citation text found in the indicated PDF {ratio(c['ref'],n)}. This does not prove the extracted fields are supported.",
              f"- Review rate {ratio(c['review'],n)}. Review captured {ratio(c['caught'],n-c['tp'])} unmatched predictions. "
              f"ECE {ece:.4f} (10 equal bins), Brier score {brier:.4f}. Correctness here means a matched action and modality only.",
              f"- Repeated wording groups {c['repeated']}. Pairwise deduplication, false merges, version leakage and cross-document F1 need separately labeled examples.",
              "- Source units collapse identical quotations in one file and section. Predictions require a matching source or an excerpt of at least four words. "
              "Action matching uses one-to-one maximum matching with the labeled target, lemma and modality. Unmarked duties count as mandatory. "
              "Shared roles and governance are included. These are development results.",
              "- Selected attributes use Batch 1 labels only. Every populated candidate counts as a prediction. "
              "No complete canonical reconstruction labels, independent unsupported-field judgments, full association/edge gold graph or logical equivalence labels are available.",
              "- [Selected dependency and exception checks](../banking_controls/relationships.md). These do not establish full graph precision or recall.",""]
    report[0] = f"# {len(pages)} banking policies | extraction metrics"
    report[2] = "[Predictions](audit.csv) · [Expected actions and misses](expected.csv)"
    report.extend(["## Evaluation readiness", "", f"{n} compiled records passed schema validation. No-evidence verdict counts {dict(readiness)}.", ""])
    if include_four:
        report.extend(["Batch 4 has nine PDFs. Batch 3 is excluded. The first 20 documents were used for development. "
                       "The nine additional documents have provisional first-run labels. The combined measures are micro-averaged. "
                       "The earlier database and file pilots cover selected controls from Batch 1 only.", ""])
    (dest/"review.md").write_text("\n".join(report),encoding="utf8")
    print("\n".join(report[6:25]))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-four", action="store_true")
    main(parser.parse_args().include_four)

