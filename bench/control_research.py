"""Re-score the frozen Control_Documents run. No extraction or network access."""
import argparse
import csv
import hashlib
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import pymupdf

from src.models import ExtractionResult
from src.evaluation.compiler import RequirementIRCompiler
from src.evaluation.ir import RequirementIR


def norm(value):
    return " ".join(re.findall(r"\w+", (value or "").lower()))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pr(tp, predicted, expected):
    return dict(tp=tp, predicted=predicted, expected=expected,
                precision=tp / predicted, recall=tp / expected, f1=2 * tp / (predicted + expected))


def ratio(n, d):
    return dict(count=n, total=d, rate=n / d)


def grid(page):
    """Read this corpus's shaded headers, ruled rows and split-page continuations."""
    items = [item for drawing in page.get_drawings() for item in drawing["items"]]
    vertical = defaultdict(set)
    horizontal = set()
    for kind, start, end in items:
        if kind == "l" and start.x == end.x:
            vertical[tuple(sorted((round(start.y, 2), round(end.y, 2))))].add(round(start.x, 2))
        elif kind == "l":
            horizontal.add(round(start.y, 2))
    for kind, rect, _ in items:
        if kind != "re":
            continue
        top = round(rect.y0, 2)
        bottom, columns = next((b, xs) for (t, b), xs in vertical.items() if t == top)
        for (t, b), xs in sorted(vertical.items()):
            if abs(t - bottom) < .1 and xs == columns:
                bottom = b
        xs = sorted(columns)
        ys = sorted(y for y in horizontal if top <= y <= bottom)
        rows = [[norm(page.get_textbox((x1, y1, x2, y2))) for x1, x2 in zip(xs, xs[1:])]
                for y1, y2 in zip(ys, ys[1:])]
        assert len(rows) >= 2 and all(rows[0]), (page.number, rows)
        yield rows


def parse_checks(result, archive, path):
    pages, hashes, metadata = {}, {}, []
    ref, predicted = {}, {}
    for policy in result["policy_metadata_list"]:
        name = policy["document_name"]
        data = archive.read("Control_Documents/" + name)
        hashes[name] = digest(data)
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            cover = " ".join(pdf[0].get_text().split())
            expected = {"policy_name": cover.split("|")[1].strip()}
            for key, left, right in [
                ("document_id", "Document ID:", "Version:"),
                ("version", "Version:", "Document Owner:"),
                ("effective_date", "Effective Date:", "Review Cycle:"),
                ("department", "Document Owner:", "Applicable To:"),
                ("applicable_scope", "Applicable To:", "Classification:"),
            ]:
                expected[key] = cover.partition(left)[2].partition(right)[0].strip()
            for key, val in expected.items():
                assert val
                metadata.append(dict(file=name, field=key, expected=val, actual=policy[key],
                                     match=norm(val) == norm(policy[key])))
            for page in pdf:
                pages[name, page.number + 1] = norm(page.get_text())
                for rows in grid(page):
                    key = (name, tuple(rows[0]))
                    ref.setdefault(key, rows[:1]).extend(rows[1:])
    assert len(hashes) == len(set(hashes.values())) == 10
    for table in result["tables"]:
        headers = table["headers"]
        key = (table["document_name"], tuple(map(norm, headers)))
        predicted.setdefault(key, [list(key[1])]).extend(
            [[norm(row.get(h)) for h in headers] for row in table["rows"]])
    cells = []
    for key in sorted(set(ref) | set(predicted)):
        for i in range(max(len(ref.get(key, [])), len(predicted.get(key, [])))):
            for j, header in enumerate(key[1]):
                def value(tables):
                    return tables[key][i][j] if i < len(tables.get(key, [])) else None
                cells.append(dict(file=key[0], table=" | ".join(key[1]), row=i, column=header,
                                  expected=value(ref), actual=value(predicted), match=value(ref) == value(predicted)))
    write_csv(path / "cells.csv", cells)
    write_csv(path / "metadata.csv", metadata)
    return pages, hashes, dict(
        tables=pr(len(ref.keys() & predicted.keys()), len(predicted), len(ref)),
        cells=pr(sum(x["match"] for x in cells), sum(x["actual"] is not None for x in cells),
                 sum(x["expected"] is not None for x in cells)),
        metadata=ratio(sum(x["match"] for x in metadata), len(metadata)))


def matches(source, label):
    if (source["document_name"], source["page"]) != (label["file"], int(label["page"])):
        return False
    t, s = norm(source["text"]), norm(label["sentence"])
    return (t == s or (len(t.split()) >= 4 and f" {t} " in f" {s} ") or f" {s} " in f" {t} ")


def bootstrap(counts):
    rng = random.Random(20261213)
    samples = defaultdict(list)
    docs = list(counts.values())
    for _ in range(10000):
        n, correct, hits, predicted, expected = map(sum, zip(*rng.choices(docs, k=len(docs))))
        samples["primary"].append(correct / n)
        samples["multi_f1"].append(2 * hits / (predicted + expected))
    return {key: [sorted(values)[i] for i in (249, 9749)] for key, values in samples.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--folder", type=Path, default=Path("output/control_documents"))
    args = parser.parse_args()
    root = args.folder
    path = root / "research"
    path.mkdir(exist_ok=True)
    data = (root / "extraction.json").read_bytes()
    result = json.loads(data)
    reference = root / "reference_v2.csv"
    with reference.open(encoding="utf-8-sig") as stream:
        labels = list(csv.DictReader(stream))
    with zipfile.ZipFile(args.archive) as archive:
        pages, hashes, metrics = parse_checks(result, archive, path)
    assert len(labels) == 271 and len({x["sentence"] for x in labels}) == 271
    assert {x["file"] for x in labels} == set(hashes)
    metrics["hashes"] = dict(hashes, extraction=digest(data), reference=digest(reference.read_bytes()))
    qs = result["requirements"]
    assert len(set(q["requirement_id"] for q in qs)) == len(qs)
    groups = defaultdict(list)
    excluded = []
    for q in qs:
        f = q["source_fragments"][0]
        ids = [l["source_id"] for l in labels if matches(f, l)]
        assert len(ids) <= 1, (q["requirement_id"], ids)
        if ids:
            groups[ids[0]].append(q)
        else:
            excluded.append(dict(id=q["requirement_id"], file=f["document_name"], source=f["text"]))
    write_csv(path / "outside_scope.csv", excluded)
    counts = defaultdict(lambda: [0] * 5)
    audit, calibration = [], []
    for l in labels:
        group = groups[l["source_id"]]
        q = group[0] if group else {}
        expected = Counter(l["actions"].split("|"))
        actual = Counter(x["modality"] + ":" + (x["action_lemma"] or "") for x in group)
        hits = (expected & actual).total()
        action = l["primary_action"] in norm(q.get("action_lemma")).split()
        modal = q.get("modality") == l["modality"]
        correct = action and modal
        if q:
            calibration.append((q["confidence"], int(correct)))
        values = [1, int(correct), hits, len(group), expected.total()]
        row = counts[l["file"]]
        for i, value in enumerate(values):
            row[i] += value
        audit.append(dict(**l, primary_id=q.get("requirement_id"), action_match=action,
                          modal_match=modal, primary_match=correct,
                          source_present=norm(l["sentence"]) in pages[l["file"], int(l["page"])],
                          wording_match=norm(l["sentence"]) == norm(q.get("requirement_text")),
                          full_action_set=actual == expected, hits=hits,
                          predicted="|".join(actual.elements()),
                          ids="|".join(x["requirement_id"] for x in group)))
    write_csv(path / "sentences.csv", audit)
    # Reviewers see the source pages without predictions or proposed labels.
    with zipfile.ZipFile(args.archive) as archive:
        blank = []
        for name in sorted(hashes):
            with pymupdf.open(stream=archive.read("Control_Documents/" + name), filetype="pdf") as pdf:
                for page in pdf:
                    for block in page.get_text("blocks"):
                        blank.append(dict(file=name, page=page.number+1, block=block[5],
                                          text=block[4].strip(), obligation_id="", role="", action="",
                                          modality="", actor="", object="", condition="", deadline="",
                                          exception="", related_ids="", duplicate_group="", notes=""))
    write_csv(path / "blind_template.csv", blank)
    write_csv(path / "documents.csv", [
        dict(file=name, sentences=n, correct=c, primary_accuracy=c/n, **pr(h, p, e))
        for name, (n, c, h, p, e) in counts.items()])
    n, correct, hits, predicted, expected = map(sum, zip(*counts.values()))
    metrics.update(primary=pr(correct, len(calibration), n), multi=pr(hits, predicted, expected),
                   excluded=len(excluded), bootstrap95=bootstrap(counts))
    for field in ("action_match", "modal_match", "source_present", "wording_match", "full_action_set"):
        metrics[field] = ratio(sum(x[field] for x in audit), n)
    metrics["candidate_coverage"] = ratio(sum(any(matches(f, l) for f in result["fragments"])
                                              for l in labels), n)
    bins = defaultdict(list)
    for confidence, label in calibration:
        bins[min(9, int(confidence * 10))].append(confidence - label)
    metrics["ece"] = sum(abs(sum(v)) for v in bins.values()) / len(calibration)
    for field in ("action_match", "modal_match"):
        metrics["primary_" + field] = pr(metrics[field]["count"], len(calibration), n)
    metrics["macro_f1"] = sum(2*h/(p+e) for _, _, h, p, e in counts.values()) / len(counts)
    metrics["brier"] = sum((x-y)**2 for x, y in calibration) / len(calibration)
    refs = [q["source_fragments"][0] for q in qs]
    metrics["citation"] = ratio(sum(bool(norm(f["text"])) and norm(f["text"]) in
                                    pages.get((f["document_name"], f["page"]), "") for f in refs), len(qs))
    metrics["mixed_docs"] = sum(len({f["document_id"] for f in q["source_fragments"]}) > 1 for q in qs)
    typed = ExtractionResult.model_validate(result)
    compiled = RequirementIRCompiler().compile_all(typed.requirements, typed.dependencies)
    assert len(compiled) == len(qs)
    metrics["schema"] = ratio(sum(bool(RequirementIR.model_validate_json(i.model_dump_json()))
                                  for i in compiled), len(qs))
    (path / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
    print(json.dumps({k: v for k, v in metrics.items() if k != "hashes"}, indent=2))


if __name__ == "__main__":
    main()
