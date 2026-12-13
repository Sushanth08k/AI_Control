"""Compare source-based schedule labels with local semantic suggestions."""
import csv
from pathlib import Path

from src.pipeline import ControlExtractionPipeline


def main():
    root = Path(__file__).resolve().parents[1]
    data = root / "datasets/dev/semantic_retrieval"
    out = root / "output/semantic_retrieval"
    out.mkdir(parents=True, exist_ok=True)
    engine = ControlExtractionPipeline()
    if engine.embedding_provider is None:
        raise RuntimeError("This benchmark requires the local MiniLM model.")
    result = engine.run_bytes_batch([(p.read_bytes(), p.name) for p in sorted(data.glob("*.txt"))])
    (out / "extraction.json").write_text(result.model_dump_json(indent=2), encoding="utf8")
    suggestions = [r for r in result.fragment_relationships if r.retrieval_rank]
    for link in suggestions:
        assert link.source_reference.document_id == link.target_reference.document_id
        assert link.review_required != link.resolved
    lines = ["# Cross-section retrieval", "",
             "Two synthetic development policies were uploaded together. A hit means the expected "
             "anchor ranked first. An abstention is correct only when the label is empty. "
             "Applied schedules change the frequency. Review candidates remain unresolved.", "",
             "[Expected anchors](../../datasets/dev/semantic_retrieval/checks.csv) · [Full trace](extraction.json)", "",
             "| Document | Supporting text | First suggestion | Similarity | Result |",
             "|---|---|---|---|---|"]
    with (data / "checks.csv").open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["file"], row["support"])
            found = [s for s in result.fragments if (s.document_name, s.text) == key]
            top = next((r for r in suggestions if r.retrieval_rank == 1
                        and (r.source_reference.document_name, r.source_reference.text) == key), None)
            actual = top.target_reference.text if top else ""
            status = ("Inspect fragment" if len(found) != 1 else "Mismatch" if actual != row["expected_anchor"]
                      else "Applied" if top and top.resolved else "Review" if top else "Correct abstention")
            score = top.semantic_similarity if top else "—"
            lines.append(f"| {key[0]} | {key[1]} | {actual or 'None'} | {score} | {status} |")
    (out / "review.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
