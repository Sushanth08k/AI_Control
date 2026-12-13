# Evaluation Datasets Layout

## Local development comparisons

The links under `output/` point to local files excluded from Git. The banking
comparison requires the private `output/banking_controls/` folder with its
labels and saved baseline snapshots. The PDF archive alone cannot recreate
those annotations. Synthetic fixtures and relationship checks live in `dev/`.

- [Five development fixtures and expected answers](dev/extraction_baseline/annotations.md)
- [Ten banking PDFs, clause labels and before/after results](../output/banking_controls/comparison.md)
- [Banking annotations in spreadsheet format](../output/banking_controls/all_checks.csv)
- [Four remaining action differences and dependency review](../output/banking_controls/action_review.md)
- [Banking relationship labels](dev/relationships/banking.csv), [synthetic policy labels](dev/relationships/synthetic.csv) and [scored relationships](../output/banking_controls/relationships.md)

Run `python -m bench.relationship_review --refresh` after refreshing the banking outputs.
The command preserves the first synthetic run. These provisional labels were authored
during development and have not received independent expert review.

The banking examples are internal development material. Keep them separate from
independently adjudicated test data. Use `python -m bench.banking_comparison` to
refresh the comparison from the four saved JSON extractions. Pass
`--archive "path/to/the/original.zip"` to rerun extraction on the annotated files.
The command checks each PDF against its stored hash before updating the current
output. The original baseline remains in `output/banking_controls/before/`.

This directory organizes independently annotated policy documents and ground-truth manifests for external research evaluation of **AI for Controls — Step 1**.

## Directory Structure

```text
datasets/
├── README.md
├── train/        # Optional development/threshold-tuning examples (never used for final reporting)
├── dev/          # Validation examples & manifest_template.json
└── test/         # Held-out independently annotated external policy documents (PDF, DOCX, TXT, MD)
```

> [!IMPORTANT]
> Keep `train`, `dev`, and `test` documents strictly separated. Never tune heuristics, regexes, or thresholds on held-out `test` documents. Do not commit confidential or proprietary documents into version control.

## Supported Categories

Every evaluation manifest should organize cases across the 8 target categories:
1. `single_section`
2. `multi_section`
3. `table_based`
4. `mixed_paragraph_and_table`
5. `cross_document`
6. `duplicate`
7. `conflicting`
8. `conditional_and_exceptional`

## Manifest Schema (`manifest.json`)

```json
{
  "dataset_type": "external_annotated",
  "cases": [
    {
      "case_id": "EXT-001",
      "split": "test",
      "category": "cross_document",
      "document_paths": ["docs/policy_a.pdf", "docs/standard_b.docx"],
      "expected_tables": 1,
      "expected_conflicts": 0,
      "expected_duplicates": 0,
      "expected_requirements": [
        {
          "expected_id": "GT-1",
          "category": "cross_document",
          "expected_text": "Full database backups must be performed every 24 hours.",
          "anchor_substring": "database backups",
          "expected_attributes": {
            "actor": "Database Administrator",
            "frequency": "every 24 hours",
            "modality": "must"
          },
          "expected_source_substrings": [
            "The Database Administrator is responsible for maintaining database backups.",
            "Full database backups must be performed every 24 hours."
          ],
          "expected_provenance": [
            {"attribute": "actor", "document_name": "policy_a.pdf", "section": "2.1"},
            {"attribute": "frequency", "document_name": "standard_b.docx", "section": "4.2"}
          ],
          "expected_review_required": false
        }
      ],
      "expected_fragment_relations": [],
      "expected_dependencies": []
    }
  ]
}
```

## Running Evaluation on External Policy Documents

### CLI
```powershell
python cli.py --evaluate path\to\manifest.json --split test -o eval_report.json
```

### Python API
```python
from src.graph_evaluation import run_external_evaluation

report = run_external_evaluation("path/to/manifest.json", split="test")
print(report.model_dump_json(indent=2))
```
