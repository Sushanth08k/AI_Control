# Human Annotation Guide — Step 3 Control Evaluation

## Purpose
This guide defines the protocol for blind human annotation of control evaluation cases exported via `bench/annotation/export_sheets.py`.

## Blindness Rules
- Annotators receive **only**: `case_id`, `split`, `control_family`, `entity_id`, `requirement_text`, and `evidence_excerpts`.
- System verdicts, `gold_verdict`, and `fault_type` metadata are stripped at export time.

## Verdict Definitions
- **PASS**: All required obligations are satisfied by valid, non-expired, non-contradictory evidence (or a valid, non-expired exception defeater applies).
- **FAIL**: At least one required obligation is explicitly violated by complete/authoritative evidence, OR an exception is expired/unapproved and the base obligation is violated.
- **INCONCLUSIVE**: Evidence is missing from an incomplete/unknown-coverage source, contradictory across required aspects, or an email/ticket contains only an `ACKNOWLEDGEMENT` (e.g., "received, will review") rather than an explicit `APPROVAL`.

## Inter-Annotator Agreement
Use `compute_cohens_kappa(labels_a, labels_b)` in `bench/annotation/export_sheets.py` to report Cohen's $\kappa$ across double-annotated samples.
