# Human Annotation Guide — Control Extraction & Evaluation

## 1. Scope & Terminology
This guide defines the annotation protocol for **control documents** and **evidence cases** in the AI for Controls benchmark (`bench/annotation/`).

## 2. Blindness Rules
- Annotators receive **only** raw control document excerpts / evidence excerpts, requirement text, and IDs.
- System outputs, model confidence scores, and generator fault metadata are stripped at export time.
- Partner-provided control document labels are marked `"provisional"` until two independent human annotators complete adjudication.

## 3. Stage 1 Control Requirement Annotation Schema
- **Fields**: `actor`, `modality` (`must`, `must_not`, `should`, `may`, `unknown`), `action`, `object`, `scope`, `frequency`, `deadline`, `condition`, `exception`, `approval_requirement`, `evidence_requirement`.
- **Fragment-to-Anchor Links**: Map each supporting fragment (`qualifier`, `exception`, `table_row`, `definition`, `anaphora`, `cross_document`) to its governing anchor obligation, or mark `UNRESOLVED` if no valid anchor exists.
- **Metadata & Version Chain**: `version`, `effective_date`, `status` (`active`, `draft`, `superseded`, `archived`), `applicable_scope`, and `supersedes` target.
- **Dependency Edges & Conflicts**: Directed relation (`EXCEPTION_TO`, `PREREQUISITE_OF`, `CONSTRAINS`, `MODIFIES`, `DEPENDS_ON`, `CONFLICTS_WITH`, `DUPLICATES`).

### Ambiguous Case Rules
1. **Inherited Actors**: If a section role heading or preceding clause supplies the actor, record the inherited actor and flag `actor_inherited=true`.
2. **Table Rows**: Each row with an obligation parameter (e.g., retention tier, review frequency) is a distinct requirement; never merge rows.
3. **Implicit Obligations**: Sentences without modal verbs in normative tables are marked `modality=unknown` unless a referencing lead-in sentence supplies the modality.

## 4. Step 3 Evidence Case Verdict Rules
- **PASS**: All required aspects (`DATA`, `LOG`, `PROOF`, etc.) are satisfied by valid, non-expired, non-contradictory evidence (or a valid, non-expired exception defeater applies).
- **FAIL**: At least one required obligation is violated in a `complete`-coverage source, or an exception is expired/unapproved while the base obligation is violated.
- **INCONCLUSIVE**: Required evidence is missing from a `partial`/`unknown`-coverage source, contradictory across sources, or consists only of an `ACKNOWLEDGEMENT` or `CONDITIONAL_CONSENT` rather than an explicit `APPROVAL`.

## 5. Inter-Annotator Agreement
Use `compute_cohens_kappa(labels_a, labels_b)` in `bench/annotation/export_sheets.py` to compute per-field and verdict Cohen's $\kappa$ after double annotation and adjudication.
