# Evaluation Metrics Specification (`bench/metrics.py`)

All metrics below are computed deterministically and reported separately for **generated** control document libraries / fault-injection cases and **partner-provided** control documents / scenarios.

## M-A: Control Requirement Extraction
- **Strict Field Match**: Case-insensitive, whitespace-normalized exact equality between predicted and gold field values across `{actor, modality, action, object, scope, frequency, deadline, condition, exception, approval_requirement, evidence_requirement}`.
- **Soft Field Match**: Token-level Jaccard overlap $\ge 0.50$ after lowercasing and punctuation stripping.
- **Per-Field Precision, Recall, F1**: Computed over matched requirements (paired to gold by maximum token F1 / clause alignment).
- **Requirement-Level F1**: A requirement is strictly correct if all non-empty gold key fields (`actor`, `modality`, `action`, `object`, `scope`) match under soft match (or strict match where reported).
- **Exact-Quote Anchoring Rate**: Fraction of extracted requirements whose source fragment text appears verbatim in the source control document.

## M-B: Fragment-to-Anchor Association
- **Fragment-to-Anchor Accuracy**: Fraction of non-anchor fragments linked to the exact gold anchor requirement.
- **False-Attachment Rate**: Fraction of non-anchor fragments attached to an incorrect anchor.
- **Unresolved Rate & Unresolved-Correctly Rate**: Overall fraction left unresolved, and fraction of truly anchorless fragments that are correctly left unresolved instead of forced onto a wrong anchor.
- **Per-Category Breakdown**: Reported for `qualifier`, `exception`, `table_row`, `definition`, `anaphora`, and `cross_document`.

## M-C: Metadata, Versioning & Cross-Document Hygiene
- **Metadata Field Accuracy & Completeness**: Accuracy over `document_id`, `version`, `effective_date`, `status`, `applicable_scope`.
- **Version-Chain & Supersession Accuracy**: Precision/recall on `(new_doc -> SUPERSEDES -> old_doc)` links.
- **Superseded Leakage Rate**: Fraction of active output requirements originating from `superseded` or `archived` control documents.
- **False Cross-Document Merge Rate**: Fraction of requirements from distinct scopes/documents erroneously merged.
- **Cross-Document Conflict & Duplicate P/R**: Precision and recall of detected `CONFLICTS_WITH` and `DUPLICATES` pairs.

## M-D: Graphs (Context & Requirement Dependency)
- **Dependency Edge P / R / F1**: Micro and per-edge-type (`EXCEPTION_TO`, `PREREQUISITE_OF`, `CONSTRAINS`, `MODIFIES`, `DEPENDS_ON`, `CONFLICTS_WITH`, `DUPLICATES`).
- **Spurious-Edge Rate**: Fraction of predicted dependency edges connecting unrelated control requirements.
- **Redundant Edges & Provenance Completeness**: Fraction of duplicate edges and fraction of edges carrying valid source provenance.

## M-E: Calibrated Confidence & Review Queue
- **Expected Calibration Error (ECE)**: 10-bin ECE comparing predicted requirement confidence $\hat{p}$ against empirical soft requirement accuracy.
- **AUROC**: Area under the ROC curve of confidence for separating incorrect requirements from correct ones.
- **Review-Queue Curve**: Fraction of erroneous requirements captured as a function of the fraction of requirements routed to human review (`review_required` / sorted ascending by confidence), plus precision of the review flag.

## M-F: End-to-End Verdicts
- **Verdict Accuracy & Macro-F1** over `{PASS, FAIL, INCONCLUSIVE}`.
- **False-PASS Rate**: Fraction of non-PASS cases predicted as `PASS`.
- **INCONCLUSIVE Precision & Recall**: Abstention quality on missing/partial/conflicting cases.
- **Acknowledgement-as-Approval & Conditional-Consent Error Rates**: Fraction of `acknowledgement_only` or `conditional_consent` cases predicted as `PASS`.
- **Evidence-Request P / R** and **Explanation Sufficiency / Necessity**.

## M-G: Error Propagation
- Verdict accuracy and false-PASS rate under increasing injected Stage 1 error rates ($0\%, 10\%, 20\%, 30\%, 40\%$), with and without the `ExtractionSensitivityAnalyzer` review flag, plus fraction of wrong verdicts traced to a flagged extraction error.

## M-H: Cost & Statistical Significance
- Wall-clock latency (ms), LLM input/output tokens, and USD cost per control document or evaluation case.
- **Bootstrap 95% Confidence Intervals**: 1,000-sample percentile bootstrap **resampling by library or control document** (never by individual item).
- **Paired Significance**: McNemar's test / paired bootstrap against `S0`.
