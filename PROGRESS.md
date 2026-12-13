# Project Progress — AI for Controls

## Overall Pipeline Status

| Stage | Description | Status |
| :--- | :--- | :--- |
| **Step 1** | **Control Definition / Document Extraction & Dependency Graph** | **Completed & Verified** |
| **Step 2** | Control Action | Not Started (Future Stage) |
| **Step 3** | **Control Evaluation (PASS / FAIL / INCONCLUSIVE)** | **In Progress — Gemini integration verification pending** |

---

## Stage 1 Milestones Completed

- [x] **Stage A (`src/parser.py`)**: PDF, DOCX, TXT, Markdown parsing with section hierarchy, tables, lists, page numbers, and OCR fallback.
- [x] **Stage B (`src/fragment_extractor.py`)**: Hybrid NLP fragment discovery, modality (`must`, `should`, `may`, `must_not`), actor/role-heading inheritance, retention, approval, evidence, and action extraction.
- [x] **Stage C (`src/context_graph.py`)**: NetworkX context graph with typed nodes and relationships.
- [x] **Stage D (`src/associator.py`)**: Multi-signal cross-section association with compatibility guards.
- [x] **Stage E (`src/reconstructor.py`)**: Anchor-based requirement reconstruction with calibrated `ConfidenceBreakdown`.
- [x] **Stage F (`src/validator.py`)**: Document completeness validation (`ExtractionStatus`) and manual review flagging.
- [x] **Stage G (`src/dependency_graph.py`)**: Separate Requirement Dependency Graph (`DEPENDS_ON`, `PREREQUISITE_OF`, `CONSTRAINS`, `EXCEPTION_TO`, `MODIFIES`, `CONFLICTS_WITH`, `DUPLICATES`).
- [x] **Cross-Cutting Enhancement 1 (`src/policy_metadata.py`)**: Pre-Stage-1 Policy Metadata Management, version tracking, superseding, and manual overrides.
- [x] **Cross-Cutting Enhancement 2 (`src/taxonomy.py`)**: Versioned Domain Taxonomy, hybrid lexical + modular embedding normalization, contextual disambiguation, and human review.
- [x] **Cross-Cutting Enhancement 3 (`src/graph_evaluation.py`, `src/experiments.py`)**: Independent Context Graph & Requirement Graph quality evaluation (precision, recall, F1, redundancy, provenance, Precision@K/Recall@K/MRR) and reproducible benchmark experiments.

---

## Stage 2 Milestones Completed

- [x] **Catalog & Models (`src/catalog/models.py`, `src/catalog/catalog_store.py`)**: Empty-start centralized registry with `DataSourceDescriptor`, version history, and zero stored credentials.
- [x] **Modular Connectors (`src/catalog/connectors.py`)**: `SQLiteConnector`, `RestAPIConnector`, `FileRepositoryConnector`, and `LogPlatformConnector`.
- [x] **Schema Diff & Provenance (`src/catalog/schema_diff.py`, `src/catalog/discovery_engine.py`)**: Fault-isolated discovery, table/column/type/constraint change detection, provenance records, and Stage 1 ERS traceability.
- [x] **Synthetic Banking Environment (`src/catalog/synthetic_banking.py`)**: 5 independent simulated sources (Vulnerability DB, Remediation Ticket DB, Exception Approval API, Activity Log Source, Document Repository).
- [x] **FastAPI & Streamlit (`api.py`, `app.py`)**: RBAC-protected REST API and Stage 2 UI tabs.
- [x] **Evaluation Metrics (`src/catalog/metrics.py`)**: Separated completeness, precision/recall, latency, availability, and provenance metrics.

---

## Step 3 Milestones (Control Evaluation & Explainability)

- [x] **Normalization & Data Quality (`src/evaluation/normalize.py`, `src/evaluation/data_quality.py`)**: Deterministic normalization of durations, frequencies, thresholds, per-tier retention maps, `ModalityType.UNKNOWN` (`is_evaluable=False`), and test-record filtering (`test-*`, `view_test*`, `restart_test*`, `test_dup_policy*`).
- [x] **Multi-Aspect Planner & IR Compiler (`src/evaluation/aspects.py`, `src/evaluation/ir.py`, `src/evaluation/compiler.py`)**: Decomposes requirements into `DATA`, `LOG`, `PROOF`, `PROCEDURE`, and `ATTESTATION` needs with `ExceptionDefeater` rules.
- [x] **Evidence & Speech-Act Grounding (`src/evaluation/evidence.py`, `src/evaluation/speech_acts.py`)**: Quoted-reply stripping and `APPROVAL` vs `ACKNOWLEDGEMENT` vs `CONDITIONAL_CONSENT` classification (`rules`, `nli`, `llm`, `hybrid`).
- [x] **Coverage & Schema Binding (`src/evaluation/coverage.py`, `src/evaluation/binder.py`)**: Distinguishes complete-coverage violations (`FAIL`) from partial/unknown coverage (`INCONCLUSIVE`).
- [x] **Governed Multi-Agent & Deterministic Evaluator (`src/evaluation/agents/`, `src/evaluation/evaluator.py`, `src/evaluation/explain.py`, `src/evaluation/sensitivity.py`)**: Variant `M4` (read-only SQL/Document agents + critic + prompt-hash cache + audit log) and non-agentic `M1` baseline, Strong Kleene deterministic adjudicator, minimal proof cores, counterfactual flip sets, and extraction sensitivity analysis.
- [x] **Benchmark, CLI & UI (`bench/`, `cli.py evaluate`, `app.py`)**: Disjoint `dev`/`test` fault-injection benchmark (`M0`, `M1`, `M3`, `M4`, ablations), blind annotation export + Cohen's $\kappa$, CLI `evaluate` subcommand, and Streamlit **Step 3: Control Evaluation** tab.
- [ ] **Gemini-backed M4 and final verification**: Live Gemini integration, structured-output validation, safe failure behavior, usage reporting, and complete regression verification remain pending. A passing mocked API test does not constitute a live API smoke test or Step 3 completion.

### Known Limitations
- M1 remains deterministic and makes no external API calls. M4 selects Google Gemini for document interpretation, cross-source diagnostics, and genuinely ambiguous schema binding; it requires `GEMINI_API_KEY` and uses `GEMINI_MODEL` or `gemini-3.8-flash`.
- Missing credentials or failed/invalid Gemini operations are reported and do not produce model-derived evidence. SQL query construction, log extraction, date arithmetic, evidence governance, and final verdict calculation remain deterministic. `CachedLLMClient` is retained for explicit benchmark/test use and is not an M4 fallback.
- Step 3 remains in progress until the live smoke test and full verification are completed; the live smoke test is opt-in.
- Partner-provided test data (`ai_controls_unstructured_sample_evidence/`, `bank_core.db`, `bank_archive.db`) is kept strictly separate from generated fault-injection benchmark cases.
