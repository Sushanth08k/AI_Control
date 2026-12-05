# Project Progress — AI for Controls

## Overall Pipeline Status

| Stage | Description | Status |
| :--- | :--- | :--- |
| **Step 1** | **Control Definition / Document Extraction & Dependency Graph** | **Completed & Verified** |
| **Step 2** | Control Action | Not Started (Future Stage) |
| **Step 3** | Control Evaluation (PASS / FAIL / INCONCLUSIVE) | Not Started (Future Stage) |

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
