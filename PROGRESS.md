# Project Progress — AI for Controls

## Overall Pipeline Status

| Stage | Description | Status |
| :--- | :--- | :--- |
| **Step 1** | **Control Definition / Document Extraction** | **Completed & Verified** |
| **Step 2** | Control Action | Not Started (Future Stage) |
| **Step 3** | Control Evaluation (PASS / FAIL / INCONCLUSIVE) | Not Started (Future Stage) |

---

## Step 1 Milestones Completed

- [x] **Stage A (`src/parser.py`)**: PDF, DOCX, TXT, Markdown parsing with section hierarchy, tables, lists, page numbers, and OCR fallback.
- [x] **Stage B (`src/fragment_extractor.py`)**: Hybrid NLP fragment discovery, modality (`must`, `should`, `may`, `must_not`), actor/role-heading inheritance, retention, approval, evidence, and action extraction.
- [x] **Stage C (`src/context_graph.py`)**: NetworkX context graph with typed nodes and relationships.
- [x] **Stage D (`src/associator.py`)**: Multi-signal cross-section association with compatibility guards.
- [x] **Stage E (`src/reconstructor.py`)**: Anchor-based requirement reconstruction with calibrated `ConfidenceBreakdown`.
- [x] **Stage F (`src/validator.py`)**: Document completeness validation (`ExtractionStatus`) and manual review flagging.
- [x] **Interfaces**: Streamlit Web UI (`app.py`) and CLI (`cli.py`) with JSON export.
- [x] **Automated Tests**: `13/13` tests passing (`python -m pytest -v`) across `tests/test_extraction.py` and `tests/test_evaluation.py`.
