# AI for Controls — Step 1: Document-Based Control Requirement Extraction

A generic, deterministic-first **Policy & Control Requirement Extraction Engine** that parses control documents (PDF, DOCX, TXT, Markdown), preserves document structure and source traceability, discovers requirement-bearing fragments, associates cross-section context via a graph, and outputs structured, reviewable JSON requirements.

## Architecture (Stages A–F)

1. **Stage A — Document Parsing (`src/parser.py`)**: Extracts headings, nested sections, paragraphs, lists, tables, page numbers, and character offsets from PDF (`pymupdf` + `pytesseract` OCR fallback), DOCX (`python-docx`), TXT, and Markdown.
2. **Stage B — Fragment Discovery (`src/fragment_extractor.py`)**: Uses `spaCy` (`en_core_web_sm`) + linguistic/regex patterns to extract obligations, modalities (`must`, `should`, `may`, `must_not`), actors (including role-heading inheritance & dependency parsing), actions, scopes, frequencies, deadlines, retention periods, approvals, evidence, conditions, and exceptions.
3. **Stage C — Context Graph (`src/context_graph.py`)**: Builds a `NetworkX` directed graph linking sections, fragments, entities, actors, reading order, and explicit references.
4. **Stage D — Cross-Context Association (`src/associator.py`)**: Associates supporting fragments with anchor obligations using weighted TF-IDF similarity, shared terms, coreference hints, and compatibility guards.
5. **Stage E — Requirement Reconstruction (`src/reconstructor.py`)**: Reconstructs structured `ControlRequirement` objects with calibrated field-level confidence and full source traceability.
6. **Stage F — Validation & Completeness (`src/validator.py`)**: Validates document completeness (`ExtractionStatus`) and flags conflicts, duplicates, or ambiguous requirements for manual review.

## Setup

```powershell
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Usage

### Web UI (Streamlit)
```powershell
python -m streamlit run app.py
```
Upload a `.pdf`, `.docx`, `.txt`, or `.md` document, click **Start Extraction**, inspect the extracted requirements/tables/sections, and download the JSON output.

### CLI
```powershell
python cli.py path\to\policy.pdf -o output.json
```

### Run Tests
```powershell
python -m pytest -v
```
