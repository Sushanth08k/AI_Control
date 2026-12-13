# AI for Controls — Step 1: Document-Based Control Requirement Extraction

A generic, deterministic-first **Policy & Control Requirement Extraction Engine** that parses control documents (PDF, DOCX, TXT, Markdown), preserves document structure and source traceability, discovers requirement-bearing fragments, associates cross-section context via a graph, and outputs structured, reviewable JSON requirements.

See the [requirement extraction guide](docs/requirement_extraction_guide.md) for a worked example, implementation details, confidence scoring and troubleshooting.

## Architecture (Stages A–F)

1. **Stage A — Document Parsing (`src/parser.py`)**: Extracts headings, nested sections, paragraphs, lists, tables, page numbers, and character offsets from PDF (`pymupdf` + `pytesseract` OCR fallback), DOCX (`python-docx`), TXT, and Markdown.
2. **Stage B — Fragment Discovery (`src/fragment_extractor.py`)**: Uses custom grammar and pattern matching to extract obligations, modalities (`must`, `should`, `may`, `must_not`), actors (including role-heading inheritance and passive constructions), actions, scopes, frequencies, deadlines, retention periods, approvals, evidence, conditions, and exceptions. spaCy supplies named entities when the model is available. TF-IDF supports lexical terminology matching.
3. **Stage C — Context Graph (`src/context_graph.py`)**: Builds a `NetworkX` directed graph linking sections, fragments, entities, actors, reading order, and explicit references.
4. **Stage D — Cross-Context Association (`src/associator.py`)**: Associates supporting fragments with anchor obligations using structural references, shared concepts, coreference hints and compatibility checks within one document.
5. **Stage E — Requirement Reconstruction (`src/reconstructor.py`)**: Reconstructs structured `ControlRequirement` objects with heuristic confidence scores and field-level source references.
6. **Stage F — Validation & Completeness (`src/validator.py`)**: Validates document completeness (`ExtractionStatus`) and flags conflicts, duplicates, or ambiguous requirements for manual review.

## Extracting multiple policies

Each file has a separate extraction context. A condition can qualify an obligation
in another section of the same file. It cannot supply an actor, deadline or
exception to another file. The batch result includes a document ID on each
fragment and a per-file summary in `document_results`.

```python
from pathlib import Path
from src.pipeline import ControlExtractionPipeline

pipeline = ControlExtractionPipeline()
paths = [Path("policy.pdf"), Path("schedule.docx")]
result = pipeline.run_bytes_batch([(p.read_bytes(), p.name) for p in paths])

# Optional comparison returns separate links and leaves the extraction unchanged.
links = pipeline.compare_documents(result)
```

Use `source_fragments` for quotations and `attribute_provenance` for the
evidence behind individual fields, including table cells. A blank actor means
the extractor could not establish responsibility. Inspect review flags before
using the output for evaluation.

See the [two-policy extraction report](docs/technology_and_supplier_extraction.md)
for an example.

## Setup

### Prerequisites
- Python 3.13
- Tesseract OCR installed and available in system PATH (required for OCR fallback).

### 1. Clone the repository

```powershell
git clone <repository-url>
cd AI_Control
```

### 2. Create a virtual environment

```powershell
py -3.13 -m venv .venv
```

### 3. Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Upgrade pip and install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Download the spaCy English language model

```powershell
python -m spacy download en_core_web_sm
```

### 6. Verify installation

```powershell
python -m pytest -v
```

### 7. setup env variables
- copy contents of .env.example to .env and keep your API key

### Important
- Always activate `.venv` before running the application.
- The `.venv/` directory is excluded from Git.
- Never commit virtual environment files or Python cache files.
- Install Tesseract OCR separately; installing `pytesseract` through pip does not install the Tesseract executable.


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
