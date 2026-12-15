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

### 7. Set environment variables
- Copy `.env.example` to `.env` and fill in what you need. Every variable is optional for the
  app and the demo: M1 evaluation is deterministic and makes no API calls.
- The app reads the process environment, so set variables in the shell before starting it, e.g.
  `$env:CONTROL_EMBEDDINGS='off'` (recommended on machines with under ~8 GB RAM).

### 8. Build the demo evaluation databases
The app evaluates each control domain against its own copy of the bank databases under
`datasets/demo/` (git-ignored). Build them once after cloning:

```powershell
python -m bench.build_demo_datasets --add-documented-findings
```

This copies `bank_core.db` and `bank_archive.db` into `datasets/demo/<domain>/db/` and never
modifies the originals. With `--add-documented-findings`, the Vulnerability Management copy also
gets findings V-1001 to V-1003 from the sample evidence (VM-02, VM-04, VM-05); `cve_id` and
`cvss_score` are made nullable in that copy only, because no document states them. Every inserted
value and its source line are recorded in `datasets/demo/manifest.json`. Without the demo copies
the app falls back to the original databases.

### Important
- Always activate `.venv` before running the application.
- The `.venv/` directory is excluded from Git.
- Never commit virtual environment files or Python cache files.
- Install Tesseract OCR separately; installing `pytesseract` through pip does not install the Tesseract executable.


## Usage

### Web UI (Streamlit)
```powershell
$env:CONTROL_EMBEDDINGS='off'; python -m streamlit run app.py
```
The sidebar walks through the workflow:

1. **Upload & extract**: upload a `.pdf`, `.docx`, `.txt` or `.md` policy (for example
   `ai_controls_unstructured_sample_evidence/vulnerability_management/VM-01_vulnerability_management_policy.pdf`)
   and click **Start extraction**.
2. **Requirements explorer**: each requirement with its fields, confidence and field-level provenance.
3. **Graph explorer**: context and dependency graphs; dashed edges are uncertain or need review.
4. **Evaluate controls**: the domain evidence folders (`data_archival`, `vulnerability_management`)
   are registered automatically and each domain only sees its own evidence. Entities are discovered
   from the databases and documents; **Advanced** sets the as-of date (default 2026-11-28) or limits
   the run to chosen entity IDs. Click **Evaluate controls** (M1, deterministic, offline).
5. **Evaluation results**: PASS / FAIL / INCONCLUSIVE / NON_EVALUABLE per requirement and entity;
   select a row for the explanation, proof trace, aspect coverage and the database, document and log
   evidence behind it.
6. **Evidence explorer**: the registered documents, logs and read-only database tables.

INCONCLUSIVE is a valid outcome: it is reported whenever the evidence is missing or cannot establish
the requirement.

### Evaluation regression check
Snapshots extraction and M1 verdicts for the four demo policies (DA-01, VM-01, POL-DATA-017 and
POL-TECH-024; the last is not in the repository, so place it in `control_documents/` first) and
compares two snapshots:

```powershell
$env:CONTROL_EMBEDDINGS='off'; python -m bench.demo_regression snapshot results/demo_regression/my_run --db-root datasets/demo --domain-evidence
python -m bench.demo_regression compare results/demo_regression/<older_run> results/demo_regression/my_run
python -m bench.demo_regression transitions results/demo_regression/<older_run> results/demo_regression/my_run changes.md
```

### CLI
```powershell
python cli.py path\to\policy.pdf -o output.json
```

### Run Tests
```powershell
python -m pytest -v
```
The suite runs without the embedding model unless `RUN_EMBEDDING_TESTS=1`. Tests that read the
PNG evidence need Tesseract installed; without it `test_file_connector` fails on the image files.
The demo-database tests skip until step 8 has been run.
