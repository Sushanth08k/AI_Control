# How the requirement extractor works

The extractor answers **what does this policy require, under which circumstances, and where does it say so?** A later evaluation stage checks evidence against those obligations. An extracted rule alone cannot establish compliance.

Start with the [readable results](technology_and_supplier_extraction.md) or the [full JSON](technology_and_supplier_extraction.json). The examples below use that saved run. Requirement numbers can change when files are reordered or the extraction logic changes.

### How to review commands without a modal verb

Under a control heading, “Review accounts monthly” expresses an instruction. The parser
uses an implied **must** to recover the action and frequency. Under Recommendations,
the same instruction implies **should**. “Do not share passwords” expresses a prohibition.
The original wording stays in the source trace. Look for `contextual_imperative` on the
fragment and `modality_basis` in its attributes. Check the inferred modality during review,
especially for lists under topic headings. A command alone does not establish an actor.

The extractor skips this inference for background headings such as Purpose and Examples.
It saves multiword sentences that produce no fragments in the normal sentence pass in
`unclassified_statements` in the extraction JSON. This list can include descriptive text
and cover details. It does not include every skipped block, table cell or partial omission.
Each entry records the document, block, page and section title when available.

With local embeddings enabled, the extractor compares eligible unclassified statements
with three example instructions and ranks them within each document by the highest
similarity. A high score suggests reading the source. It does not establish a duty or
measure the probability of correctness. With embeddings disabled, the statements remain
available with a null score. The review list stays outside the dependency graph.

## 1. One requirement from start to finish

In POL-TECH-024, page 1, section 3, the policy introduces a schedule with “The following discovery activities and minimum frequencies apply:”. The first row contains three values.

| Discovery activity | Minimum frequency | Additional condition |
| --- | --- | --- |
| Authenticated infrastructure scan | Monthly | Every 14 calendar days for internet-facing or critical-service assets |

The paragraph establishes that the schedule applies. The first cell names the activity. The second sets the default frequency. The third narrows the population for the shorter interval. If the extractor kept only “Monthly”, a later evaluator could apply the default to critical assets and miss a violation.

The reconstructed **REQ-008** reads

> Authenticated infrastructure scans must be performed monthly, and every 14 calendar days for internet-facing or critical-service assets.

The row is the **anchor**, meaning the source unit around which the requirement is built. The introductory sentence and matching prose are **supporting fragments**. They establish obligation strength and reinforce the two schedules.

| Output field | Value | Evidence in POL-TECH-024 |
| --- | --- | --- |
| actor | null | The row and linked text do not assign a responsible party |
| modality | must | Introductory fragment 11 and row fragment 12 |
| action | perform | Activity template applied to the discovery activity cell |
| object | Authenticated infrastructure scan | Fragment 12, Discovery activity |
| frequency | Monthly | Fragment 12, Minimum frequency, and fragment 7 |
| normalized_frequency | monthly | Normalized form of the source frequency |
| condition | Every 14 calendar days for internet-facing or critical-service assets | Fragment 12, Additional condition, and fragments 8 and 9 |

There are five fragment references. Fragments 8 and 9 come from the same sentence about two asset groups. Five references therefore do not mean five independent quotations. The action is supplied by a template. The literal cell contains the activity name.

**Important for evaluation.** The shorter schedule is stored as condition text. Reading only `normalized_frequency` would lose it. The current JSON does not turn every conditional schedule into a separately executable expression.

## 2. Processing sequence

```mermaid
flowchart TD
    A[Streamlit upload or Python call] --> B[Read metadata and assign a document ID]
    B --> C[Parse sections, paragraphs, lists and tables]
    C --> D[Identify anchors and supporting fragments]
    D --> E[Build a context graph for this document]
    E --> F[Associate compatible fragments]
    F --> G[Reconstruct requirements and consolidate repeats]
    G --> H[Discover dependencies within this document]
    H --> I[Validate and flag uncertainty]
    I --> J[Combine isolated outputs for display and JSON]
    J -. Optional separate call .-> K[Compare documents]
```

[ControlExtractionPipeline](../src/pipeline.py) coordinates the stages. The Streamlit upload handler in [app.py](../app.py) passes file bytes and names to the pipeline. The single-document path uses `_run_parsed`. The batch path creates one `DocumentExtractionPackage` per file and calls `MultiDocumentRequirementReconstructor.reconstruct_documents`. Both paths run dependency discovery before final validation so conflicts can be checked.

### Document identity and metadata

[PolicyMetadataExtractor](../src/policy_metadata.py) searches for policy identifiers, name, type, category, department, version, status, dates and applicable scope. It also records missing metadata and review information. A missing ID gets a generated `DOC-...` identifier. Repeated IDs in a batch receive suffixes. A generated ID is not a permanent fingerprint of the file.

The batch code namespaces fragment and structural IDs, runs association on the current document's fragments, and assigns distinct requirement numbers across the batch. The associator rejects a mixed set of document IDs. Reconstruction checks anchor membership, uniqueness of fragment IDs, supporting fragment identity and the target anchor before assembling a requirement.

This preserves the difference between **cross-section** and **cross-document** references. A role in section 2 can explain an obligation in section 5 of the same policy. A similar sentence in a second file cannot automatically fill its actor. Even an explicit reference to another policy does not import its requirements during extraction.

### Parsing the source

[DocumentParser](../src/parser.py) converts each format into a common hierarchy of sections and ordered blocks.

| Format | Main approach | What to inspect if results look wrong |
| --- | --- | --- |
| PDF | PyMuPDF text extraction and table detection. Pages with fewer than 20 extracted characters trigger an OCR attempt using Tesseract. | Scanned pages, reading order, repeated headers, wrapped lines, merged cells |
| DOCX | Read Word structure with python-docx | Heading styles, tables and list boundaries |
| TXT and Markdown | Recognize line, heading, paragraph, list and supported table patterns | Missing separators, unusual numbering and ambiguous headings |

A block can carry its text, type, page, section hierarchy, position, table ID and cells. A cell can retain a header, row, column and value. These locations allow the system to trace a field back to a particular source. Available location detail varies by format. OCR and PDF layout recovery can change the extracted text.

### Identifying fragments

[FragmentExtractor](../src/fragment_extractor.py) walks the blocks in order. It tracks section changes, role headings, introductory sentences, list context and table structure. [ClauseParser](../src/clause_parser.py) and [linguistics.py](../src/linguistics.py) use English grammar patterns, regular expressions, verb dictionaries and noun analysis.

The parser looks for the subject, obligation wording, verb, object and qualifying phrases. It recognizes active and passive constructions, timing, approvals, exceptions and references. A **lemma** is the base form of a word, such as “review” for “reviewed”. Keeping a base form helps compare expressions while preserving their original wording.

| Input example | Interpretation |
| --- | --- |
| The system owner must review access. | Active obligation with an explicit actor |
| Access must be reviewed by the system owner. | The owner performs the review. Access is the object. |
| Access must be reviewed. | Look for compatible role context. Leave the actor empty if responsibility is unsupported. |
| These reviews must occur quarterly. | Look for an earlier matching review and attach the frequency where supported. |
| Unless a documented exception is approved | Potential exception. It needs an applicable obligation. |
| Monthly | Potential schedule value. Insufficient by itself to establish a duty. |

Modality is represented as `must`, `must_not`, `should`, `may` or `unknown`. Mandatory policy context can come from a recognized lead-in. An isolated data value cannot establish mandatory status on its own.

One sentence can yield multiple fragments, and one requirement can use several sentences. For example, the technology policy requires Information Security to assess a mitigation and record residual risk. These actions have different objects and can be verified independently. The extractor preserves the shared trigger and quotation on both. Splitting coordinated predicates is heuristic, especially when they share a deadline or contain alternatives.

### Language tools and terminology

The default extraction path runs locally without a generative model call. The code loads spaCy's English model for named entities when available and falls back to a blank English pipeline if model loading fails. Custom grammar rules handle obligation parsing.

[TerminologyNormalizer](../src/taxonomy.py) compares candidate terms to a banking vocabulary. It checks canonical terms and synonyms, then uses character sequences of length three and four with TF-IDF and cosine similarity for lexical matches. In plain language, it compares small pieces of words and gives distinctive pieces more weight. Context affects acceptance. A terminology match alone cannot establish a policy obligation.

The code defines an optional embedding provider. The standard pipeline does not configure one. Most association decisions rely on structural evidence, grammar, shared concepts and compatibility rules.

## 3. Connecting fragments without mixing obligations

[ContextGraphBuilder](../src/context_graph.py) builds a NetworkX directed graph. Nodes represent things such as sections, fragments, tables and entities. Edges capture section membership, reading order, table membership and explicit references. The graph records context. A connection does not automatically authorize copying an attribute.

[CrossContextAssociator](../src/associator.py) uses document-local indexes and several matching strategies.

| Signal | Example | Why it helps |
| --- | --- | --- |
| Explicit reference | “The requirements in section 4” | Identifies the target section directly |
| Structure | An introduction followed by a table in the same section | Connects the schedule to its policy context |
| Reference to an earlier noun | “These reviews” | Looks for a compatible earlier review |
| Derived object | “The results” following a review | Can identify what must be retained while leaving retention as a separate duty |
| Named exemption | “Exempt from archival” | Limits the search to obligations about the named activity |
| Role and action compatibility | A role responsible for performing reviews | Helps resolve responsibility for passive review language |

The semantic matching path checks document identity, explicit modality, environment, target systems, roles and other compatibility signals. It considers recognized relationship patterns, taxonomy associations and more general support. Shared word stems can add a small bonus. A score below 0.55 fails this semantic path under the default configuration. This threshold does not apply to every structural or explicit link.

The output can describe a link as `SUPPORTS`, `QUALIFIES`, `CONTINUES`, `EXCEPTION_TO` or `REFERS_TO`. It records evidence, confidence, explanation and resolution status. When reading a disputed match, look at the actual source and target fragments as well as the explanation. A plausible association can still be wrong.

## 4. Table interpretation

The extractor recognizes headers and retains cell relationships. A matching introductory sentence immediately before a table in the same section can establish mandatory context. Captions are skipped when checking adjacency. The recognized wording includes “The following retention requirements apply:”. Unfamiliar introductions can be missed.

| Table shape | How the extractor uses it |
| --- | --- |
| Activity, minimum frequency, additional condition | Reconstruct the recurring activity and preserve the special case |
| Severity, remediation target, escalation | Use severity as scope, target as deadline and escalation as additional context |
| Access profile, assessment, reassessment | Keep the applicable profile, assessment type and repeat interval together |
| Record category, minimum retention, start point | Preserve duration and the event from which it runs |
| Control ID, requirement text, evidence | Preserve the source identifier and connect supporting evidence to the control where supported |

The first three shapes have dedicated interpretation and rendering logic. Other tables use header classification, row grouping and matching to prose. A table can also supply evidence or parameters without becoming a new control. This is why row counts and requirement counts need not match.

For **REQ-021**, the critical remediation deadline is seven calendar days. The clock starts when the finding is validated. The same rule preserves the notification instruction. The severity is not an actor, and the notification recipient is not automatically the person responsible for remediation.

## 5. Reconstruction and duplicate handling

[RequirementReconstructor](../src/reconstructor.py) starts with each surviving anchor. It collects compatible attributes and supporting text, records references, preserves contradictions and produces readable wording. Table templates can supply verbs absent from individual cells.

There are two important opportunities to eliminate repetition.

1. **During association**, a table row and matching prose may be recognized as the same activity with the same schedule. The prose becomes supporting evidence.
2. **After reconstruction**, a comparison key checks document, modality, actor, base action, object, scope, normalized timing, conditions, exceptions, additional parameters and remaining wording. Equivalent entries can merge while their source and field references are retained. Separate table rows receive additional protection against accidental merging.

“System owners must review supplier accounts monthly” and “System owners shall review supplier accounts every month” can merge. Changing the actor, adding a trigger or changing business days to calendar days should keep obligations separate. This is conservative, rule-based equivalence. Substantial paraphrases can survive it, and missing qualifications can cause false matches.

### Time and conditional logic

**REQ-122** in the supplier policy illustrates a conditional obligation.

> When a supplier individual changes role, leaves the supplier or no longer supports the bank service, the Business Relationship Owner must notify the system owner within one business day.

| Question | Answer |
| --- | --- |
| What triggers the rule? | Any of the three listed changes |
| Who acts? | Business Relationship Owner |
| What is required? | Notify the system owner |
| What wording appears in the source? | within one business day |
| What is the normalized deadline? | within 1 business day |

A frequency answers “how often?”, a deadline answers “by when?”, and a retention period answers “for how long?”. A start point tells the evaluator when to start counting. Normalization handles selected number words and timing variants. It does not calculate holidays, decide business calendars or execute conditional logic.

## 6. Traceability and JSON

[models.py](../src/models.py) defines the Pydantic data models. The following is a **selected-field excerpt** from the saved JSON.

```json
{
  "requirement_id": "REQ-008",
  "document_ids": [
    "POL-TECH-024"
  ],
  "requirement_text": "Authenticated infrastructure scans must be performed monthly, and every 14 calendar days for internet-facing or critical-service assets.",
  "actor": null,
  "modality": "must",
  "action": "perform",
  "object": "Authenticated infrastructure scan",
  "frequency": "Monthly",
  "normalized_frequency": "monthly",
  "condition": "Every 14 calendar days for internet-facing or critical-service assets",
  "confidence": 0.8,
  "review_required": false
}
```

| JSON location | What to check |
| --- | --- |
| `metadata`, `document_results`, `policy_metadata_list` | Run status, per-file counts and policy identity |
| `sections`, `tables` | Recovered document structure and tabular data |
| `fragments` | Original extraction units, kinds, attributes and IDs |
| `fragment_relationships` | Which pieces were connected and why |
| `requirements[].source_fragments` | All contributing fragments, with available source locations |
| `requirements[].attribute_provenance` | Evidence for a specific field such as modality, frequency or deadline |
| `requirements[].original_requirement_text` | Anchor wording, which can be a formatted row |
| `requirements[].requirement_text` | Reconstructed wording for the reviewer |
| `requirements[].normalized_requirement_text` | Wording with accepted terminology mappings |
| `dependencies` | Inferred relationships between completed requirements |
| `validation_issues`, `unresolved_fragments`, `graph_quality_report` | Diagnostics and review material |

A requirement ID such as REQ-008 is assigned by the application. A source identifier such as AML-01 comes from the document and may be absent. Use document identity and source locations for audits.

## 7. Dependencies, confidence and validation

The [dependency builder](../src/dependency_graph.py) works on reconstructed requirements. Its graph is different from the fragment graph. A fragment link explains why text belongs to a rule. A requirement link suggests how two obligations interact, for example a prerequisite, constraint, modification or conflict. Links are inferred and need verification before being used as enforcement logic.

The overall reconstruction score uses the following weights.

| Component | Weight |
| --- | ---: |
| Average anchor and association scores | 35% |
| Actor identification | 20% |
| Action identification | 20% |
| Scope or object identification | 15% |
| Lowest supporting association score, defaulting to 1 without support | 10% |

A missing actor caps the score at 0.80. REQ-008 has this score and no review flag. Missing actors do not always trigger review. Some component scores are fixed heuristics, including 1.0 for text and table extraction in the reconstruction breakdown. **A score of 0.80 does not mean 80% accuracy.**

[RequirementValidator](../src/validator.py) checks for issues such as low confidence, missing actions, ambiguous relationships and contradictions. Completeness checks look for empty or missed pages, uncertain tables and blocks with obligation cues that yielded no fragment. The output can be successfully extracted, partially extracted, review required or extraction failed. A completed run may still require human review.

## 8. Running and debugging the extractor

From the project root with the existing Python environment activated, the following example reads two files and displays the evidence for the first requirement. Replace the sample paths with your files.

```python
from src.pipeline import ControlExtractionPipeline

pipeline = ControlExtractionPipeline()
result = pipeline.run_files(["policy.pdf", "access.docx"])
for item in result.document_results:
    print(item)

if result.requirements:
    rule = result.requirements[0]
    print(rule.requirement_text, rule.review_reasons)
    for name, refs in rule.attribute_provenance.items():
        for ref in refs:
            print(name, ref.document_id, ref.page, ref.column_header, ref.text)

# Optional separate step. The extracted requirements remain unchanged.
links = pipeline.compare_documents(result)
```

For a single document use `run_file(path)` or `run_bytes(data, filename)`. The Streamlit interface exposes the requirement table, individual inspection and JSON download. Run extraction again after changing the code to replace an earlier session result.

| Symptom | First check | Relevant implementation |
| --- | --- | --- |
| Source passage missing | Recovered text, page and table structure | parser.py |
| Text present but no candidate | Clause type, modality and block classification | clause_parser.py, fragment_extractor.py |
| Correct fragments attached to the wrong duty | Relationship explanation, section, actor and scope | associator.py |
| Table row has unknown modality | Recognized introduction and header mapping | fragment_extractor.py |
| Two rows look identical | Compare actions, objects, conditions and provenance before merging | reconstructor.py |
| Unexpected prerequisite | Inspect edge evidence and both complete rules | dependency_graph.py |
| Good-looking rule has a warning | Read review reasons and validation issues | validator.py |

## 9. What the current tests establish

The [saved two-policy run](technology_and_supplier_extraction.json) contains 183 fragments, 161 requirements, 111 fragment relationships and 155 requirement dependencies. Technology contributed 71 requirements with 11 flagged. Supplier access contributed 90 with 8 flagged. There were zero unresolved fragments and no identical reconstructed texts.

The verification compared selected fields with separate uploads and reversed upload order. It checked document identity on source references, field provenance, fragment links and dependencies. The regression suites passed 138 tests across two runs. Examples include [isolation and table tests](../tests/test_isolated_controls.py), [different policy styles](../tests/test_policy_variants.py) and [robustness tests](../tests/test_robustness_regression.py).

These checks cannot find every missed obligation. A passage that never becomes a fragment may never appear in the unresolved list. To measure extraction quality, independently annotate complete policies, including expected actors, triggers, exceptions, deadlines and source spans. Compare missed and extra duties, false splits and merges, field accuracy and source accuracy on policies held out from rule development. Report those measurements separately from the pipeline's confidence scores.
