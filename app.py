from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

from src.db_connector import BankDatabaseRegistry
from src.file_connector import FileEvidenceRegistry
from src.models import ExtractionResult


st.set_page_config(
    page_title="AI for Controls",
    page_icon="🏦",
    layout="wide",
)

WORKSPACE = Path(".").resolve()
EVIDENCE_ROOT = WORKSPACE / "ai_controls_unstructured_sample_evidence"
# The two control domains of the demo, with the evidence folder registered for each.
DOMAIN_EVIDENCE_DIRS = {
    "data_archival": EVIDENCE_ROOT / "data_archival",
    "vulnerability_management": EVIDENCE_ROOT / "vulnerability_management",
}
# Isolated per-domain copies built by bench/build_demo_datasets.py (originals stay untouched).
DEMO_DATASETS = WORKSPACE / "datasets" / "demo"
DEFAULT_AS_OF = "2026-11-28"  # assessment date used throughout the synthetic evidence bundle
VERDICTS = ["PASS", "FAIL", "INCONCLUSIVE", "NON_EVALUABLE"]
VERDICT_ICONS = {"PASS": "🟢", "FAIL": "🔴", "INCONCLUSIVE": "🟡", "NON_EVALUABLE": "⚪"}
PIPELINE_STAGES = [
    "Policy metadata",
    "Document parsing (sections, tables, pages)",
    "Fragment discovery",
    "Context graph",
    "Cross-context association",
    "Requirement reconstruction",
    "Requirement dependency graph",
    "Validation and completeness",
    "Cross-section assembly",
]
PAGES = [
    ("overview", "Overview"),
    ("upload", "1 · Upload & extract"),
    ("requirements", "2 · Requirements explorer"),
    ("graphs", "3 · Graph explorer"),
    ("evaluate", "4 · Evaluate controls"),
    ("results", "5 · Evaluation results"),
    ("evidence", "6 · Evidence explorer"),
    ("library", "Library & versions"),
    ("research", "Research & technical details"),
]


# --------------------------------------------------------------------------- state


def _file_registry() -> FileEvidenceRegistry:
    """Evidence registry with the two domain folders registered once per session."""
    if "file_registry" not in st.session_state:
        registry = FileEvidenceRegistry()
        for domain, folder in DOMAIN_EVIDENCE_DIRS.items():
            if folder.is_dir():
                registry.register_source(domain, folder, domain=domain)
        st.session_state["file_registry"] = registry
    return st.session_state["file_registry"]


def _database_registry() -> BankDatabaseRegistry:
    if "_ui_database_registry" not in st.session_state:
        st.session_state["_ui_database_registry"] = BankDatabaseRegistry(".")
    return st.session_state["_ui_database_registry"]


def _domain_database_registries() -> Dict[str, BankDatabaseRegistry]:
    """Per-domain database copies, when they have been built; otherwise none (originals are used)."""
    if "_ui_domain_db_registries" not in st.session_state:
        registries = {}
        for domain in DOMAIN_EVIDENCE_DIRS:
            root = DEMO_DATASETS / domain / "db"
            if (root / "bank_core.db").exists():
                registries[domain] = BankDatabaseRegistry(root)
        st.session_state["_ui_domain_db_registries"] = registries
    return st.session_state["_ui_domain_db_registries"]


def _database_state():
    registry = _database_registry()
    if "_ui_database_statuses" not in st.session_state:
        st.session_state["_ui_database_statuses"] = registry.inspect_all()
    if "_ui_database_sample_rows" not in st.session_state:
        st.session_state["_ui_database_sample_rows"] = {}
    return registry, st.session_state["_ui_database_statuses"]


def _clear_policy_results() -> None:
    """A previous document's extraction and evaluation cannot describe a new selection."""
    for key in ("extraction_result", "evaluation_run", "requirement_plan", "selected_requirement_id",
                "selected_record_key", "save_reports", "loaded_from_library"):
        st.session_state.pop(key, None)


@st.cache_resource
def _document_store():
    """Saved extractions and versions; kept on disk so they survive restarts."""
    from src.document_store import DocumentStore

    return DocumentStore()


def _goto(page: str) -> None:
    st.session_state["page"] = page


def _requirement_plan(result: ExtractionResult):
    """Compiled IR and binder-derived domain per requirement (computed once per extraction)."""
    if "requirement_plan" not in st.session_state:
        from src.evaluation.compiler import RequirementIRCompiler
        from src.evaluation.runner import assign_domains

        irs = RequirementIRCompiler().compile_all(result.requirements, result.dependencies)
        assignments = assign_domains(irs, _database_registry())
        st.session_state["requirement_plan"] = {
            "irs": {ir.requirement_id: ir for ir in irs},
            "domains": {a.requirement_id: a for a in assignments},
        }
    return st.session_state["requirement_plan"]


def _domain_label(domain: str) -> str:
    from src.evaluation.runner import DOMAIN_LABELS

    return DOMAIN_LABELS.get(domain, domain)


def _show(value: Any) -> bool:
    return value not in (None, "", [], {})


# --------------------------------------------------------------------------- overview


def render_overview(file_registry: FileEvidenceRegistry) -> None:
    st.header("Overview")
    st.caption(
        "Document upload → requirement extraction → requirement inspection → context and "
        "dependency graphs → control evaluation → evidence and proof traces. Every number on "
        "these pages is read from the extraction result or the evaluation engine's reports."
    )
    result: Optional[ExtractionResult] = st.session_state.get("extraction_result")
    run = st.session_state.get("evaluation_run")
    sources = file_registry.list_sources()

    steps = [
        ("upload", "Upload & extract", bool(result),
         f"{result.metadata.document_name} · {len(result.requirements)} requirements" if result else "No policy extracted yet"),
        ("requirements", "Explore requirements", bool(result),
         f"{sum(r.review_required for r in result.requirements)} flagged for review" if result else "Needs extraction"),
        ("graphs", "Explore graphs", bool(result),
         f"{len(result.fragments)} fragments · {len(result.dependencies)} dependencies" if result else "Needs extraction"),
        ("evaluate", "Evaluate controls", bool(run),
         f"{len(run.records)} evaluations · as of {run.as_of}" if run else "Not run"),
        ("results", "Review results", bool(run),
         " · ".join(f"{v} {n}" for v, n in Counter(r.report.result.verdict.value for r in run.records).items()) if run else "Not run"),
        ("evidence", "Inspect evidence", bool(sources),
         f"{len(sources)} sources · {sum(s.parsed_count for s in sources)} files parsed"),
    ]
    done = sum(1 for _, _, ok, _ in steps if ok)
    st.progress(done / len(steps), text=f"{done} of {len(steps)} workflow stages complete")
    columns = st.columns(3)
    for index, (page, title, ok, caption) in enumerate(steps):
        with columns[index % 3].container(border=True):
            st.markdown(f"**{index + 1} · {title}** {'✅' if ok else '⏳'}")
            st.caption(caption)
            st.button("Open", key=f"overview_open_{page}", on_click=_goto, args=(page,))



# --------------------------------------------------------------------------- upload


def render_upload() -> None:
    st.header("1 · Upload policy documents and extract requirements")
    st.caption(
        "Extraction is deterministic and local. It starts only when you press **Start extraction**."
    )
    uploaded_files = st.file_uploader(
        "Policy or control documents",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
        on_change=_clear_policy_results,
        help="PDF (scanned PDFs need Tesseract for OCR), DOCX, TXT, Markdown.",
    )
    result: Optional[ExtractionResult] = st.session_state.get("extraction_result")
    if uploaded_files:
        extracted_names = {item["document_name"] for item in (result.document_results if result else [])}
        if result and not extracted_names:
            extracted_names = {result.metadata.document_name}
        st.dataframe(
            [
                {
                    "Document": f.name,
                    "Format": Path(f.name).suffix.lstrip(".").upper(),
                    "Size (bytes)": f.size,
                    "Status": "Extracted" if f.name in extracted_names else "Ready to extract",
                }
                for f in uploaded_files
            ],
            hide_index=True,
            use_container_width=True,
        )
        if len(uploaded_files) > 1:
            st.caption("Several documents are extracted together; each keeps its own context.")
        from src.document_store import content_hash

        store = _document_store()
        saved_run = store.run_for_files([content_hash(f.getvalue()) for f in uploaded_files])
        if saved_run is not None and result is None:
            st.info("These files were extracted before and are in the library. Load the saved result, "
                    "or start a fresh extraction (it replaces the saved one).")
            if st.button("Load saved result"):
                st.session_state["extraction_result"] = store.load_run(saved_run)
                st.session_state["loaded_from_library"] = True
                st.rerun()
        if st.button("Start extraction", type="primary"):
            _clear_policy_results()
            with st.status("Running the extraction pipeline…", expanded=True) as status:
                st.write("The pipeline runs these stages in one call:")
                st.markdown("\n".join(f"- {stage}" for stage in PIPELINE_STAGES))
                try:
                    from src.pipeline import ControlExtractionPipeline

                    pipeline = ControlExtractionPipeline()
                    if len(uploaded_files) == 1:
                        result = pipeline.run_bytes(uploaded_files[0].getvalue(), uploaded_files[0].name)
                    else:
                        result = pipeline.run_bytes_batch(
                            [(f.getvalue(), f.name) for f in uploaded_files]
                        )
                    st.session_state["save_reports"] = store.save(
                        result, [(f.getvalue(), f.name) for f in uploaded_files])
                    st.session_state["extraction_result"] = result
                    st.session_state["semantic_mode"] = (
                        "Local MiniLM + rules" if pipeline.embedding_provider else "Rules only"
                    )
                    status.update(label="Extraction complete", state="complete", expanded=False)
                except Exception as exc:
                    status.update(label="Extraction failed", state="error", expanded=True)
                    st.exception(exc)
            result = st.session_state.get("extraction_result")

    if result is None:
        st.info("Upload a policy document and start extraction.")
        return

    _render_save_reports()
    metadata = result.metadata
    source_col, extracted_col = st.columns(2)
    with source_col.container(border=True):
        st.subheader("Source document")
        st.caption("What the parser found in the original file.")
        st.markdown(
            f"**{metadata.document_name}** · {metadata.file_type.upper()} · "
            f"{metadata.num_pages or '?'} page(s)"
        )
        completeness = metadata.completeness
        cols = st.columns(4)
        cols[0].metric("Sections", metadata.num_sections)
        cols[1].metric("Paragraphs", completeness.paragraphs_extracted)
        cols[2].metric("Tables", len(result.tables))  # tables_extracted counts table rows, not tables
        cols[3].metric("Lists", completeness.lists_extracted)
        st.caption(f"Blocks accounted for: {completeness.accounted_blocks} of {completeness.total_blocks}")
        if result.policy_metadata:
            pm = result.policy_metadata
            st.markdown(
                f"Policy: {pm.policy_name or 'not found'} · version {pm.version or 'not found'} · "
                f"effective {pm.effective_date or 'not found'}"
            )
        with st.expander("Section outline"):
            for section in result.sections:
                indent = "  " * max(section.level - 1, 0)
                st.markdown(
                    f"{indent}- **{section.number or ''}** {section.title} "
                    f"(pages {section.page_start}–{section.page_end})"
                )
        if result.tables:
            with st.expander(f"Tables ({len(result.tables)})"):
                for table in result.tables:
                    st.markdown(f"**{table.table_id}** {table.caption or ''} · page {table.page}")
                    if table.rows:
                        st.dataframe(table.rows, use_container_width=True)
    with extracted_col.container(border=True):
        st.subheader("Extracted requirements")
        st.caption("What the pipeline reconstructed from it.")
        if st.session_state.get("semantic_mode"):
            st.caption(f"Matching method · {st.session_state['semantic_mode']}")
        cols = st.columns(3)
        cols[0].metric("Requirements", metadata.num_requirements)
        cols[1].metric("Fragments", metadata.num_fragments)
        cols[2].metric("Dependencies", len(result.dependencies))
        cols = st.columns(3)
        cols[0].metric("Review required", metadata.num_review_required)
        cols[1].metric("Unresolved fragments", metadata.num_unresolved_fragments)
        cols[2].metric("Cross-section links", sum(len(r.cross_section_context) for r in result.requirements))
        st.caption(f"Extraction status: {metadata.extraction_status.value}")
        if len(result.document_results) > 1:
            st.dataframe(
                [
                    {"Document": d["document_name"], "Fragments": d["num_fragments"],
                     "Requirements": d["num_single_doc_requirements"]}
                    for d in result.document_results
                ],
                hide_index=True,
            )
        st.button("Explore requirements →", type="primary", on_click=_goto, args=("requirements",))
    for warning in metadata.warnings:
        st.warning(warning)


# --------------------------------------------------------------------------- requirements


def _anchor_section(requirement) -> str:
    for ref in requirement.source_fragments:
        if ref.section or ref.section_title:
            return " ".join(x for x in (ref.section, ref.section_title) if x)
    return ""


def _requirement_table_rows(result: ExtractionResult, plan: Optional[dict] = None) -> List[Dict[str, Any]]:
    rows = []
    for requirement in result.requirements:
        row = {
            "Requirement ID": requirement.requirement_id,
            "Stable ID": requirement.stable_id or "",
            "Document": ", ".join(requirement.document_names or requirement.document_ids),
            "Section": _anchor_section(requirement),
            "Requirement": requirement.requirement_text,
            "Modality": requirement.modality.value,
            "Actor": requirement.actor,
            "Action": requirement.action,
            "Object": requirement.object,
            "Condition": requirement.condition,
            "Frequency": requirement.frequency,
            "Deadline": requirement.deadline,
            "Exception": requirement.exception,
            "Scope": requirement.scope,
            "Confidence": requirement.confidence,
            "Review": requirement.review_required,
        }
        if plan is not None:
            ir = plan["irs"].get(requirement.requirement_id)
            row["Evidence needed"] = (
                ", ".join(sorted({n.aspect for n in ir.aspect_needs})) if ir else ""
            )
        rows.append(row)
    return rows


def _relation_label(value: str) -> str:
    return value.replace("_", " ").lower()


def _render_requirement_detail(result: ExtractionResult, requirement_id: str) -> None:
    """The reconstructed requirement, what it was built from and what it depends on.

    Everything else the extractor recorded is kept behind the "Full details" expander.
    """
    requirement = next(item for item in result.requirements if item.requirement_id == requirement_id)
    section = _anchor_section(requirement)
    st.subheader(requirement.requirement_id + (f" · {section}" if section else ""))
    st.success(requirement.requirement_text)

    facts = [
        f"**Modality:** {requirement.modality.value}",
        f"**Actor:** {requirement.actor or 'not stated'}",
        f"**Confidence:** {requirement.confidence:.2f}",
    ]
    if requirement.review_required:
        facts.append("**Review:** flagged")
    st.markdown(" · ".join(facts))
    if requirement.review_reasons:
        st.warning("\n".join(f"- {reason}" for reason in requirement.review_reasons))

    st.markdown("**Fragments used to build it**")
    if requirement.source_fragments:
        st.dataframe(
            [
                {
                    "Fragment text": ref.text,
                    "Used for": ref.attribute,
                    "Section": " ".join(x for x in (ref.section, ref.section_title) if x),
                    "Page": ref.page,
                }
                for ref in requirement.source_fragments
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.caption("No source fragments are linked to this requirement.")

    st.markdown("**Requirement dependencies**")
    dependency_edges = [
        d for d in result.dependencies
        if requirement_id in (d.source_requirement_id, d.target_requirement_id)
    ]
    if dependency_edges:
        st.dataframe(
            [
                {
                    "From": d.source_requirement_id,
                    "Relationship": _relation_label(d.relationship_type.value),
                    "To": d.target_requirement_id,
                    "Why": d.explanation,
                }
                for d in dependency_edges
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.caption("This requirement has no dependencies on other requirements.")

    with st.expander("Full details"):
        _render_requirement_full_details(result, requirement)


def _render_requirement_full_details(result: ExtractionResult, requirement) -> None:
    """Every field the extractor recorded. No nested expanders: Streamlit does not allow them."""
    if requirement.stable_id:
        history = _document_store().history(requirement.stable_id)
        st.caption(
            f"Stable ID **{requirement.stable_id}** · in "
            + ", ".join(f"{doc.label} ({'same wording' if same else 'reworded'})" if i else doc.label
                        for i, (doc, _, same) in enumerate(history))
            + ("" if len(history) > 1 else " only")
        )
    if requirement.duplicate_of:
        st.info(f"Duplicate of {requirement.duplicate_of}")
    for contradiction in requirement.contradictions:
        st.error(
            f"Contradiction ({contradiction.attribute}): {' vs '.join(contradiction.values)} — "
            f"{contradiction.explanation}"
        )

    st.markdown("**Structured attributes**")
    attribute_rows = [
        ("Source identifier", requirement.source_identifier),
        ("Clause", requirement.clause_id),
        ("Document", ", ".join(requirement.document_names)),
        ("Section hierarchy", " › ".join(requirement.section_hierarchy)),
        ("Actor", requirement.actor if requirement.actor else "not established by the extractor"),
        ("Grammatical subject", requirement.grammatical_subject),
        ("Action", requirement.action),
        ("Action lemma", requirement.action_lemma),
        ("Object", requirement.object),
        ("Scope", requirement.scope),
        ("Modality", requirement.modality.value),
        ("Condition", requirement.condition),
        ("Conditions", requirement.conditions),
        ("Frequency", requirement.frequency),
        ("Normalized frequency", requirement.normalized_frequency),
        ("Time period", requirement.time_period),
        ("Deadline", requirement.deadline),
        ("Deadlines by tier", requirement.deadlines),
        ("Normalized deadline", requirement.normalized_deadline),
        ("Retention period", requirement.retention_period),
        ("Retention periods by tier", requirement.retention_periods),
        ("Normalized retention period", requirement.normalized_retention_period),
        ("Retention start point", requirement.retention_start_point),
        ("Exception", requirement.exception),
        ("Exceptions", requirement.exceptions),
        ("Approval requirement", requirement.approval_requirement),
        ("Evidence requirement", requirement.evidence_requirement),
        ("Evidence items", requirement.evidence_items),
        ("Method", requirement.method),
        ("Dependency", requirement.dependency),
        ("Purpose", requirement.purpose),
        ("Definitions", requirement.definitions),
    ]
    st.dataframe(
        [{"Attribute": name, "Value": str(value)} for name, value in attribute_rows if _show(value)],
        width="stretch",
        hide_index=True,
    )

    st.markdown("**Confidence breakdown**")
    st.dataframe(
        [{"Component": k, "Score": v} for k, v in requirement.confidence_breakdown.model_dump().items()],
        hide_index=True,
    )

    if requirement.source_fragments:
        st.markdown("**Fragment locations and extraction method**")
        st.dataframe(
            [
                {
                    "Fragment": ref.fragment_id,
                    "Document": ref.document_name,
                    "Table cell": (
                        f"{ref.table_id} r{ref.row_index}"
                        + (f" c{ref.col_index}" if ref.col_index is not None else "")
                        + (f" [{ref.column_header}]" if ref.column_header else "")
                    ) if ref.table_id else "",
                    "Method": ref.extraction_method,
                }
                for ref in requirement.source_fragments
            ],
            width="stretch",
            hide_index=True,
        )

    if requirement.attribute_provenance:
        st.markdown("**Which text supplied each field**")
        st.dataframe(
            [
                {
                    "Field": attribute,
                    "Fragment": ref.fragment_id,
                    "Section": ref.section or "",
                    "Page": ref.page,
                    "Table cell": f"{ref.table_id} r{ref.row_index} c{ref.col_index}" if ref.table_id else "",
                    "Text": ref.text,
                }
                for attribute, refs in requirement.attribute_provenance.items()
                for ref in refs
            ],
            width="stretch",
            hide_index=True,
        )

    if requirement.cross_section_context:
        st.markdown("**Context from other sections**")
        st.caption(
            "Proposed links to related text elsewhere in the document, with the basis and score "
            "recorded. They do not change the requirement's own fields."
        )
        st.dataframe(
            [
                {
                    "Role": link.role,
                    "Section": " ".join(x for x in (link.section, link.section_title) if x),
                    "Page": link.page,
                    "Linked requirement": link.requirement_id or "",
                    "Text": link.text,
                    "Basis": link.basis,
                    "Shared terms": ", ".join(link.shared_terms),
                    "Score": link.score,
                }
                for link in requirement.cross_section_context
            ],
            width="stretch",
            hide_index=True,
        )

    dependency_edges = [
        d for d in result.dependencies
        if requirement.requirement_id in (d.source_requirement_id, d.target_requirement_id)
    ]
    if dependency_edges:
        st.markdown("**Dependency evidence**")
        st.dataframe(
            [
                {
                    "From": d.source_requirement_id,
                    "Relationship": _relation_label(d.relationship_type.value),
                    "To": d.target_requirement_id,
                    "Confidence": d.confidence,
                    "Review only": d.review_only,
                    "Evidence": d.evidence,
                }
                for d in dependency_edges
            ],
            width="stretch",
            hide_index=True,
        )

    if requirement.terminology_mappings:
        st.markdown("**Terminology mappings**")
        st.dataframe(
            [
                {"Term": m.original_term, "Canonical": m.suggested_canonical_term,
                 "Concept": m.taxonomy_concept_id, "Match": m.match_type,
                 "Confidence": m.mapping_confidence, "Status": m.mapping_status.value}
                for m in requirement.terminology_mappings
            ],
            hide_index=True,
        )


def _render_extraction_counts(result: ExtractionResult) -> None:
    cols = st.columns(4)
    cols[0].metric("Requirements", len(result.requirements), border=True)
    cols[1].metric("Fragments", result.metadata.num_fragments, border=True)
    cols[2].metric("Dependencies", len(result.dependencies), border=True)
    cols[3].metric("Flagged for review", sum(1 for r in result.requirements if r.review_required), border=True)


def _render_metadata_summary(result: ExtractionResult) -> None:
    """The extracted document metadata as "Label: value" lines, with corrections in an expander."""
    from src.policy_metadata import is_placeholder_title

    policy = result.policy_metadata
    with st.container(border=True):
        st.subheader("Document metadata")
        if policy is None:
            st.caption(f"No metadata was extracted from {result.metadata.document_name}.")
            return
        # Results extracted before placeholder titles were filtered may still carry one.
        name = None if is_placeholder_title(policy.policy_name) else policy.policy_name
        fields = [
            ("Name", name),
            ("Code", policy.document_code),
            ("Version", policy.version),
            ("Status", policy.document_status.value.capitalize()),
            ("Type", policy.policy_type),
            ("Category", policy.policy_category),
            ("Department", policy.department),
            ("Scope", policy.applicable_scope),
            ("Effective date", policy.effective_date),
            ("Expiry date", policy.expiry_date),
            ("Source file", result.metadata.document_name),
            ("Extraction confidence", f"{policy.metadata_extraction_confidence:.0%}"),
        ]
        columns = st.columns(3)
        per_column = -(-len(fields) // len(columns))
        for index, col in enumerate(columns):
            lines = [
                f"**{label}:** " + (str(value) if _show(value) else ":gray[not found]")
                for label, value in fields[index * per_column:(index + 1) * per_column]
            ]
            col.markdown("  \n".join(lines))
        _render_policy_metadata_form(policy)


def _render_policy_metadata_form(metadata) -> None:
    with st.expander("Edit metadata"):
        st.caption(
            f"Document ID `{metadata.document_id}` · values "
            f"{metadata.metadata_source.replace('_', ' ')}"
        )
        with st.form("edit_policy_metadata"):
            policy_name = st.text_input("Name", value=metadata.policy_name or "")
            department = st.text_input("Department", value=metadata.department or "")
            version = st.text_input("Version", value=metadata.version or "")
            effective_date = st.text_input("Effective date", value=metadata.effective_date or "")
            if st.form_submit_button("Save corrections"):
                metadata.policy_name = policy_name or None
                metadata.department = department or None
                metadata.version = version or None
                metadata.effective_date = effective_date or None
                metadata.metadata_source = "manually_supplied"
                st.success("Metadata updated.")


def render_requirements() -> None:
    st.header("2 · Requirements explorer")
    result: Optional[ExtractionResult] = st.session_state.get("extraction_result")
    if result is None:
        st.info("Extract a policy first.")
        st.button("Go to upload", on_click=_goto, args=("upload",))
        return
    _render_extraction_counts(result)
    _render_metadata_summary(result)
    if not result.requirements:
        st.info("No requirements were reconstructed from this document.")
        return
    plan = _requirement_plan(result)
    rows = _requirement_table_rows(result, plan)

    search_col, advanced_col = st.columns([4, 1], vertical_alignment="bottom")
    query = search_col.text_input(
        "Search requirements", key="req_search", label_visibility="collapsed",
        placeholder="Search requirement text, actor, object or ID",
    )
    with advanced_col.popover("Advanced search", icon=":material/tune:", width="stretch"):
        documents = sorted({r["Document"] for r in rows if r["Document"]})
        chosen_docs = st.multiselect("Document", documents, key="req_filter_doc")
        sections = sorted({r["Section"] for r in rows if r["Section"]})
        chosen_sections = st.multiselect("Section", sections, key="req_filter_section")
        modalities = sorted({r["Modality"] for r in rows})
        chosen_modalities = st.multiselect("Modality", modalities, key="req_filter_modality")
        aspects = sorted({a for r in rows for a in r["Evidence needed"].split(", ") if a})
        chosen_aspects = st.multiselect(
            "Evidence needed", aspects, key="req_filter_aspect",
            help="Kinds of evidence the evaluation engine will look for, derived from the requirement's fields.",
        )
        review_only = st.checkbox("Flagged for review only", key="req_filter_review")

    def keep(row: Dict[str, Any]) -> bool:
        if query:
            haystack = " ".join(str(row.get(k) or "") for k in ("Requirement", "Actor", "Object", "Requirement ID", "Stable ID")).lower()
            if query.lower() not in haystack:
                return False
        if chosen_docs and row["Document"] not in chosen_docs:
            return False
        if chosen_sections and row["Section"] not in chosen_sections:
            return False
        if chosen_modalities and row["Modality"] not in chosen_modalities:
            return False
        if chosen_aspects and not set(chosen_aspects) & set(row["Evidence needed"].split(", ")):
            return False
        if review_only and not row["Review"]:
            return False
        return True

    filtered = [row for row in rows if keep(row)]
    st.caption(f"{len(filtered)} of {len(rows)} requirements · click a row to see how it was built")
    event = st.dataframe(
        filtered,
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="requirements_table",
        column_order=[
            "Requirement ID", "Stable ID", "Section", "Requirement", "Modality", "Actor", "Action",
            "Object", "Deadline", "Frequency", "Condition", "Exception", "Evidence needed",
            "Confidence", "Review",
        ],
    )
    selected_rows = event.selection.rows if event is not None else []
    if selected_rows:
        st.session_state["selected_requirement_id"] = filtered[selected_rows[0]]["Requirement ID"]
    selected_id = st.session_state.get("selected_requirement_id")
    if selected_id not in {r["Requirement ID"] for r in filtered}:
        selected_id = filtered[0]["Requirement ID"] if filtered else None
    if selected_id:
        with st.container(border=True):
            _render_requirement_detail(result, selected_id)

    download_col, graph_col, _ = st.columns([1, 1, 2])
    download_col.download_button(
        "Download JSON",
        data=result.model_dump_json(indent=2),
        file_name=f"{result.metadata.document_name}_requirements.json",
        mime="application/json",
        type="primary",
        width="stretch",
    )
    graph_col.button(
        "Open graph explorer →", type="primary", width="stretch",
        key="open_graph_explorer", on_click=_goto, args=("graphs",),
    )


# --------------------------------------------------------------------------- graphs


def _node_detail(result: ExtractionResult, graph, node_id: str) -> None:
    data = graph.nodes[node_id]
    node_type = data.get("node_type")
    st.markdown(f"**Selected node:** `{node_id}` ({node_type})")
    if node_type == "requirement":
        requirement_id = node_id.removeprefix("req:")
        st.session_state["selected_requirement_id"] = requirement_id
        st.write(data.get("text"))
        st.button("Open in requirements explorer", key=f"open_req_{node_id}", on_click=_goto, args=("requirements",))
    else:
        st.json({k: v for k, v in data.items() if _show(v)})
    incoming = [(u, d.get("relation")) for u, _, d in graph.in_edges(node_id, data=True)]
    outgoing = [(v, d.get("relation")) for _, v, d in graph.out_edges(node_id, data=True)]
    if incoming or outgoing:
        st.dataframe(
            [{"Direction": "in", "Node": u, "Relation": r} for u, r in incoming]
            + [{"Direction": "out", "Node": v, "Relation": r} for v, r in outgoing],
            hide_index=True,
            use_container_width=True,
        )


def render_graphs() -> None:
    from ui import graphs as G

    st.header("3 · Graph explorer")
    result: Optional[ExtractionResult] = st.session_state.get("extraction_result")
    if result is None:
        st.info("Extract a policy first.")
        return
    st.caption(
        "Both graphs are rebuilt from the extraction result: the context graph with the "
        "pipeline's own ContextGraphBuilder, the dependency graph from the extracted dependencies. "
        "Scroll to zoom, drag to pan, click a node to inspect it."
    )
    requirement_ids = [r.requirement_id for r in result.requirements]
    selected = st.session_state.get("selected_requirement_id")
    context_tab, dependency_tab = st.tabs(["Context graph", "Dependency graph"])

    with context_tab:
        graph = G.context_graph_from_result(result)
        layer_names = list(G.LAYER_EDGES)
        c1, c2, c3 = st.columns([3, 2, 1])
        layers = c1.multiselect("Layers", layer_names, default=list(G.DEFAULT_LAYERS), key="ctx_layers",
                                help="reconstruction = fragments a requirement was built from; "
                                     "cross_section = links found by cross-section assembly; "
                                     "fragment_links = relations found by cross-context association.")
        focus = c2.selectbox(
            "Focus on requirement", ["(whole document)"] + requirement_ids,
            index=(requirement_ids.index(selected) + 1) if selected in requirement_ids else 0,
            key="ctx_focus",
        )
        hops = c3.number_input("Hops", 1, 4, 2, key="ctx_hops")
        view = G.filter_layers(graph, layers)
        center = None
        if focus != "(whole document)":
            center = f"req:{focus}"
            view = G.neighbourhood(view, center, hops=int(hops))
        st.caption(
            f"{view.number_of_nodes()} nodes, {view.number_of_edges()} edges shown "
            f"(full graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges). "
            "Columns: sections → tables → fragments → requirements → actors/entities."
        )
        event = None
        if view.number_of_nodes() == 0:
            st.info("Nothing to draw. Select at least one layer.")
        else:
            nodes, edges = G.to_frames(view, G.layered_layout(view), selected=center)
            event = st.altair_chart(
                G.network_chart(nodes, edges, arrows=False),
                use_container_width=True, on_select="rerun", selection_mode="node", key="ctx_chart",
            )
        picked = (event.selection.get("node") or []) if event is not None else []
        if picked:
            _node_detail(result, view, picked[0]["node_id"])
        with st.expander("Legend: edge types"):
            st.markdown(
                "- **SUBSECTION_OF / BELONGS_TO_SECTION / IN_TABLE**: document structure\n"
                "- **REFERS_TO**: explicit reference to another section\n"
                "- **SUPPORTS / QUALIFIES / EXCEPTION_TO / CONTINUES / CONFLICTS_WITH**: fragment relations (cross-context association)\n"
                f"- **{G.REQ_SOURCE_EDGE}**: fragment listed in the requirement's source_fragments\n"
                f"- **{G.REQ_CROSS_EDGE}**: cross-section link (proposed, with score)\n"
                "- **PRECEDES**: reading order · **SPECIFIES_ACTOR / MENTIONS_ENTITY**: actors and entities\n"
                "- **Dashed**: uncertain — flagged for review, or a proposed cross-section link"
            )

    with dependency_tab:
        dgraph = G.dependency_graph_from_result(result)
        types = sorted({d["relation"] for *_, d in dgraph.edges(data=True)})
        c1, c2, c3 = st.columns([3, 2, 1])
        chosen = c1.multiselect("Dependency types", types, default=types, key="dep_types")
        focus = c2.selectbox(
            "Focus on requirement", ["(all requirements)"] + requirement_ids,
            index=(requirement_ids.index(selected) + 1) if selected in requirement_ids else 0,
            key="dep_focus",
        )
        connected_only = c3.checkbox("Connected only", value=True, key="dep_connected")
        import networkx as nx

        view = nx.MultiDiGraph()
        view.add_nodes_from(dgraph.nodes(data=True))
        view.add_edges_from((u, v, k, d) for u, v, k, d in dgraph.edges(keys=True, data=True) if d["relation"] in chosen)
        center = None
        if focus != "(all requirements)":
            center = focus
            view = G.neighbourhood(view, focus, hops=1)
        elif connected_only:
            view = view.subgraph([n for n in view.nodes if view.degree(n) > 0]).copy()
        st.caption(
            f"{view.number_of_nodes()} requirements, {view.number_of_edges()} dependencies shown "
            f"(total {len(result.dependencies)}). Arrows point from source to target; dashed = review-only "
            "or review-flagged dependency."
        )
        if view.number_of_nodes() == 0:
            st.info("No dependencies to draw. Select at least one dependency type, or untick "
                    "'Connected only' to show requirements without dependencies.")
            return
        nodes, edges = G.to_frames(view, G.circular_layout(view), selected=center)
        event = st.altair_chart(
            G.network_chart(nodes, edges), use_container_width=True,
            on_select="rerun", selection_mode="node", key="dep_chart",
        )
        picked = (event.selection.get("node") or []) if event is not None else []
        if picked:
            node_id = picked[0]["node_id"]
            st.session_state["selected_requirement_id"] = node_id
            requirement = next((r for r in result.requirements if r.requirement_id == node_id), None)
            st.markdown(f"**{node_id}** — {requirement.requirement_text if requirement else ''}")
            st.dataframe(
                [
                    {"From": d.source_requirement_id, "Type": d.relationship_type.value,
                     "To": d.target_requirement_id, "Confidence": d.confidence,
                     "Review only": d.review_only, "Explanation": d.explanation}
                    for d in result.dependencies if node_id in (d.source_requirement_id, d.target_requirement_id)
                ],
                hide_index=True, use_container_width=True,
            )


# --------------------------------------------------------------------------- evaluation


def render_evaluate(file_registry: FileEvidenceRegistry) -> None:
    from src.evaluation.runner import enumerate_entities, domain_evidence_sources, UNASSIGNED

    st.header("4 · Evaluate controls")
    result: Optional[ExtractionResult] = st.session_state.get("extraction_result")
    if result is None:
        st.info("Extract a policy first.")
        return
    st.caption(
        "Deterministic evaluation (M1). The engine compiles each requirement into its typed "
        "representation, binds it to a database table, queries read-only SQL, searches the "
        "domain's registered documents and logs, and adjudicates PASS / FAIL / INCONCLUSIVE / "
        "NON_EVALUABLE. Nothing is selected by hand."
    )
    plan = _requirement_plan(result)
    db_registry = _database_registry()
    sources = domain_evidence_sources(file_registry)
    assignments = list(plan["domains"].values())
    domains_in_policy = sorted({a.domain for a in assignments if a.domain != UNASSIGNED})

    st.subheader("What the engine will use")
    domain_counts = Counter(a.domain for a in assignments)
    cols = st.columns(max(len(domain_counts), 1))
    for col, (domain, count) in zip(cols, sorted(domain_counts.items())):
        col.metric(_domain_label(domain), f"{count} requirements")
    with st.expander("Domain of each requirement (from the engine's schema binder)"):
        st.dataframe(
            [
                {"Requirement": a.requirement_id, "Domain": _domain_label(a.domain),
                 "Binding": a.binding_status, "Table": a.table or "", "Binder reason": a.reason}
                for a in assignments
            ],
            hide_index=True, use_container_width=True,
        )
    entities, skipped = [], []
    domain_dbs = _domain_database_registries()
    for domain in domains_in_policy:
        found, missed = enumerate_entities([domain], domain_dbs.get(domain, db_registry), file_registry, sources)
        entities.extend(found)
        skipped.extend(missed)
    with st.expander(f"Entities to evaluate ({len(entities)})", expanded=True):
        st.dataframe(
            [{"Entity": e.entity_id, "Domain": _domain_label(e.domain), "Found in": e.origin,
              "Database record": "yes" if e.in_database else "no — documents/logs only"} for e in entities],
            hide_index=True, use_container_width=True,
        )
        if any(not e.in_database for e in entities):
            st.caption(
                "Entities without a database record are still evaluated: the engine queries the "
                "database, finds no row, and can only reach a verdict from documents and logs."
            )
        for s in skipped:
            st.caption(f"Not evaluated: `{s.value}` from {s.origin}. {s.reason}")
    with st.expander("Evidence sources"):
        for domain in domains_in_policy or list(DOMAIN_EVIDENCE_DIRS):
            registry = domain_dbs.get(domain, db_registry)
            label = (f"demo copy `datasets/demo/{domain}/db`"
                     if domain in domain_dbs else "original databases (no demo copy built)")
            st.markdown(f"**{_domain_label(domain)}** · {label}")
            for status in registry.inspect_all().values():
                st.markdown(
                    f"- {status.db_name}: "
                    + (f"{status.table_count} tables (read-only)" if status.connected else f"unavailable — {status.error}")
                )
        if (DEMO_DATASETS / "manifest.json").exists():
            st.caption("Dataset provenance: datasets/demo/manifest.json")
        for domain, ids in sources.items():
            st.markdown(f"- {_domain_label(domain)} documents: {', '.join(ids)}")

    with st.expander("Advanced"):
        as_of = st.text_input("As-of date (YYYY-MM-DD)", value=DEFAULT_AS_OF, key="eval_as_of",
                              help="Date the engine evaluates deadlines and expiries against. "
                                   "Default: the assessment date of the synthetic evidence bundle.")
        manual = st.text_input("Evaluate only these entity IDs (comma-separated, optional)", key="eval_manual")
    manual_entities = [v.strip() for v in manual.split(",") if v.strip()]
    from src.evaluation.binder import SchemaBinder
    from src.evaluation.runner import TABLE_ENTITY_TYPE

    def _targets(a):
        pool = [e for e in entities if e.domain == a.domain] if a.domain != UNASSIGNED else entities
        kind = TABLE_ENTITY_TYPE.get(a.table or "")
        return [e for e in pool if kind is None or SchemaBinder._entity_type(e.entity_id) == kind]

    planned = (len(manual_entities) * len(assignments)) if manual_entities else sum(
        len(_targets(a)) for a in assignments
    )
    st.caption(f"{planned} requirement × entity evaluations planned.")

    if st.button("Evaluate controls", type="primary", key="evaluate_controls_btn"):
        from src.evaluation.runner import evaluate_controls

        bar = st.progress(0.0, text="Starting evaluation…")

        def progress(done: int, total: int, label: str) -> None:
            bar.progress(done / max(total, 1), text=f"{done}/{total} · {label}")

        run = evaluate_controls(
            result, file_registry, db_registry, as_of=as_of,
            entity_override=manual_entities or None, progress=progress,
            db_registry_by_domain=domain_dbs,
        )
        st.session_state["evaluation_run"] = run
        st.session_state.pop("selected_record_key", None)
        st.session_state.pop("selected_req_key", None)
        bar.progress(1.0, text=f"Evaluation complete: {len(run.records)} evaluations")
        st.success(f"Evaluated {len(run.records)} requirement × entity pairs.")
        st.button("View results →", type="primary", on_click=_goto, args=("results",))


def _record_flags(report) -> List[str]:
    flags = []
    if any(a.aspect == "DATA" and a.explanation.startswith("No supported DATA check: a record exists") for a in report.result.atom_results):
        flags.append("record presence only")
    if any(a.explanation.startswith("Not applicable:") for a in report.result.atom_results):
        flags.append("severity out of scope")
    return flags


def _render_record_detail(result: ExtractionResult, record) -> None:
    report = record.report
    evaluation = report.result
    requirement = next((r for r in result.requirements if r.requirement_id == record.requirement_id), None)
    verdict = evaluation.verdict.value
    st.subheader(f"{VERDICT_ICONS[verdict]} {record.requirement_id} · {record.entity_id} · {verdict}")
    flags = _record_flags(report)
    if flags:
        st.info(
            "Flags: " + ", ".join(flags) + ". A record that exists but has no field the requirement "
            "can be tested against is not counted as compliance; a severity-scoped requirement is "
            "not applied to findings of another severity."
        )
    left, right = st.columns(2)
    with left:
        if requirement is not None:
            if requirement.original_requirement_text:
                st.markdown("**Original requirement**")
                st.info(requirement.original_requirement_text)
            st.markdown("**Reconstructed requirement**")
            st.success(requirement.requirement_text)
    with right:
        st.markdown("**Engine explanation**")
        {"PASS": st.success, "FAIL": st.error, "INCONCLUSIVE": st.warning}.get(verdict, st.info)(
            evaluation.explanation_text or "No explanation recorded."
        )
        st.caption(
            f"Domain: {_domain_label(record.domain)} · As of {evaluation.as_of} · Mode {report.mode} · "
            f"Source status: {report.source_status}"
        )

    st.markdown("**Proof trace**")
    trace = [
        f"1. **Binding**: {report.binding_status} — {report.binding_reason or 'no reason recorded'}",
        f"2. **Evidence tasks**: " + (", ".join(f"{t.aspect}: {t.description}" for t in report.tasks_dispatched) or "none"),
        f"3. **Queries and retrieval**: {report.sql_queries_executed} SQL query(ies), "
        f"{report.doc_chunks_retrieved} document retrieval(s)",
        f"4. **Critic**: {sum(a.approved_by_critic for a in report.evidence_atoms)} evidence item(s) approved, "
        f"{sum(not a.approved_by_critic for a in report.evidence_atoms)} rejected",
        "5. **Checks**: " + ("; ".join(
            f"{a.aspect} {a.status.value} ({a.explanation})"
            + (f" [evidence {', '.join(a.evidence_atom_ids)}]" if a.evidence_atom_ids else "")
            for a in evaluation.atom_results) or "none"),
        f"6. **Verdict rule**: {verdict} · stop reason `{report.stop_reason}` · seeking passes {report.seeking_passes}",
    ]
    st.markdown("\n".join(trace))

    if evaluation.aspect_coverage:
        st.markdown("**Aspect coverage** (required aspects must all be SATISFIED for PASS)")
        st.dataframe(
            [{"Aspect": c.aspect, "Role": c.role, "Status": c.status, "Details": c.details}
             for c in evaluation.aspect_coverage],
            hide_index=True, use_container_width=True,
        )
    reasons = list(evaluation.evidence_requests) + list(evaluation.conflicts) + list(evaluation.temporal_trace)
    if reasons:
        st.markdown("**Temporal checks, conflicts and missing evidence**")
        st.markdown("\n".join(f"- {r}" for r in reasons))
    if evaluation.minimal_core_atom_ids or evaluation.counterfactual_flip_set:
        st.caption(
            f"Minimal proof core: {evaluation.minimal_core_atom_ids or '—'} · "
            f"Counterfactual flip set: {evaluation.counterfactual_flip_set or '—'}"
            + (f" · Sufficient {evaluation.faithfulness.sufficiency_passed}, necessary "
               f"{evaluation.faithfulness.necessity_passed}" if evaluation.faithfulness else "")
        )
    if evaluation.sensitivity and evaluation.sensitivity.label == "extraction_sensitive":
        st.info(f"Extraction-sensitive: decisive uncertain fields {evaluation.sensitivity.decisive_uncertain_fields}")

    structured = [a for a in report.evidence_atoms if a.provenance.source_type == "sqlite"]
    unstructured = [a for a in report.evidence_atoms if a.provenance.source_type != "sqlite"]
    st.markdown(f"**Structured evidence used** ({len(structured)})")
    if structured:
        st.dataframe(
            [
                {"Evidence ID": a.atom_id, "Approved": a.approved_by_critic, "Attribute": a.attribute, "Value": str(a.value),
                 "Type": a.evidence_type.value, "Database": a.provenance.source_id,
                 "Table": a.provenance.table_name, "Row key": a.provenance.primary_key,
                 "SQL": a.provenance.sql_query, "Critic notes": "; ".join(a.critic_notes)}
                for a in structured
            ],
            hide_index=True, use_container_width=True,
        )
    else:
        st.caption("No database evidence was gathered.")
    st.markdown(f"**Unstructured evidence used** ({len(unstructured)})")
    if unstructured:
        st.dataframe(
            [
                {"Evidence ID": a.atom_id, "Approved": a.approved_by_critic, "Aspect": a.aspect, "Attribute": a.attribute,
                 "Value": str(a.value)[:120], "Speech act": a.speech_act.value,
                 "File": Path(a.provenance.source_path or a.source_id).name,
                 "Page": a.provenance.page_number, "Line": a.provenance.line_number,
                 "Quote": (a.provenance.quote or "")[:300], "Critic notes": "; ".join(a.critic_notes)}
                for a in unstructured
            ],
            hide_index=True, use_container_width=True,
        )
    else:
        st.caption("No document or log evidence was gathered.")
    used_sources = [m for m in report.source_manifest if m.evaluation_status != "not_used"]
    if used_sources:
        with st.expander(f"Evidence provenance: sources consulted ({len(used_sources)})"):
            st.dataframe(
                [
                    {"Source": m.document_name, "Type": m.file_type, "Role": m.source_role,
                     "Status": m.evaluation_status, "Matched": m.matched_atom_count,
                     "Rejected": m.rejected_atom_count, "Coverage verified": m.coverage_verified,
                     "Observed entities": ", ".join(m.observed_entities), "Path": m.source_path}
                    for m in used_sources
                ],
                hide_index=True, use_container_width=True,
            )
    if report.source_issues:
        with st.expander("Ingestion issues"):
            st.markdown("\n".join(f"- {i}" for i in report.source_issues))


def render_results() -> None:
    from src.evaluation.rollup import POLICY_RULE, REQUIREMENT_RULE, policy_verdict

    st.header("5 · Evaluation results")
    result: Optional[ExtractionResult] = st.session_state.get("extraction_result")
    run = st.session_state.get("evaluation_run")
    if result is None or run is None:
        st.info("Run **Evaluate controls** first.")
        st.button("Go to evaluation", on_click=_goto, args=("evaluate",))
        return
    records = run.records
    texts = {r.requirement_id: r.requirement_text for r in result.requirements}
    domains = {a.requirement_id: a.domain for a in run.assignments}
    policy = policy_verdict(records, [r.requirement_id for r in result.requirements], texts, domains)

    # 1. Overall verdict
    box = {"PASS": st.success, "FAIL": st.error, "INCONCLUSIVE": st.warning}.get(policy.verdict, st.info)
    box(f"### Overall verdict: {VERDICT_ICONS[policy.verdict]} {policy.verdict}\n{policy.reason}")
    cols = st.columns(5)
    cols[0].metric("Requirements", len(policy.requirements))
    for col, verdict in zip(cols[1:], VERDICTS):
        col.metric(f"{VERDICT_ICONS[verdict]} {verdict}", policy.counts.get(verdict, 0))
    st.caption(
        f"Based on {len(records)} requirement × entity evaluations as of {run.as_of}, mode {run.mode}. "
        "Each requirement is judged against every entity in its domain, then rolled up."
    )
    with st.expander("How the verdicts are combined"):
        st.markdown(
            f"**Requirement verdict** (over its entities): {REQUIREMENT_RULE}\n\n"
            f"**Overall verdict** (over requirements): {POLICY_RULE}\n\n"
            + (f"**Decided by:** {', '.join(policy.deciding_requirements)}" if policy.deciding_requirements else "")
        )

    # 2. One row per requirement
    st.subheader("Requirements")
    verdict_filter = st.multiselect("Show verdicts", VERDICTS, key="req_verdict_filter")
    shown = [r for r in policy.requirements if not verdict_filter or r.verdict in verdict_filter]
    table = [
        {"Requirement": r.requirement_id,
         "Verdict": f"{VERDICT_ICONS[r.verdict]} {r.verdict}",
         "Domain": _domain_label(r.domain) if r.domain else "",
         "Entities ✓/✗/?": (f"{r.counts.get('PASS', 0)} / {r.counts.get('FAIL', 0)} / "
                            f"{r.counts.get('INCONCLUSIVE', 0)}") if r.counts else "—",
         "Why": r.reason[:220],
         "Requirement text": r.requirement_text[:160]}
        for r in shown
    ]
    st.caption(f"{len(shown)} of {len(policy.requirements)} requirements · click a row for its trace")
    event = st.dataframe(table, hide_index=True, use_container_width=True,
                         on_select="rerun", selection_mode="single-row", key="req_verdict_table")
    rows = event.selection.rows if event is not None else []
    if rows:
        st.session_state["selected_req_key"] = shown[rows[0]].requirement_id
    chosen_id = st.session_state.get("selected_req_key")
    req = next((r for r in policy.requirements if r.requirement_id == chosen_id), None)
    if req is None:
        req = next((r for r in policy.requirements if r.requirement_id in policy.deciding_requirements),
                   shown[0] if shown else None)
    if req is not None:
        with st.container(border=True):
            _render_requirement_verdict(result, records, req, REQUIREMENT_RULE)

    # 3. Everything, unrolled
    with st.expander(f"All requirement × entity evaluations ({len(records)})"):
        st.dataframe(
            [
                {"Domain": _domain_label(domain),
                 **{v: sum(1 for r in records if r.domain == domain and r.report.result.verdict.value == v)
                    for v in VERDICTS}}
                for domain in sorted({r.domain for r in records})
            ],
            hide_index=True, use_container_width=True,
        )
        in_db = {e.entity_id: e.in_database for e in run.entities}
        st.dataframe(
            [
                {"Requirement": r.requirement_id, "Entity": r.entity_id,
                 "DB record": "yes" if in_db.get(r.entity_id) else "no", "Domain": _domain_label(r.domain),
                 "Verdict": f"{VERDICT_ICONS[r.report.result.verdict.value]} {r.report.result.verdict.value}",
                 "Binding": r.report.binding_status, "Flags": ", ".join(_record_flags(r.report)),
                 "Explanation": r.report.result.explanation_text[:160]}
                for r in records
            ],
            hide_index=True, use_container_width=True,
        )


def _render_requirement_verdict(result: ExtractionResult, records, req, rule: str) -> None:
    """One requirement: its rolled-up verdict, how it was reached, and each entity's proof trace."""
    st.subheader(f"{VERDICT_ICONS[req.verdict]} {req.requirement_id} · {req.verdict}")
    if req.requirement_text:
        st.info(req.requirement_text)
    {"PASS": st.success, "FAIL": st.error, "INCONCLUSIVE": st.warning}.get(req.verdict, st.info)(req.reason)

    in_scope = [e for e in req.entities if e.applicable]
    out_scope = len(req.entities) - len(in_scope)
    trace = [
        f"1. **Entities evaluated**: {len(req.entities)}"
        + (f" ({out_scope} outside the requirement's scope, not counted)" if out_scope else ""),
        "2. **Entity verdicts**: " + (", ".join(f"{v} {c}" for v, c in req.counts.items() if c) or "none"),
        f"3. **Rule**: {rule}",
        f"4. **Result**: {req.verdict}"
        + (f", decided by {', '.join(req.deciding_entities[:10])}"
           + (" …" if len(req.deciding_entities) > 10 else "") if req.deciding_entities else ""),
    ]
    if req.open_aspects:
        trace.append("5. **Evidence still open** (entities per aspect): "
                     + ", ".join(f"{a} {c}" for a, c in req.open_aspects.items()))
    st.markdown("**Verdict trace**")
    st.markdown("\n".join(trace))
    if not req.entities:
        return

    st.markdown("**Entities** · click one for its evidence and proof trace")
    entity_rows = [
        {"Entity": e.entity_id, "Verdict": f"{VERDICT_ICONS[e.verdict]} {e.verdict}",
         "Counted": "yes" if e.applicable else "no (out of scope)",
         "Decides verdict": "yes" if e.entity_id in req.deciding_entities else "",
         "Explanation": e.explanation[:200]}
        for e in req.entities
    ]
    event = st.dataframe(entity_rows, hide_index=True, use_container_width=True,
                         on_select="rerun", selection_mode="single-row",
                         key=f"entity_table_{req.requirement_id}")
    rows = event.selection.rows if event is not None else []
    if rows:
        st.session_state["selected_record_key"] = (req.requirement_id, req.entities[rows[0]].entity_id)
    key = st.session_state.get("selected_record_key")
    mine = [r for r in records if r.requirement_id == req.requirement_id]
    record = next((r for r in mine if (r.requirement_id, r.entity_id) == key), None)
    if record is None:
        record = next((r for r in mine if r.entity_id in req.deciding_entities), mine[0] if mine else None)
    if record is not None:
        with st.container(border=True):
            _render_record_detail(result, record)


# --------------------------------------------------------------------------- evidence


def render_evidence(file_registry: FileEvidenceRegistry, db_registry: BankDatabaseRegistry) -> None:
    st.header("6 · Evidence explorer")
    st.caption("Registered evidence for the two domains and the read-only databases. Nothing here is modified.")
    run = st.session_state.get("evaluation_run")
    usage: Dict[str, Counter] = {}
    if run is not None:
        for record in run.records:
            for entry in record.report.source_manifest:
                if entry.evaluation_status != "not_used":
                    usage.setdefault(entry.document_name, Counter())[entry.evaluation_status] += 1

    st.subheader("Unstructured evidence")
    for source in file_registry.list_sources():
        st.markdown(
            f"- **{_domain_label(source.domain)}** (`{source.root_path}`): {source.total_files_discovered} files, "
            f"{source.parsed_count} parsed, {source.failed_count} failed, {source.unsupported_count} unsupported"
        )
    documents = file_registry.list_documents()
    st.dataframe(
        [
            {
                "File": d.document_name, "Domain": _domain_label(d.domain or ""), "Type": d.file_type,
                "Role": d.source_role, "Parse status": d.parse_status,
                "Entities observed": ", ".join(sorted({
                    m.group(0).upper()
                    for u in (file_registry.get_document(d.document_id).content_units if file_registry.get_document(d.document_id) else [])
                    for m in __import__("re").finditer(r"\b(?:VULN-\d+|V-\d+|ARC-\d{4}-\d+|ACC-\d+)\b", u.extracted_text)
                })),
                "Used in evaluations": sum(usage.get(d.document_name, Counter()).values()),
                "Warnings": "; ".join(d.warnings),
            }
            for d in documents
        ],
        hide_index=True, use_container_width=True,
    )
    if documents:
        label = st.selectbox(
            "Inspect a document",
            [f"{d.document_id} — {d.document_name}" for d in documents],
            key="evidence_doc_select",
        )
        document = file_registry.get_document(label.split(" — ")[0])
        if document:
            if document.full_text:
                st.text_area("Extracted text", document.full_text[:4000], height=220)
            with st.expander("Content units and provenance"):
                st.dataframe(
                    [
                        {"Unit": u.content_unit_id, "Type": u.content_type, "Page": u.page_number,
                         "Line": u.line_number, "Method": u.extraction_method, "Text": u.extracted_text[:300]}
                        for u in document.content_units
                    ],
                    hide_index=True, use_container_width=True,
                )

    st.subheader("Structured evidence · databases")
    statuses = db_registry.inspect_all()
    for key, status in statuses.items():
        if not status.connected:
            st.error(f"{status.db_name}: {status.error}")
            continue
        with st.expander(f"{status.db_name} — {status.table_count} tables (read-only)"):
            st.dataframe(
                [{"Table": t.table_name, "Rows": t.row_count, "Columns": ", ".join(c.name for c in t.columns)}
                 for t in status.tables],
                hide_index=True, use_container_width=True,
            )
            table = st.selectbox("Preview table", [t.table_name for t in status.tables], key=f"db_preview_{key}")
            if st.checkbox("Show sample rows", key=f"db_rows_{key}"):
                st.dataframe(db_registry.connectors[key].get_sample_rows(table, limit=10), use_container_width=True)


# --------------------------------------------------------------------------- research


# --------------------------------------------------------------------------- library & versions


def _render_save_reports() -> None:
    """After an upload: where each document went in the library and what changed."""
    if st.session_state.get("loaded_from_library"):
        st.success("Loaded the saved extraction from the library.")
    for report in st.session_state.get("save_reports") or []:
        doc = report.document
        if report.reextracted:
            st.info(f"**{doc.label}** was already in the library; its saved extraction was replaced.")
        elif report.previous is None:
            st.success(f"Saved **{doc.label}** to the library as the first version of this policy.")
        else:
            s = report.diff.summary
            st.success(
                f"Saved **{doc.label}** · replaces **{report.previous.label}**: "
                f"{s['added']} added, {s['removed']} removed, {s['changed']} changed, {s['unchanged']} unchanged."
            )
        if report.previous is not None and doc.status != "active":
            st.warning(f"{doc.label} is older than a version already in the library, so it is marked {doc.status}.")
    if any(r.diff for r in st.session_state.get("save_reports") or []):
        st.button("See the changes →", on_click=_goto, args=("library",))


def _html_word_diff(old: str, new: str) -> str:
    import html

    from src.version_diff import word_diff

    parts = []
    for kind, text in word_diff(old, new):
        text = html.escape(text)
        if kind == "removed":
            parts.append(f"<del style='background:#fde2e1;color:#8a1c1c'>{text}</del>")
        elif kind == "added":
            parts.append(f"<ins style='background:#dcf5e3;color:#14532d;text-decoration:none'>{text}</ins>")
        else:
            parts.append(text)
    return " ".join(parts)


def _open_saved_version() -> None:
    """Button callback: runs before the page is drawn, so it may switch pages."""
    store = _document_store()
    doc_key = st.session_state["library_open_version"]
    _clear_policy_results()
    st.session_state["extraction_result"] = store.load_run(store.document(doc_key).run_id)
    st.session_state["loaded_from_library"] = True
    _goto("requirements")


def render_library() -> None:
    import html

    st.header("Library & versions")
    st.caption(
        "Every extraction is saved here and kept between sessions. Documents with the same policy code "
        "are versions of one policy: the newest is active, older ones are superseded. Each requirement "
        "keeps one stable ID across versions, so you can see what changed."
    )
    store = _document_store()
    policies = store.policies()
    if not policies:
        st.info("Nothing saved yet. Extract a document on page 1 and it appears here.")
        return
    st.dataframe(
        [{"Policy": p["policy_key"], "Name": p["policy_name"], "Versions": p["versions"],
          "Newest": p["latest"] or "—", "Status of newest": p["latest_status"]} for p in policies],
        hide_index=True, use_container_width=True,
    )
    keys = [p["policy_key"] for p in policies]
    names = {p["policy_key"]: f"{p['policy_key']} · {p['policy_name']}" for p in policies}
    default = next((r.document.policy_key for r in st.session_state.get("save_reports") or []), keys[0])
    key = st.selectbox("Policy", keys, index=keys.index(default) if default in keys else 0,
                       format_func=names.get, key="library_policy")
    versions = store.versions(key)

    st.subheader("Versions")
    st.dataframe(
        [{"Version": d.version or "—", "Effective": d.effective_date or "—", "Status": d.status,
          "Requirements": len(store.snapshots(d.doc_key)), "File": d.document_name,
          "Saved": d.saved_at[:16].replace("T", " ")} for d in reversed(versions)],
        hide_index=True, use_container_width=True,
    )
    labels = {d.doc_key: f"{d.label} · {d.status}" for d in versions}
    open_col, delete_col = st.columns([3, 1])
    chosen = open_col.selectbox("Version", [d.doc_key for d in reversed(versions)], format_func=labels.get,
                                key="library_open_version")
    open_col.button("Open in the explorers", help="Load this version's saved extraction into pages 2–6.",
                    on_click=_open_saved_version)
    if delete_col.button("Remove from library", help="Deletes this version only; the others are re-linked."):
        store.delete(chosen)
        st.rerun()

    if len(versions) < 2:
        st.info("Only one version of this policy is saved. Upload another version to compare them.")
        return

    st.subheader("What changed")
    old_col, new_col = st.columns(2)
    keys_old_first = [d.doc_key for d in versions]
    new_key = new_col.selectbox("Newer version", keys_old_first, index=len(versions) - 1,
                                format_func=labels.get, key=f"library_new_{key}")
    old_key = old_col.selectbox("Older version", keys_old_first, index=len(versions) - 2,
                                format_func=labels.get, key=f"library_old_{key}")
    if old_key == new_key:
        st.warning("Pick two different versions.")
        return
    report = store.compare(old_key, new_key)
    s = report.summary
    cols = st.columns(4)
    cols[0].metric("Added", s["added"])
    cols[1].metric("Removed", s["removed"])
    cols[2].metric("Changed", s["changed"])
    cols[3].metric("Unchanged", s["unchanged"])
    shown = st.multiselect("Show", ["changed", "added", "removed", "unchanged"],
                           default=["changed", "added", "removed"], key="library_show")
    order = {"changed": 0, "added": 1, "removed": 2, "unchanged": 3}
    for change in sorted(report.changes, key=lambda c: (order[c.status], c.stable_id or "")):
        if change.status not in shown:
            continue
        with st.container(border=True):
            where = (change.new or change.old).section
            st.markdown(f"**{change.status.upper()}** · `{change.stable_id}`" + (f" · section {where}" if where else ""))
            if change.status == "changed":
                st.markdown(_html_word_diff(change.old.text, change.new.text), unsafe_allow_html=True)
                if change.field_changes:
                    st.dataframe(
                        [{"Field": fc.label, report.old_label: fc.old or "—", report.new_label: fc.new or "—"}
                         for fc in change.field_changes],
                        hide_index=True, use_container_width=True,
                    )
            elif change.status == "added":
                st.markdown(f"<ins style='background:#dcf5e3;color:#14532d;text-decoration:none'>"
                            f"{html.escape(change.new.text)}</ins>", unsafe_allow_html=True)
            elif change.status == "removed":
                st.markdown(f"<del style='background:#fde2e1;color:#8a1c1c'>{html.escape(change.old.text)}</del>",
                            unsafe_allow_html=True)
            else:
                st.write(change.new.text)


def render_research_details() -> None:
    st.header("Research & Technical Details")
    st.caption(
        "Detailed extraction structures, graph diagnostics, review state, and "
        "traceability. These views expose the existing research outputs."
    )
    result = st.session_state.get("extraction_result")
    if result is None:
        st.info("Extract a policy to make its technical details available.")
        return

    relationships_tab, structure_tab, review_tab, graph_tab, fragments_tab = st.tabs(
        ["Relationships", "Document Structure", "Review & Terminology", "Graphs & Diagnostics", "Fragments"]
    )

    with relationships_tab:
        st.subheader("Fragment relationships")
        if result.fragment_relationships:
            st.dataframe(
                [
                    {"Source": r.source_fragment_id, "Type": r.relationship_type.value,
                     "Target": r.target_fragment_id, "Resolved": r.resolved,
                     "Decision": r.decision_category.value if r.decision_category else "",
                     "Confidence": r.confidence, "Review": r.review_required,
                     "Explanation": r.explanation,
                     "Supporting": ", ".join(r.supporting_signals),
                     "Contradictory": ", ".join(r.contradictory_signals)}
                    for r in result.fragment_relationships
                ],
                hide_index=True, use_container_width=True,
            )
        else:
            st.info("No cross-fragment relationships recorded.")

    with structure_tab:
        st.subheader("Extracted tables")
        if result.tables:
            for table in result.tables:
                st.markdown(
                    f"### {table.table_id}"
                    + (f": {table.caption}" if table.caption else "")
                    + (f" *(Document: {table.document_name})*" if table.document_name else "")
                )
                if table.uncertain:
                    st.warning(f"Table uncertainty: {table.uncertainty_reason}")
                if table.rows:
                    st.dataframe(table.rows, use_container_width=True)
                if table.footnotes:
                    st.caption("Footnotes: " + " | ".join(table.footnotes))
        else:
            st.info("No tables were extracted.")
        if result.unclassified_statements:
            st.subheader("Unclassified statements")
            st.dataframe(
                [{"Section": s.section_title, "Page": s.page, "Text": s.text} for s in result.unclassified_statements],
                hide_index=True, use_container_width=True,
            )

    with review_tab:
        st.subheader("Manual review")
        review_requirements = [r for r in result.requirements if r.review_required]
        if not review_requirements and not result.validation_issues:
            st.success("No requirements or validation issues flagged for manual review.")
        for requirement in review_requirements:
            st.markdown(f"### {requirement.requirement_id}: {requirement.requirement_text}")
            if requirement.review_reasons:
                st.warning("; ".join(requirement.review_reasons))
        if result.validation_issues:
            st.markdown("### Validation Issues")
            for issue in result.validation_issues:
                st.markdown(f"- `[{issue.category.value}]` ({issue.severity}): {issue.message}")

        st.subheader("Terminology normalization")
        all_mappings = [
            (fragment.fragment_id, mapping)
            for fragment in result.fragments
            for mapping in fragment.terminology_mappings
        ]
        if all_mappings:
            from src.models import MappingStatus

            for index, (fragment_id, mapping) in enumerate(all_mappings):
                term_col, accept_col, reject_col = st.columns([3, 1, 1])
                term_col.markdown(
                    f"**{fragment_id}**: `{mapping.original_term}` → "
                    f"**{mapping.suggested_canonical_term}** "
                    f"(`{mapping.taxonomy_concept_id}`, `{mapping.match_type}`)"
                )
                term_col.caption(
                    f"Confidence: {mapping.mapping_confidence} · Status: {mapping.mapping_status.value}"
                )
                if mapping.mapping_status == MappingStatus.PENDING_REVIEW:
                    if accept_col.button("Accept", key=f"acc_{fragment_id}_{index}"):
                        mapping.mapping_status = MappingStatus.ACCEPTED
                        st.rerun()
                    if reject_col.button("Reject", key=f"rej_{fragment_id}_{index}"):
                        mapping.mapping_status = MappingStatus.REJECTED
                        st.rerun()
        else:
            st.info("No taxonomy terminology mappings proposed for this document.")

    with graph_tab:
        st.subheader("Graph statistics")
        c1, c2 = st.columns(2)
        c1.markdown("#### Context graph")
        c1.json(result.graph_stats)
        c2.markdown("#### Dependency graph")
        c2.json(result.dependency_graph_stats)
        graph_report = result.graph_quality_report
        if graph_report:
            st.subheader("Graph quality")
            context_col, requirement_col = st.columns(2)
            context_col.json(graph_report.context_graph.model_dump())
            requirement_col.json(graph_report.requirement_graph.model_dump())
            if graph_report.limitations:
                st.info(" ".join(graph_report.limitations))
        if result.policy_metadata:
            st.subheader("Policy metadata record")
            st.json(result.policy_metadata.model_dump())

    with fragments_tab:
        st.subheader("All fragments")
        st.dataframe(
            [
                {"Fragment": f.fragment_id, "Kind": f.fragment_kind, "Primary attribute": f.primary_attribute.value,
                 "Anchor": f.is_anchor, "Page": f.page, "Section": f.section_number or f.section_id,
                 "Text": f.text}
                for f in result.fragments
            ],
            hide_index=True, use_container_width=True,
        )
        st.subheader("Unresolved fragments")
        if result.unresolved_fragments:
            st.dataframe(
                [{"Fragment": f.fragment_id, "Primary attribute": f.primary_attribute.value,
                  "Page": f.page, "Section": f.section_number or f.section_id, "Text": f.text}
                 for f in result.unresolved_fragments],
                hide_index=True, use_container_width=True,
            )
        else:
            st.success("All requirement-bearing fragments were associated.")


# --------------------------------------------------------------------------- main


def main() -> None:
    file_registry = _file_registry()
    database_registry, _ = _database_state()
    if "page" not in st.session_state:
        st.session_state["page"] = "overview"

    result = st.session_state.get("extraction_result")
    run = st.session_state.get("evaluation_run")
    done = {
        "upload": result is not None,
        "requirements": result is not None,
        "graphs": result is not None,
        "evaluate": run is not None,
        "results": run is not None,
        "evidence": bool(file_registry.list_sources()),
        "library": bool(_document_store().policies()),
    }
    with st.sidebar:
        st.title("AI for Controls")
        labels = {key: label + (" ✅" if done.get(key) else "") for key, label in PAGES}
        st.radio("Workflow", [key for key, _ in PAGES], format_func=labels.get, key="page")

    page = st.session_state["page"]
    if page == "overview":
        render_overview(file_registry)
    elif page == "upload":
        render_upload()
    elif page == "requirements":
        render_requirements()
    elif page == "graphs":
        render_graphs()
    elif page == "evaluate":
        render_evaluate(file_registry)
    elif page == "results":
        render_results()
    elif page == "evidence":
        render_evidence(file_registry, database_registry)
    elif page == "library":
        render_library()
    else:
        render_research_details()


main()
