from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

from src.db_connector import BankDatabaseRegistry
from src.file_connector import FileEvidenceRegistry
from src.models import ExtractionResult


st.set_page_config(
    page_title="AI for Controls",
    page_icon="🏦",
    layout="wide",
)


def _file_registry() -> FileEvidenceRegistry:
    if "file_registry" not in st.session_state:
        st.session_state["file_registry"] = FileEvidenceRegistry()
    return st.session_state["file_registry"]


def _database_state():
    if "_ui_database_registry" not in st.session_state:
        st.session_state["_ui_database_registry"] = BankDatabaseRegistry()
    if "_ui_database_statuses" not in st.session_state:
        st.session_state["_ui_database_statuses"] = st.session_state[
            "_ui_database_registry"
        ].inspect_all()
    if "_ui_database_sample_rows" not in st.session_state:
        st.session_state["_ui_database_sample_rows"] = {}
    return (
        st.session_state["_ui_database_registry"],
        st.session_state["_ui_database_statuses"],
    )


def render_overview(file_registry: FileEvidenceRegistry) -> None:
    st.header("Overview")
    st.caption(
        "A traceable workflow for reconstructing control requirements, managing "
        "evidence, and evaluating controls."
    )

    extraction_result = st.session_state.get("extraction_result")
    sources = file_registry.list_sources()
    discovered_files = sum(source.total_files_discovered for source in sources)
    parsed_files = sum(source.parsed_count for source in sources)
    reports = st.session_state.get("step3_reports")

    policy_status = "Requirements ready" if extraction_result else "Not extracted"
    evidence_status = (
        f"{len(sources)} registered source{'s' if len(sources) != 1 else ''}"
        if sources
        else "No sources registered"
    )
    evaluation_status = "Results available" if reports else "Not run"

    policy_col, evidence_col, evaluation_col = st.columns(3)
    with policy_col:
        st.metric("Policy & requirements", policy_status)
        if extraction_result:
            metadata = extraction_result.metadata
            st.caption(
                f"{metadata.document_name} · "
                f"{len(extraction_result.requirements)} reconstructed requirements"
            )
        else:
            st.caption("Upload a policy and explicitly start extraction.")
    with evidence_col:
        st.metric("Evidence management", evidence_status)
        st.caption(
            f"{discovered_files} files discovered · {parsed_files} parsed"
        )
    with evaluation_col:
        st.metric("Control evaluation", evaluation_status)
        if reports:
            st.caption(f"{len(reports)} requirement evaluation results")
        else:
            st.caption("Evaluation is started explicitly from its own view.")

    st.subheader("Workflow")
    step1, step2, step3 = st.columns(3)
    with step1:
        st.markdown("**1 · Policy and requirements**")
        st.write("Upload a policy, extract requirements, and inspect source traceability.")
    with step2:
        st.markdown("**2 · Evidence management**")
        st.write("Register available evidence sources and inspect registered content.")
    with step3:
        st.markdown("**3 · Control evaluation**")
        st.write("Select an evaluation mode and review verdicts, explanations, and proof.")


def render_evidence_management(
    file_registry: FileEvidenceRegistry, db_registry: BankDatabaseRegistry
) -> None:
    st.header("Evidence Management")
    st.caption(
        "Inspect configured databases and explicitly register or refresh unstructured "
        "evidence. Database access remains read-only."
    )

    with st.container(border=True):
        st.subheader("Structured evidence · databases")
        statuses = st.session_state["_ui_database_statuses"]
        if st.button("Refresh database status", key="db_refresh_status"):
            statuses = db_registry.inspect_all()
            st.session_state["_ui_database_statuses"] = statuses
            st.session_state["_ui_database_sample_rows"] = {}
            st.success("Database status refreshed.")
        for status in statuses.values():
            if status.connected:
                st.success(f"**{status.db_name}** — {status.table_count} tables")
            else:
                st.error(f"**{status.db_name}** — {status.error}")
        if any(status.connected for status in statuses.values()):
            selected_database = st.selectbox(
                "Inspect Database",
                [key for key, status in statuses.items() if status.connected],
                key="sidebar_db_select",
            )
            selected_status = statuses[selected_database]
            if selected_status.tables:
                selected_table_label = st.selectbox(
                    "Inspect Table",
                    [
                        f"{table.table_name} ({table.row_count} rows)"
                        for table in selected_status.tables
                    ],
                    key="sidebar_tbl_select",
                )
                selected_table = selected_table_label.split(" (")[0]
                table_info = next(
                    table
                    for table in selected_status.tables
                    if table.table_name == selected_table
                )
                st.caption(
                    "Columns: "
                    + ", ".join(
                        f"`{column.name}` ({column.data_type})"
                        for column in table_info.columns
                    )
                )
                if st.checkbox("Preview sample rows", key="sidebar_preview_rows"):
                    sample_cache: Dict[str, Any] = st.session_state[
                        "_ui_database_sample_rows"
                    ]
                    cache_key = f"{selected_database}:{selected_table}"
                    if cache_key not in sample_cache:
                        sample_cache[cache_key] = db_registry.connectors[
                            selected_database
                        ].get_sample_rows(selected_table, limit=5)
                    st.dataframe(
                        sample_cache[cache_key],
                        use_container_width=True,
                    )

    with st.container(border=True):
        st.subheader("Unstructured evidence · file sources")
        workspace_root = Path(".").resolve()
        directory_input = st.text_input(
            "Directory path (relative to workspace)",
            value="ai_controls_unstructured_sample_evidence/data_archival",
            key="unstruct_dir_input",
        )
        domain_input = st.text_input(
            "Domain label",
            value="data_archival",
            key="unstruct_domain_input",
        )
        role_input = st.selectbox(
            "Source role",
            [
                "Infer from file name/type",
                "policy",
                "procedure",
                "execution",
                "correspondence",
                "unknown",
            ],
            key="unstruct_source_role",
        )
        scope_input = st.text_input(
            "Declared source scope (optional)",
            key="unstruct_source_scope",
        )
        entities_input = st.text_input(
            "Applicable entity IDs (comma-separated, optional)",
            key="unstruct_applicable_entities",
        )
        actor_role_input = st.text_input(
            "Declared actor role (optional)",
            key="unstruct_actor_role",
        )
        authority_enabled = st.checkbox(
            "Declare source authority level",
            key="unstruct_authority_enabled",
        )
        authority_level_input = (
            st.number_input(
                "Authority level (0-100)",
                min_value=0,
                max_value=100,
                value=50,
                key="unstruct_authority_level",
            )
            if authority_enabled
            else None
        )
        register_col, refresh_col = st.columns(2)
        if register_col.button("Register Directory", key="btn_reg_dir"):
            candidate_path = (workspace_root / directory_input).resolve()
            if (
                not candidate_path.is_relative_to(workspace_root)
                or not candidate_path.exists()
                or not candidate_path.is_dir()
            ):
                st.error("Invalid directory path inside workspace.")
            else:
                source_id = f"src-{len(file_registry.list_sources()) + 1}"
                try:
                    applicable_entities = [
                        value.strip().upper()
                        for value in entities_input.split(",")
                        if value.strip()
                    ]
                    summary = file_registry.register_source(
                        source_id,
                        candidate_path,
                        domain=domain_input or candidate_path.name,
                        source_role=(
                            None
                            if role_input == "Infer from file name/type"
                            else role_input
                        ),
                        source_scope=scope_input.strip() or None,
                        actor_role=actor_role_input.strip() or None,
                        authority_level=(
                            int(authority_level_input)
                            if authority_level_input is not None
                            else None
                        ),
                        applicable_entities=applicable_entities,
                    )
                    selected_for_evaluation = st.session_state.get(
                        "step3_evidence_sources"
                    )
                    if selected_for_evaluation is not None:
                        source_label = (
                            f"{summary.domain} — {summary.source_name} "
                            f"({summary.source_id})"
                        )
                        st.session_state["step3_evidence_sources"] = list(
                            dict.fromkeys(
                                [*selected_for_evaluation, source_label]
                            )
                        )
                    st.success(
                        f"Registered {summary.source_name}: "
                        f"{summary.parsed_count}/{summary.total_files_discovered} parsed."
                    )
                except Exception as exc:
                    st.error(f"Registration failed: {exc}")
        if refresh_col.button("Refresh All", key="btn_ref_dirs"):
            file_registry.refresh_all()
            st.info("Refreshed all unstructured sources.")

        sources = file_registry.list_sources()
        if not sources:
            st.caption("No unstructured source directories registered yet.")
        else:
            for source in sources:
                st.markdown(
                    f"- **{source.domain}** (`{source.source_name}`): "
                    f"{source.total_files_discovered} files "
                    f"({source.parsed_count} parsed, {source.failed_count} failed, "
                    f"{source.unsupported_count} unsupported, "
                    f"{source.duplicate_count} dup)"
                )
                for error in source.errors:
                    st.warning(error)

            all_documents = file_registry.list_documents()
            domains = ["All"] + sorted(
                {document.domain for document in all_documents if document.domain}
            )
            formats = ["All"] + sorted(
                {
                    document.file_type
                    for document in all_documents
                    if document.file_type
                }
            )
            selected_domain = st.selectbox(
                "Filter by Domain",
                domains,
                key="unstruct_filter_dom",
            )
            selected_format = st.selectbox(
                "Filter by Format",
                formats,
                key="unstruct_filter_fmt",
            )
            filtered_documents = file_registry.list_documents(
                domain=selected_domain,
                file_type=selected_format,
            )
            if filtered_documents:
                selected_document_label = st.selectbox(
                    "Inspect Document",
                    [
                        f"{document.document_id} — {document.document_name} "
                        f"[{document.parse_status}]"
                        for document in filtered_documents
                    ],
                    key="unstruct_sel_doc",
                )
                document_id = selected_document_label.split(" — ")[0]
                selected_document = file_registry.get_document(document_id)
                if selected_document:
                    st.json(selected_document.metadata.model_dump())
                    if selected_document.full_text:
                        st.text_area(
                            "Extracted Text Preview",
                            selected_document.full_text[:2000],
                            height=150,
                        )
                    if st.checkbox(
                        "Show Content Units & Provenance",
                        key="unstruct_show_units",
                    ):
                        st.json(
                            [
                                unit.model_dump()
                                for unit in selected_document.content_units[:20]
                            ]
                        )


def _requirement_table_rows(result: ExtractionResult) -> List[Dict[str, Any]]:
    return [
        {
            "Requirement ID": requirement.requirement_id,
            "Document": ", ".join(requirement.document_ids),
            "Source ID": requirement.source_identifier,
            "Requirement": requirement.requirement_text,
            "Actor": requirement.actor,
            "Modality": requirement.modality.value,
            "Action": requirement.action,
            "Object": requirement.object,
            "Condition": requirement.condition,
            "Frequency": requirement.frequency,
            "Deadline": requirement.deadline,
            "Exception": requirement.exception,
            "Scope": requirement.scope,
            "Review": requirement.review_required,
        }
        for requirement in result.requirements
    ]


def _render_requirement_detail(
    result: ExtractionResult, requirement_id: str
) -> None:
    requirement = next(
        item
        for item in result.requirements
        if item.requirement_id == requirement_id
    )
    st.subheader(requirement.requirement_id)
    st.markdown("**Reconstructed requirement**")
    st.write(requirement.requirement_text)
    if requirement.original_requirement_text:
        st.markdown("**Original source wording**")
        st.write(requirement.original_requirement_text)
    if (
        requirement.normalized_requirement_text
        and requirement.normalized_requirement_text != requirement.requirement_text
    ):
        st.markdown("**Normalized text**")
        st.write(requirement.normalized_requirement_text)

    st.markdown("**Structured attributes**")
    attribute_rows = [
        ("Source identifier", requirement.source_identifier),
        ("Action", requirement.action),
        ("Object", requirement.object),
        ("Actor", requirement.actor),
        ("Scope", requirement.scope),
        ("Frequency", requirement.frequency),
        ("Time period", requirement.time_period),
        ("Retention period", requirement.retention_period),
        ("Retention start point", requirement.retention_start_point),
        ("Deadline", requirement.deadline),
        ("Modality", requirement.modality.value),
        ("Condition", requirement.condition),
        ("Conditions", requirement.conditions),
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
        [
            {
                "Attribute": name,
                "Value": "Not specified" if value is None else str(value),
            }
            for name, value in attribute_rows
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("**Confidence and review**")
    confidence_columns = st.columns(3)
    confidence_columns[0].metric("Overall confidence", requirement.confidence)
    confidence_columns[1].metric(
        "Review required",
        "Yes" if requirement.review_required else "No",
    )
    confidence_columns[2].metric("Source fragments", len(requirement.source_fragments))
    if requirement.review_reasons:
        st.warning("\n".join(requirement.review_reasons))
    if requirement.contradictions:
        for contradiction in requirement.contradictions:
            st.error(
                f"Contradiction ({contradiction.attribute}): "
                f"{' vs '.join(contradiction.values)} — "
                f"{contradiction.explanation}"
            )
    if requirement.association_explanation:
        st.caption(f"Stage 4 association: {requirement.association_explanation}")
    with st.expander("Confidence breakdown"):
        st.json(requirement.confidence_breakdown.model_dump())

    dependency_edges = [
        dependency
        for dependency in result.dependencies
        if dependency.source_requirement_id == requirement_id
        or dependency.target_requirement_id == requirement_id
    ]
    if dependency_edges:
        requirement_texts = {
            item.requirement_id: item.requirement_text
            for item in result.requirements
        }
        st.markdown("**Stage 7 requirement dependencies**")
        for dependency in dependency_edges:
            source_text = requirement_texts.get(
                dependency.source_requirement_id, ""
            )[:90]
            target_text = requirement_texts.get(
                dependency.target_requirement_id, ""
            )[:90]
            score = (f"similarity `{dependency.semantic_similarity}`" if getattr(dependency, "review_only", False)
                     else f"confidence `{dependency.confidence}`")
            st.markdown(
                f"- **{dependency.source_requirement_id}** "
                f"`[{dependency.relationship_type.value}]` "
                f"**{dependency.target_requirement_id}** "
                f"({score}, "
                f"review required: `{dependency.review_required}`): "
                f"{dependency.explanation}  \n"
                f"Evidence: \"{dependency.evidence}\"  \n"
                f"Source: {source_text}  \nTarget: {target_text}"
            )

    st.markdown("**Source traceability**")
    if requirement.source_fragments:
        for source in requirement.source_fragments:
            table_info = ""
            if source.table_id:
                table_info = (
                    f", Table: `{source.table_id}` Row `{source.row_index}`"
                )
                if source.col_index is not None:
                    table_info += f" Column `{source.col_index}`"
                if source.column_header:
                    table_info += f" [{source.column_header}]"
            st.markdown(
                f"- `[{source.fragment_id}]` "
                f"(Document: `{source.document_name}`, Page: `{source.page}`, "
                f"Section: `{source.section}`{table_info}, "
                f"Attribute: `{source.attribute}`): \"{source.text}\""
            )
    else:
        st.info("No source fragments are linked to this requirement.")

    if requirement.attribute_provenance and st.checkbox(
        "Show Attribute-Level Provenance",
        key=f"prov_{requirement.requirement_id}",
    ):
        for attribute, references in requirement.attribute_provenance.items():
            descriptions = []
            for reference in references:
                details = (
                    f"{reference.fragment_id} (Document: {reference.document_name}, "
                    f"Section: {reference.section or 'N/A'}"
                )
                if reference.table_id:
                    details += (
                        f", Table: {reference.table_id}, Row {reference.row_index}"
                    )
                    if reference.col_index is not None:
                        details += f", Column {reference.col_index}"
                    if reference.column_header:
                        details += f" [{reference.column_header}]"
                else:
                    details += f", Method: {reference.extraction_method}"
                details += f': "{reference.text}")'
                descriptions.append(details)
            st.markdown(f"- **{attribute}**: {'; '.join(descriptions)}")


def _render_policy_metadata_form(result: ExtractionResult) -> None:
    metadata = result.policy_metadata
    st.subheader("Policy metadata")
    if metadata is None:
        st.info("No policy metadata available.")
        return
    st.markdown(
        f"**Document ID:** `{metadata.document_id}` | "
        f"**Status:** `{metadata.document_status.value}` | "
        f"**Confidence:** `{metadata.metadata_extraction_confidence}`"
    )
    with st.form("edit_policy_metadata"):
        policy_name = st.text_input(
            "Policy Name",
            value=metadata.policy_name or "",
        )
        department = st.text_input(
            "Department",
            value=metadata.department or "",
        )
        version = st.text_input("Version", value=metadata.version or "")
        effective_date = st.text_input(
            "Effective Date",
            value=metadata.effective_date or "",
        )
        if st.form_submit_button("Save Metadata Corrections"):
            metadata.policy_name = policy_name or None
            metadata.department = department or None
            metadata.version = version or None
            metadata.effective_date = effective_date or None
            metadata.metadata_source = "manually_supplied"
            st.success("Metadata updated.")


def _clear_policy_results() -> None:
    """A previous document's extraction and evaluation cannot describe a new selection."""
    st.session_state.pop("extraction_result", None)
    st.session_state.pop("step3_reports", None)


def render_policy_requirements() -> None:
    st.header("Policy & Requirements")
    st.caption(
        "Upload a policy, explicitly run deterministic extraction, and inspect each "
        "reconstructed requirement with its source and provenance."
    )
    uploaded_files = st.file_uploader(
        "Upload one or more control documents",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
        on_change=_clear_policy_results,
        help=(
            "Supported formats: PDF (including scanned PDFs via OCR if Tesseract "
            "is installed), DOCX, TXT, Markdown"
        ),
    )
    if uploaded_files:
        total_bytes = sum(uploaded_file.size for uploaded_file in uploaded_files)
        names = ", ".join(uploaded_file.name for uploaded_file in uploaded_files)
        st.info(
            f"Selected {len(uploaded_files)} file(s): **{names}** "
            f"({total_bytes:,} bytes)"
        )
        if st.button("Start Extraction", type="primary"):
            _clear_policy_results()
            with st.status(
                "Running extraction pipeline...",
                expanded=True,
            ) as status:
                try:
                    from src.pipeline import ControlExtractionPipeline

                    pipeline = ControlExtractionPipeline()
                    if len(uploaded_files) == 1:
                        result = pipeline.run_bytes(
                            uploaded_files[0].getvalue(),
                            uploaded_files[0].name,
                        )
                    else:
                        batch = [
                            (uploaded_file.getvalue(), uploaded_file.name)
                            for uploaded_file in uploaded_files
                        ]
                        result = pipeline.run_bytes_batch(batch)
                    st.session_state["extraction_result"] = result
                    st.session_state["semantic_mode"] = (
                        "Local MiniLM + rules" if pipeline.embedding_provider else "Rules only")
                    status.update(
                        label="Extraction complete!",
                        state="complete",
                        expanded=False,
                    )
                except Exception as exc:
                    status.update(
                        label="Extraction failed",
                        state="error",
                        expanded=True,
                    )
                    st.exception(exc)

    result = st.session_state.get("extraction_result")
    if result is None:
        st.info("Upload a policy document and start extraction to view requirements.")
        return

    metadata = result.metadata
    st.subheader(metadata.document_name)
    if st.session_state.get("semantic_mode"):
        st.caption(f"Matching method · {st.session_state['semantic_mode']}")
    st.caption(
        f"File type: {metadata.file_type} · "
        f"Extraction status: {metadata.extraction_status.value}"
    )
    metric_columns = st.columns(5)
    metric_columns[0].metric("Sections", metadata.num_sections)
    metric_columns[1].metric("Fragments", metadata.num_fragments)
    metric_columns[2].metric("Requirements", metadata.num_requirements)
    metric_columns[3].metric("Review required", metadata.num_review_required)
    metric_columns[4].metric(
        "Unresolved fragments",
        metadata.num_unresolved_fragments,
    )

    if len(result.document_results) > 1:
        st.caption("Each document was evaluated separately for requirement extraction and dependencies.")
        st.dataframe([
            {"Document": item["document_name"], "Fragments": item["num_fragments"],
             "Requirements": item["num_single_doc_requirements"]}
            for item in result.document_results
        ], hide_index=True)

    for warning in metadata.warnings:
        st.warning(warning)

    st.subheader("Reconstructed requirements")
    if result.requirements:
        st.dataframe(
            _requirement_table_rows(result),
            use_container_width=True,
            hide_index=True,
        )
        requirement_ids = [item.requirement_id for item in result.requirements]
        selected_requirement_id = st.selectbox(
            "Inspect an individual requirement",
            requirement_ids,
            format_func=lambda req_id: next(
                (
                    f"{item.requirement_id} — {item.requirement_text[:100]}"
                    for item in result.requirements
                    if item.requirement_id == req_id
                ),
                req_id,
            ),
            key="policy_requirement_select",
        )
        _render_requirement_detail(result, selected_requirement_id)
    else:
        st.info("No requirements were reconstructed from this document.")

    _render_policy_metadata_form(result)
    st.download_button(
        "Download Extracted JSON",
        data=result.model_dump_json(indent=2),
        file_name=f"{metadata.document_name}_requirements.json",
        mime="application/json",
    )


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
        [
            "Relationships",
            "Document Structure",
            "Review & Terminology",
            "Graphs & Diagnostics",
            "Fragments",
        ]
    )

    with relationships_tab:
        st.subheader("Requirement dependencies")
        if result.dependencies:
            conflicts = [
                dependency
                for dependency in result.dependencies
                if dependency.relationship_type.value == "CONFLICTS_WITH"
            ]
            duplicates = [
                dependency
                for dependency in result.dependencies
                if dependency.relationship_type.value == "DUPLICATES"
            ]
            if conflicts or duplicates:
                st.markdown(
                    f"**Summary:** `{len(conflicts)}` conflict(s), "
                    f"`{len(duplicates)}` duplicate(s)"
                )
            proposed = [d for d in result.dependencies if getattr(d, "review_only", False)]
            if proposed:
                st.info(f"{len(proposed)} suggested links need review and are excluded from evaluation.")
            for dependency in proposed + [d for d in result.dependencies if not getattr(d, "review_only", False)]:
                suggested = getattr(dependency, "review_only", False)
                with st.expander(
                    ("Review only · " if suggested else "") +
                    f"{dependency.source_requirement_id} "
                    f"[{dependency.relationship_type.value}] "
                    f"{dependency.target_requirement_id}"
                ):
                    st.markdown(
                        f"**Source document:** "
                        f"{dependency.source_document_name or 'N/A'}  \n"
                        f"**Target document:** "
                        f"{dependency.target_document_name or 'N/A'}  \n"
                        f"**Review required:** {dependency.review_required}"
                    )
                    if not suggested:
                        st.write("Confidence", dependency.confidence)
                    st.write(dependency.explanation)
                    if getattr(dependency, "review_only", False):
                        st.info("Review only. Excluded from automated evaluation.")
                        st.write("Applies when", dependency.applicability)
                        if getattr(dependency, "applicable_action", None):
                            st.write("Applies only to", dependency.applicable_action,
                                     "in", dependency.applicable_requirement_id)
                        st.write("Embedding similarity", dependency.semantic_similarity)
                    st.write(f"Evidence: {dependency.evidence}")
        else:
            st.info("No inter-requirement dependencies were detected.")

        st.subheader("Fragment relationships")
        if result.fragment_relationships:
            suggestions = [r for r in result.fragment_relationships if getattr(r, "retrieval_rank", None) and not r.resolved]
            if suggestions:
                st.info("These possible matches are for review. The extracted requirements remain unchanged.")
                for match in suggestions:
                    source, target = match.source_reference, match.target_reference
                    with st.expander(
                        f"Suggested anchor {match.retrieval_rank} · {source.fragment_id} → "
                        f"{target.fragment_id} · Similarity {match.semantic_similarity:.3f}"
                    ):
                        st.markdown("**Supporting passage**")
                        st.caption(f"{source.document_name} · {source.section_title or source.section or 'Unnumbered section'}")
                        st.text(source.text)
                        st.markdown("**Possible anchor**")
                        st.caption(f"{target.document_name} · {target.section_title or target.section or 'Unnumbered section'}")
                        st.text(target.text)
                        st.write(match.explanation)
                        st.write("Fields to check", ", ".join(match.supporting_signals))
                        for warning in match.contradictory_signals:
                            st.warning(warning)
            for relationship in result.fragment_relationships:
                if getattr(relationship, "retrieval_rank", None) and not relationship.resolved:
                    continue
                status_label = "Resolved" if relationship.resolved else "Unresolved"
                category = (
                    f" · Decision: {relationship.decision_category.value}"
                    if relationship.decision_category
                    else ""
                )
                with st.expander(
                    f"{relationship.source_fragment_id} "
                    f"[{relationship.relationship_type.value}] "
                    f"{relationship.target_fragment_id} · "
                    f"{status_label}{category}"
                ):
                    st.markdown(
                        f"**Confidence:** {relationship.confidence} · "
                        f"**Review required:** {relationship.review_required}"
                    )
                    st.write(relationship.explanation)
                    st.write(
                        f"Supporting: {', '.join(relationship.supporting_signals) or 'None'}"
                    )
                    st.write(
                        f"Contradictory: "
                        f"{', '.join(relationship.contradictory_signals) or 'None'}"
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
                    + (
                        f" *(Document: {table.document_name})*"
                        if table.document_name
                        else ""
                    )
                )
                if table.uncertain:
                    st.warning(f"Table uncertainty: {table.uncertainty_reason}")
                if table.rows:
                    st.dataframe(table.rows, use_container_width=True)
                if table.footnotes:
                    st.caption("Footnotes: " + " | ".join(table.footnotes))
        else:
            st.info("No tables were extracted.")

        st.subheader("Document sections")
        if result.sections:
            for section in result.sections:
                indentation = "  " * max(section.level - 1, 0)
                st.markdown(
                    f"{indentation}- **Section {section.number}**: "
                    f"{section.title} (Pages: "
                    f"{section.page_start}–{section.page_end})"
                )
        else:
            st.info("No document sections were extracted.")

    with review_tab:
        st.subheader("Manual review")
        review_requirements = [
            requirement
            for requirement in result.requirements
            if requirement.review_required
        ]
        if not review_requirements and not result.validation_issues:
            st.success(
                "No requirements or validation issues flagged for manual review."
            )
        for requirement in review_requirements:
            st.markdown(
                f"### {requirement.requirement_id}: "
                f"{requirement.requirement_text}"
            )
            if requirement.review_reasons:
                st.warning("; ".join(requirement.review_reasons))
        if result.validation_issues:
            st.markdown("### Validation Issues")
            for issue in result.validation_issues:
                st.markdown(
                    f"- `[{issue.category.value}]` ({issue.severity}): "
                    f"{issue.message}"
                )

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
                    f"Confidence: {mapping.mapping_confidence} · "
                    f"Status: {mapping.mapping_status.value}"
                )
                if mapping.mapping_status == MappingStatus.PENDING_REVIEW:
                    if accept_col.button(
                        "Accept",
                        key=f"acc_{fragment_id}_{index}",
                    ):
                        mapping.mapping_status = MappingStatus.ACCEPTED
                        st.rerun()
                    if reject_col.button(
                        "Reject",
                        key=f"rej_{fragment_id}_{index}",
                    ):
                        mapping.mapping_status = MappingStatus.REJECTED
                        st.rerun()
        else:
            st.info("No taxonomy terminology mappings proposed for this document.")

    with graph_tab:
        st.subheader("Graph quality")
        graph_report = result.graph_quality_report
        if graph_report:
            context_col, requirement_col = st.columns(2)
            context_col.markdown("#### Context Graph")
            context_col.json(graph_report.context_graph.model_dump())
            requirement_col.markdown("#### Requirement Graph")
            requirement_col.json(graph_report.requirement_graph.model_dump())
            if graph_report.limitations:
                st.info(" ".join(graph_report.limitations))
        else:
            st.info("No graph quality report is available.")
        st.subheader("Policy metadata record")
        if result.policy_metadata:
            st.json(result.policy_metadata.model_dump())
        else:
            st.info("No policy metadata is available.")

    with fragments_tab:
        st.subheader("All fragments")
        if result.fragments:
            for fragment in result.fragments:
                st.markdown(
                    f"- **{fragment.fragment_id}** "
                    f"(`{fragment.primary_attribute.value}`, "
                    f"Anchor: `{fragment.is_anchor}`, Page: `{fragment.page}`, "
                    f"Section: `{fragment.section_number or fragment.section_id}`): "
                    f"{fragment.text}"
                )
        else:
            st.info("No fragments were extracted.")

        st.subheader("Unresolved fragments")
        if result.unresolved_fragments:
            for fragment in result.unresolved_fragments:
                st.markdown(
                    f"- **{fragment.fragment_id}** "
                    f"(`{fragment.primary_attribute.value}`, "
                    f"Page: `{fragment.page}`, "
                    f"Section: `{fragment.section_number or fragment.section_id}`): "
                    f"{fragment.text}"
                )
        else:
            st.success("All requirement-bearing fragments were associated.")


def _render_evaluation_results() -> None:
    reports = st.session_state.get("step3_reports")
    if not reports:
        return

    st.subheader("Evaluation results")
    summary_rows = []
    for requirement_ir, report in reports:
        result = report.result
        summary_rows.append(
            {
                "Requirement ID": result.requirement_id,
                "Verdict": result.verdict.value,
                "Entity": result.entity_id,
                "As of": result.as_of,
                "Source status": report.source_status,
                "Binding": report.binding_status,
            }
        )
    st.dataframe(summary_rows, use_container_width=True, hide_index=True)

    manifest_rows = [
        {
            "Requirement": requirement_ir.requirement_id,
            "Source": item.document_name,
            "Path": item.source_path,
            "Type": item.file_type,
            "Role": item.source_role,
            "Parse status": item.parse_status,
            "Entities observed": ", ".join(item.observed_entities),
            "Coverage verified": item.coverage_verified,
            "Evaluation status": item.evaluation_status,
            "Matched atoms": item.matched_atom_count,
            "Rejected atoms": item.rejected_atom_count,
            "Rejection reasons": "; ".join(item.rejection_reasons),
        }
        for requirement_ir, report in reports
        for item in report.source_manifest
        if requirement_ir.requirement_id in item.requirements_used
    ]
    if manifest_rows:
        with st.expander("Selected evidence source manifest"):
            st.dataframe(manifest_rows, use_container_width=True)

    verdict_counts = {
        "PASS": 0,
        "FAIL": 0,
        "INCONCLUSIVE": 0,
        "NON_EVALUABLE": 0,
    }
    for _, report in reports:
        verdict = report.result.verdict.value
        verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1
    count_columns = st.columns(4)
    for column, verdict in zip(
        count_columns,
        ["PASS", "FAIL", "INCONCLUSIVE", "NON_EVALUABLE"],
    ):
        column.metric(verdict, verdict_counts[verdict])

    for requirement_ir, report in reports:
        evaluation = report.result
        with st.container(border=True):
            st.markdown(f"#### {requirement_ir.requirement_id} — `{evaluation.verdict.value}`")
            st.caption(
                requirement_ir.normalized.source_requirement.requirement_text
            )
            st.caption(
                f"Binding: {report.binding_status} — "
                f"{report.binding_reason or 'no binding reason provided'}"
            )
            st.caption(
                f"Mode/provider: {report.mode}/{report.configured_provider} → "
                f"{report.provider} · Model: {report.model_name} "
                f"({report.model_status}) · API calls: {report.actual_api_calls} · "
                f"Cache hits: {report.cache_hits} · Retries: {report.retry_attempts} · "
                f"Failures: {report.api_failures} · Tokens: "
                f"{report.input_tokens}/{report.output_tokens} in/out · "
                f"Latency: {report.latency_ms:.1f} ms"
            )
            if report.source_issues:
                st.warning("Evidence ingestion issues: " + "; ".join(report.source_issues))
            if evaluation.verdict.value == "PASS":
                st.success(evaluation.explanation_text)
            elif evaluation.verdict.value == "FAIL":
                st.error(evaluation.explanation_text)
            elif evaluation.verdict.value == "INCONCLUSIVE":
                st.warning(evaluation.explanation_text)
            else:
                st.info(evaluation.explanation_text)

            if evaluation.aspect_coverage:
                st.markdown("**Aspect Coverage**")
                st.dataframe(
                    [
                        {
                            "Aspect": str(coverage.aspect),
                            "Status": str(coverage.status),
                            "Evidence Count": len(coverage.atom_ids),
                        }
                        for coverage in evaluation.aspect_coverage
                    ],
                    use_container_width=True,
                )

            sufficiency = (
                evaluation.faithfulness.sufficiency_passed
                if evaluation.faithfulness
                else False
            )
            necessity = (
                evaluation.faithfulness.necessity_passed
                if evaluation.faithfulness
                else False
            )
            st.markdown(
                f"**Proof Core Atoms:** `{evaluation.minimal_core_atom_ids}` | "
                f"**Counterfactual Flip Set:** `{evaluation.counterfactual_flip_set}` | "
                f"**Sufficient:** `{sufficiency}` | **Necessary:** `{necessity}`"
            )
            if evaluation.evidence_requests:
                st.warning(
                    "Missing Evidence / Requests: "
                    + "; ".join(evaluation.evidence_requests)
                )
            if (
                evaluation.sensitivity
                and evaluation.sensitivity.label == "extraction_sensitive"
            ):
                st.info(
                    "Extraction Sensitivity: decisive uncertain fields = "
                    f"{evaluation.sensitivity.decisive_uncertain_fields}"
                )

            with st.expander("Proof trace and runtime diagnostics"):
                if evaluation.atom_results:
                    st.markdown("**Evaluated atoms and supporting evidence IDs**")
                    st.dataframe(
                        [
                            {
                                "Atom ID": atom.atom_id,
                                "Aspect": atom.aspect,
                                "Status": atom.status.value,
                                "Evidence atom IDs": atom.evidence_atom_ids,
                                "Explanation": atom.explanation,
                            }
                            for atom in evaluation.atom_results
                        ],
                        use_container_width=True,
                    )
                st.json(
                    {
                        "minimal_core_atom_ids": evaluation.minimal_core_atom_ids,
                        "counterfactual_flip_set": evaluation.counterfactual_flip_set,
                        "evidence_requests": evaluation.evidence_requests,
                        "conflicts": evaluation.conflicts,
                        "temporal_trace": evaluation.temporal_trace,
                        "faithfulness": (
                            evaluation.faithfulness.model_dump()
                            if evaluation.faithfulness
                            else None
                        ),
                        "sensitivity": (
                            evaluation.sensitivity.model_dump()
                            if evaluation.sensitivity
                            else None
                        ),
                    }
                )

                st.json(
                    {
                        "binding_status": report.binding_status,
                        "binding_reason": report.binding_reason,
                        "seeking_passes": report.seeking_passes,
                        "stop_reason": report.stop_reason,
                        "source_status": report.source_status,
                        "tasks_dispatched": [
                            task.model_dump() for task in report.tasks_dispatched
                        ],
                        "audit_steps_count": report.audit_steps_count,
                        "llm_agent_calls_made": report.llm_agent_calls_made,
                        "llm_cache_hits": report.llm_cache_hits,
                        "llm_replay_calls": report.llm_replay_calls,
                        "provider": report.provider,
                        "configured_provider": report.configured_provider,
                        "model_name": report.model_name,
                        "model_status": report.model_status,
                        "actual_api_calls": report.actual_api_calls,
                        "valid_model_responses": report.valid_model_responses,
                        "cache_hits": report.cache_hits,
                        "retry_attempts": report.retry_attempts,
                        "api_failures": report.api_failures,
                        "input_tokens": report.input_tokens,
                        "output_tokens": report.output_tokens,
                        "latency_ms": report.latency_ms,
                        "agent_outputs_rejected": report.agent_outputs_rejected,
                        "agent_outputs_overridden": report.agent_outputs_overridden,
                        "sql_queries_executed": report.sql_queries_executed,
                        "doc_chunks_retrieved": report.doc_chunks_retrieved,
                        "source_issues": report.source_issues,
                    }
                )
                if report.cross_source_interpretations:
                    st.markdown("**Cross-source interpretations (diagnostic only)**")
                    st.json(
                        [
                            interpretation.model_dump(mode="json")
                            for interpretation in report.cross_source_interpretations
                        ]
                    )
                if report.source_manifest:
                    st.markdown("**Sources used by this evaluation**")
                    st.dataframe(
                        [item.model_dump() for item in report.source_manifest],
                        use_container_width=True,
                        hide_index=True,
                    )


def render_control_evaluation(file_registry: FileEvidenceRegistry) -> None:
    st.header("Control Evaluation")
    st.caption(
        "Evaluate reconstructed requirements against registered evidence. "
        "M1 is offline deterministic evaluation; M4 uses the configured Gemini path."
    )
    extraction_result = st.session_state.get("extraction_result")
    if extraction_result is None:
        st.info("Extract a policy before starting control evaluation.")
        _render_evaluation_results()
        return

    st.subheader("Evaluation settings")
    mode_col, entity_col, date_col = st.columns(3)
    evaluation_mode = mode_col.selectbox(
        "Evaluation Mode",
        ["M4", "M1"],
        index=0,
        key="step3_mode",
    )
    entity_id = entity_col.text_input(
        "Target Entity ID",
        value="ENT-001",
        key="step3_entity",
    )
    as_of = date_col.text_input(
        "As-Of Date (YYYY-MM-DD)",
        value="2026-11-28",
        key="step3_as_of",
    )

    source_labels = {
        f"{source.domain} — {source.source_name} ({source.source_id})": source.source_id
        for source in file_registry.list_sources()
    }
    if "step3_evidence_sources" not in st.session_state:
        st.session_state["step3_evidence_sources"] = list(source_labels.keys())
    selected_source_labels = st.multiselect(
        "Registered evidence sources",
        options=list(source_labels.keys()),
        key="step3_evidence_sources",
        help="Only selected, successfully extracted evidence is passed to the Step 3 agents.",
    )
    st.caption(
        "M4 provider availability and runtime diagnostics are shown after an "
        "explicit run. Selecting M4 alone does not make a provider call."
    )

    if st.button("Run Step 3 Evaluation", type="primary", key="run_step3_btn"):
        from src.evaluation.agents.governance import GovernanceController
        from src.evaluation.agents.orchestrator import EvidenceOrchestrator
        from src.evaluation.compiler import RequirementIRCompiler
        from src.evaluation.coverage import CoverageRegistry

        evidence_chunks, log_lines_by_source, source_manifest = (
            file_registry.select_evidence(
                [source_labels[label] for label in selected_source_labels]
            )
        )
        core_path = Path("bank_core.db")
        archive_path = Path("bank_archive.db")
        database_registry = None
        if core_path.exists() or archive_path.exists():
            database_registry = BankDatabaseRegistry(".")

        compiler = RequirementIRCompiler()
        requirement_irs = compiler.compile_all(
            extraction_result.requirements,
            extraction_result.dependencies,
        )
        orchestrator = EvidenceOrchestrator(
            db_registry=database_registry,
            coverage=CoverageRegistry(),
            governance=GovernanceController(),
            mode=evaluation_mode,
        )
        evaluation_reports = []
        for requirement_ir in requirement_irs:
            report = orchestrator.evaluate_requirement(
                requirement_ir,
                entity_id=entity_id,
                doc_chunks=evidence_chunks,
                log_lines_by_source=log_lines_by_source,
                source_manifest=source_manifest,
                as_of=as_of,
            )
            evaluation_reports.append((requirement_ir, report))

        st.session_state["step3_reports"] = evaluation_reports
        st.session_state["step3_source_manifest"] = source_manifest
        st.success(
            f"Evaluation complete for {len(evaluation_reports)} requirement(s)."
        )

    _render_evaluation_results()


def main() -> None:
    file_registry = _file_registry()
    database_registry, _ = _database_state()

    st.title("AI for Controls")
    overview_tab, policy_tab, evidence_tab, evaluation_tab, research_tab = st.tabs(
        [
            "Overview",
            "Policy & Requirements",
            "Evidence Management",
            "Control Evaluation",
            "Research & Technical Details",
        ]
    )

    with overview_tab:
        render_overview(file_registry)
    with policy_tab:
        render_policy_requirements()
    with evidence_tab:
        render_evidence_management(file_registry, database_registry)
    with evaluation_tab:
        render_control_evaluation(file_registry)
    with research_tab:
        render_research_details()


main()
