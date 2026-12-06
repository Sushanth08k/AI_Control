from __future__ import annotations

import streamlit as st

from src.pipeline import ControlExtractionPipeline

st.set_page_config(
    page_title="AI for Controls — Control Requirement Extraction",
    layout="wide",
)


def render_stage1() -> None:
    st.title("AI for Controls — Stage 1: Document-Based Control Requirement Extraction")
    st.caption(
        "Hierarchical Graph-Based Control Requirement Reconstruction (PDF, DOCX, TXT, Markdown)"
    )

    SUPPORTED_TYPES = ["pdf", "docx", "txt", "md"]

    uploaded_files = st.file_uploader(
        "Upload one or more control documents",
        type=SUPPORTED_TYPES,
        accept_multiple_files=True,
        help="Supported formats: PDF (including scanned PDFs via OCR if Tesseract is installed), DOCX, TXT, Markdown",
    )

    if uploaded_files:
        total_bytes = sum(f.size for f in uploaded_files)
        names_str = ", ".join(f.name for f in uploaded_files)
        st.info(f"Selected {len(uploaded_files)} file(s): **{names_str}** ({total_bytes:,} bytes)")

        if st.button("Start Extraction", type="primary"):
            with st.status("Running extraction pipeline...", expanded=True) as status:
                st.write("Pre-Stage 1–Stage 7: Extracting metadata, parsing, discovering fragments, associating across documents, reconstructing & discovering dependencies...")
                pipeline = ControlExtractionPipeline()
                try:
                    if len(uploaded_files) == 1:
                        result = pipeline.run_bytes(uploaded_files[0].getvalue(), uploaded_files[0].name)
                    else:
                        batch = [(f.getvalue(), f.name) for f in uploaded_files]
                        result = pipeline.run_bytes_batch(batch)
                    st.session_state["extraction_result"] = result
                    status.update(label="Extraction complete!", state="complete", expanded=False)
                except Exception as e:
                    status.update(label="Extraction failed", state="error", expanded=True)
                    st.error(f"Error during extraction: {e}")

    if "extraction_result" in st.session_state:
        result = st.session_state["extraction_result"]
        meta = result.metadata

        st.divider()
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Sections", meta.num_sections)
        col2.metric("Fragments", meta.num_fragments)
        col3.metric("Requirements", meta.num_requirements)
        col4.metric("Review Required", meta.num_review_required)
        col5.metric("Unresolved Fragments", meta.num_unresolved_fragments)

        if meta.warnings:
            for w in meta.warnings:
                st.warning(w)

        st.download_button(
            label="Download Extracted JSON",
            data=result.model_dump_json(indent=2),
            file_name=f"{meta.document_name}_requirements.json",
            mime="application/json",
        )

        tab_reqs, tab_deps, tab_frag_rels, tab_tables, tab_meta, tab_tax, tab_gq, tab_review, tab_frags, tab_sections, tab_unresolved = st.tabs(
            [
                f"Reconstructed Requirements ({meta.num_requirements})",
                f"Requirement Dependencies ({len(result.dependencies)})",
                f"Fragment Relationships ({len(result.fragment_relationships)})",
                f"Tables ({len(result.tables)})",
                "Policy Metadata",
                "Terminology Normalization",
                "Graph Quality",
                f"Manual Review ({meta.num_review_required})",
                f"All Fragments ({meta.num_fragments})",
                f"Document Sections ({meta.num_sections})",
                f"Unresolved Fragments ({meta.num_unresolved_fragments})",
            ]
        )

        with tab_reqs:
            if not result.requirements:
                st.info("No requirements were reconstructed from this document.")
            req_text_map = {r.requirement_id: r.requirement_text for r in result.requirements}
            for req in result.requirements:
                badge = "⚠️ Review Required" if req.review_required else "✅ Verified"
                with st.expander(f"{req.requirement_id} — {req.requirement_text[:100]} [{badge}]", expanded=True):
                    st.markdown(f"**Reconstructed Requirement:** {req.requirement_text}")
                    if req.normalized_requirement_text and req.normalized_requirement_text != req.requirement_text:
                        st.markdown(f"**Normalized Text:** {req.normalized_requirement_text}")
                    c1, c2, c3, c4, c5 = st.columns(5)
                    c1.markdown(f"**Action:** `{req.action}`")
                    c2.markdown(f"**Actor:** `{req.actor}`")
                    c3.markdown(f"**Object:** `{req.object}`")
                    c4.markdown(f"**Scope:** `{req.scope}`")
                    c5.markdown(f"**Frequency:** `{req.frequency}`")

                    c6, c7, c8, c9 = st.columns(4)
                    c6.markdown(f"**Condition:** `{req.condition}`")
                    c7.markdown(f"**Deadline:** `{req.deadline}`")
                    c8.markdown(f"**Exception:** `{req.exception}`")
                    c9.markdown(f"**Confidence:** `{req.confidence}`")

                    if req.retention_period:
                        st.markdown(f"**Retention Period:** `{req.retention_period}` (Start: `{req.retention_start_point}`)")
                    if req.purpose:
                        st.markdown(f"**Purpose:** `{req.purpose}`")
                    st.markdown(f"**Stage 4 Association Explanation:** {req.association_explanation}")
                    if req.contradictions:
                        for contra in req.contradictions:
                            st.error(f"Contradiction ({contra.attribute}): {' vs '.join(contra.values)} — {contra.explanation}")
                    if req.review_reasons:
                        st.warning("Review Reasons: " + "; ".join(req.review_reasons))

                    outgoing_deps = [d for d in result.dependencies if d.source_requirement_id == req.requirement_id]
                    incoming_deps = [d for d in result.dependencies if d.target_requirement_id == req.requirement_id]
                    if outgoing_deps or incoming_deps:
                        st.markdown("**Stage 7 Requirement Dependencies:**")
                        for d in outgoing_deps:
                            tgt_txt = req_text_map.get(d.target_requirement_id, "")[:90]
                            st.markdown(
                                f"- Outgoing: `[{d.relationship_type.value}]` → **{d.target_requirement_id}** "
                                f"(`{d.source_document_name or 'N/A'}` → `{d.target_document_name or 'N/A'}`, "
                                f"Conf: `{d.confidence}`): \"{tgt_txt}\"  \n"
                                f"  *{d.explanation}*"
                            )
                        for d in incoming_deps:
                            src_txt = req_text_map.get(d.source_requirement_id, "")[:90]
                            perspective = (
                                f" (Derived perspective: `DEPENDS_ON` {d.source_requirement_id} — canonical edge `{d.source_requirement_id} → {d.relationship_type.value} → {d.target_requirement_id}`)"
                                if d.relationship_type.value == "PREREQUISITE_OF"
                                else ""
                            )
                            st.markdown(
                                f"- Incoming: **{d.source_requirement_id}** → `[{d.relationship_type.value}]`{perspective} "
                                f"(`{d.source_document_name or 'N/A'}` → `{d.target_document_name or 'N/A'}`, "
                                f"Conf: `{d.confidence}`): \"{src_txt}\"  \n"
                                f"  *{d.explanation}*"
                            )

                    st.markdown("**Source Traceability:**")
                    for src in req.source_fragments:
                        tbl_info = f", Table: `{src.table_id}` Row `{src.row_index}`" if src.table_id else ""
                        st.markdown(
                            f"- `[{src.fragment_id}]` (Doc: `{src.document_name}`, Page: `{src.page}`, Section: `{src.section}`{tbl_info}, "
                            f"Attr: `{src.attribute}`): \"{src.text}\""
                        )
                    if req.attribute_provenance:
                        if st.checkbox("Show Attribute-Level Provenance", key=f"prov_{req.requirement_id}"):
                            for attr_name, refs in req.attribute_provenance.items():
                                ref_desc = "; ".join(
                                    f"{r.fragment_id} (Doc: {r.document_name}, Sec: {r.section or 'N/A'}"
                                    + (
                                        f", Table: {r.table_id}, Row {r.row_index}"
                                        + (f", Col {r.col_index}" if r.col_index is not None else "")
                                        + (f" [{r.column_header}]" if r.column_header else "")
                                        + f': "{r.text}"'
                                        if r.table_id
                                        else f', Method: {r.extraction_method}'
                                    )
                                    + ")"
                                    for r in refs
                                )
                                st.markdown(f"- **{attr_name}**: {ref_desc}")

        with tab_deps:
            if not result.dependencies:
                st.info("No inter-requirement dependencies were detected.")
            conflicts = [d for d in result.dependencies if d.relationship_type.value == "CONFLICTS_WITH"]
            dups = [d for d in result.dependencies if d.relationship_type.value == "DUPLICATES"]
            if conflicts or dups:
                st.markdown(f"**Summary:** `{len(conflicts)}` conflict(s), `{len(dups)}` duplicate(s)")
            for dep in result.dependencies:
                badge = "⚠️ Review Required" if dep.review_required else "✅ Verified"
                st.markdown(
                    f"- **{dep.source_requirement_id}** (`{dep.source_document_name or 'N/A'}`) "
                    f"`[{dep.relationship_type.value}]` "
                    f"**{dep.target_requirement_id}** (`{dep.target_document_name or 'N/A'}`) "
                    f"(Confidence: `{dep.confidence}`, {badge})  \n"
                    f"  *Explanation:* {dep.explanation}  \n"
                    f"  *Evidence:* \"{dep.evidence}\""
                )

        with tab_frag_rels:
            if not result.fragment_relationships:
                st.info("No cross-fragment relationships recorded.")
            for fr in result.fragment_relationships:
                status_lbl = "✅ Resolved" if fr.resolved else "⚠️ Unresolved"
                cat_lbl = f", Decision: `{fr.decision_category.value}`" if fr.decision_category else ""
                st.markdown(
                    f"- **{fr.source_fragment_id}** `[{fr.relationship_type.value}]` **{fr.target_fragment_id}** "
                    f"(Conf: `{fr.confidence}`{cat_lbl}, {status_lbl})  \n"
                    f"  *Supporting:* {', '.join(fr.supporting_signals) or 'None'} | "
                    f"*Contradictory:* {', '.join(fr.contradictory_signals) or 'None'}"
                )

        with tab_tables:
            if not result.tables:
                st.info("No structured tables were extracted.")
            for tbl in result.tables:
                st.markdown(
                    f"### {tbl.table_id}" + (f": {tbl.caption}" if tbl.caption else "")
                    + (f" *(Document: {tbl.document_name})*" if tbl.document_name else "")
                )
                if tbl.uncertain:
                    st.warning(f"Table uncertainty: {tbl.uncertainty_reason}")
                if tbl.rows:
                    st.dataframe(tbl.rows, use_container_width=True)
                if tbl.footnotes:
                    st.caption("Footnotes: " + " | ".join(tbl.footnotes))

        with tab_meta:
            pm = result.policy_metadata
            if not pm:
                st.info("No policy metadata available.")
            else:
                st.markdown(f"**Document ID:** `{pm.document_id}` | **Status:** `{pm.document_status.value}` | **Confidence:** `{pm.metadata_extraction_confidence}`")
                with st.form("edit_policy_metadata"):
                    p_name = st.text_input("Policy Name", value=pm.policy_name or "")
                    p_dept = st.text_input("Department", value=pm.department or "")
                    p_ver = st.text_input("Version", value=pm.version or "")
                    p_eff = st.text_input("Effective Date", value=pm.effective_date or "")
                    if st.form_submit_button("Save Metadata Corrections"):
                        pm.policy_name = p_name or None
                        pm.department = p_dept or None
                        pm.version = p_ver or None
                        pm.effective_date = p_eff or None
                        pm.metadata_source = "manually_supplied"
                        st.success("Metadata updated.")
                st.json(pm.model_dump())

        with tab_tax:
            all_maps = [(f.fragment_id, m) for f in result.fragments for m in f.terminology_mappings]
            if not all_maps:
                st.info("No taxonomy terminology mappings proposed for this document.")
            for idx_m, (fid, m) in enumerate(all_maps):
                c1, c2, c3, c4 = st.columns([3, 2, 1, 1])
                c1.markdown(
                    f"**{fid}**: `{m.original_term}` → **{m.suggested_canonical_term}** (`{m.taxonomy_concept_id}`, `{m.match_type}`)"
                )
                c2.markdown(f"Conf: `{m.mapping_confidence}` | Status: `{m.mapping_status.value}`")
                if c3.button("Accept", key=f"acc_{fid}_{idx_m}"):
                    from src.models import MappingStatus
                    m.mapping_status = MappingStatus.ACCEPTED
                    st.rerun()
                if c4.button("Reject", key=f"rej_{fid}_{idx_m}"):
                    from src.models import MappingStatus
                    m.mapping_status = MappingStatus.REJECTED
                    st.rerun()

        with tab_gq:
            gq = result.graph_quality_report
            if not gq:
                st.info("No graph quality report available.")
            else:
                c1, c2 = st.columns(2)
                c1.markdown("#### Context Graph")
                c1.json(gq.context_graph.model_dump())
                c2.markdown("#### Requirement Graph")
                c2.json(gq.requirement_graph.model_dump())
                if gq.limitations:
                    st.info(" ".join(gq.limitations))

        with tab_review:
            review_reqs = [r for r in result.requirements if r.review_required]
            if not review_reqs and not result.validation_issues:
                st.success("No requirements or validation issues flagged for manual review.")
            for req in review_reqs:
                st.markdown(f"### {req.requirement_id}: {req.requirement_text}")
                st.warning("; ".join(req.review_reasons))
            if result.validation_issues:
                st.markdown("### Validation Issues")
                for vi in result.validation_issues:
                    st.markdown(f"- `[{vi.category.value}]` ({vi.severity}): {vi.message}")

        with tab_frags:
            for f in result.fragments:
                st.markdown(
                    f"- **{f.fragment_id}** (`{f.primary_attribute.value}`, Anchor: `{f.is_anchor}`, "
                    f"Page: `{f.page}`, Section: `{f.section_number or f.section_id}`): {f.text}"
                )

        with tab_sections:
            for s in result.sections:
                indent = "  " * max(s.level - 1, 0)
                st.markdown(f"{indent}- **Section {s.number}**: {s.title} (Pages: {s.page_start}–{s.page_end})")

        with tab_unresolved:
            if not result.unresolved_fragments:
                st.success("All requirement-bearing fragments were associated.")
            for uf in result.unresolved_fragments:
                st.markdown(
                    f"- **{uf.fragment_id}** (`{uf.primary_attribute.value}`, Page: `{uf.page}`, "
                    f"Section: `{uf.section_number or uf.section_id}`): {uf.text}"
                )


render_stage1()
