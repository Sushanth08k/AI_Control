from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.db_connector import BankDatabaseRegistry
from src.file_connector import FileEvidenceRegistry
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

    with st.sidebar:
        st.header("Connected Databases (Read-Only)")
        db_reg = BankDatabaseRegistry()
        statuses = db_reg.inspect_all()
        for key, status in statuses.items():
            if status.connected:
                st.success(f"**{status.db_name}** — {status.table_count} tables")
            else:
                st.error(f"**{status.db_name}** — {status.error}")
        if any(s.connected for s in statuses.values()):
            sel_db = st.selectbox(
                "Inspect Database",
                [k for k, s in statuses.items() if s.connected],
                key="sidebar_db_select",
            )
            sel_status = statuses[sel_db]
            if sel_status.tables:
                sel_tbl = st.selectbox(
                    "Inspect Table",
                    [f"{t.table_name} ({t.row_count} rows)" for t in sel_status.tables],
                    key="sidebar_tbl_select",
                )
                tbl_name = sel_tbl.split(" (")[0]
                tbl_info = next(t for t in sel_status.tables if t.table_name == tbl_name)
                st.caption("Columns: " + ", ".join(f"`{c.name}` ({c.data_type})" for c in tbl_info.columns))
                if st.checkbox("Preview sample rows", key="sidebar_preview_rows"):
                    st.dataframe(db_reg.connectors[sel_db].get_sample_rows(tbl_name, limit=5), use_container_width=True)

        st.divider()
        st.header("Connected Unstructured Sources")
        if "file_registry" not in st.session_state:
            st.session_state["file_registry"] = FileEvidenceRegistry()
        f_reg: FileEvidenceRegistry = st.session_state["file_registry"]

        workspace_root = Path(".").resolve()
        dir_input = st.text_input(
            "Directory path (relative to workspace)",
            value="ai_controls_unstructured_sample_evidence/data_archival",
            key="unstruct_dir_input",
        )
        domain_input = st.text_input("Domain label", value="data_archival", key="unstruct_domain_input")
        role_input = st.selectbox(
            "Source role",
            ["Infer from file name/type", "policy", "procedure", "execution", "correspondence", "unknown"],
            key="unstruct_source_role",
        )
        scope_input = st.text_input("Declared source scope (optional)", key="unstruct_source_scope")
        entities_input = st.text_input(
            "Applicable entity IDs (comma-separated, optional)",
            key="unstruct_applicable_entities",
        )
        actor_role_input = st.text_input("Declared actor role (optional)", key="unstruct_actor_role")
        authority_enabled = st.checkbox("Declare source authority level", key="unstruct_authority_enabled")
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
        c_reg, c_ref = st.columns(2)
        if c_reg.button("Register Directory", key="btn_reg_dir"):
            cand_path = (workspace_root / dir_input).resolve()
            if not cand_path.is_relative_to(workspace_root) or not cand_path.exists() or not cand_path.is_dir():
                st.error("Invalid directory path inside workspace.")
            else:
                sid = f"src-{len(f_reg.list_sources()) + 1}"
                try:
                    applicable_entities = [
                        value.strip().upper()
                        for value in entities_input.split(",")
                        if value.strip()
                    ]
                    summ = f_reg.register_source(
                        sid,
                        cand_path,
                        domain=domain_input or cand_path.name,
                        source_role=None if role_input == "Infer from file name/type" else role_input,
                        source_scope=scope_input.strip() or None,
                        actor_role=actor_role_input.strip() or None,
                        authority_level=int(authority_level_input) if authority_level_input is not None else None,
                        applicable_entities=applicable_entities,
                    )
                    st.success(f"Registered {summ.source_name}: {summ.parsed_count}/{summ.total_files_discovered} parsed.")
                except Exception as e:
                    st.error(f"Registration failed: {e}")
        if c_ref.button("Refresh All", key="btn_ref_dirs"):
            f_reg.refresh_all()
            st.info("Refreshed all unstructured sources.")

        sources = f_reg.list_sources()
        if not sources:
            st.caption("No unstructured source directories registered yet.")
        else:
            for s in sources:
                st.markdown(
                    f"- **{s.domain}** (`{s.source_name}`): {s.total_files_discovered} files "
                    f"({s.parsed_count} parsed, {s.failed_count} failed, {s.unsupported_count} unsupported, {s.duplicate_count} dup)"
                )
                for err in s.errors:
                    st.warning(err)

            all_docs = f_reg.list_documents()
            domains = ["All"] + sorted({d.domain for d in all_docs if d.domain})
            fmts = ["All"] + sorted({d.file_type for d in all_docs if d.file_type})
            f_dom = st.selectbox("Filter by Domain", domains, key="unstruct_filter_dom")
            f_fmt = st.selectbox("Filter by Format", fmts, key="unstruct_filter_fmt")
            filtered = f_reg.list_documents(domain=f_dom, file_type=f_fmt)
            if filtered:
                sel_doc_id = st.selectbox(
                    "Inspect Document",
                    [f"{d.document_id} — {d.document_name} [{d.parse_status}]" for d in filtered],
                    key="unstruct_sel_doc",
                )
                doc_id = sel_doc_id.split(" — ")[0]
                ext_doc = f_reg.get_document(doc_id)
                if ext_doc:
                    st.json(ext_doc.metadata.model_dump())
                    if ext_doc.full_text:
                        st.text_area("Extracted Text Preview", ext_doc.full_text[:2000], height=150)
                    if st.checkbox("Show Content Units & Provenance", key="unstruct_show_units"):
                        st.json([u.model_dump() for u in ext_doc.content_units[:20]])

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

        tab_reqs, tab_deps, tab_frag_rels, tab_tables, tab_meta, tab_tax, tab_gq, tab_review, tab_frags, tab_sections, tab_unresolved, tab_eval = st.tabs(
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
                "Step 3: Control Evaluation",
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

        with tab_eval:
            st.subheader("Step 3: Control Evaluation & Explainability")
            ec1, ec2, ec3 = st.columns(3)
            eval_mode = ec1.selectbox("Evaluation Mode", ["M4", "M1"], index=0, key="step3_mode")
            eval_entity = ec2.text_input("Target Entity ID", value="ENT-001", key="step3_entity")
            eval_as_of = ec3.text_input("As-Of Date (YYYY-MM-DD)", value="2026-11-28", key="step3_as_of")
            available_sources = f_reg.list_sources()
            source_labels = {
                f"{source.domain} — {source.source_name} ({source.source_id})": source.source_id
                for source in available_sources
            }
            selected_source_labels = st.multiselect(
                "Registered evidence sources",
                options=list(source_labels),
                default=list(source_labels),
                key="step3_evidence_sources",
                help="Only selected, successfully extracted evidence is passed to the Step 3 agents.",
            )

            if st.button("Run Step 3 Evaluation", type="primary", key="run_step3_btn"):
                from pathlib import Path as _Path
                from src.db_connector import BankDatabaseRegistry
                from src.evaluation.agents.governance import GovernanceController
                from src.evaluation.agents.orchestrator import EvidenceOrchestrator
                from src.evaluation.compiler import RequirementIRCompiler
                from src.evaluation.coverage import CoverageRegistry
                from src.evaluation.sensitivity import ExtractionSensitivityAnalyzer

                evidence_chunks, log_lines_by_source, source_manifest = f_reg.select_evidence(
                    [source_labels[label] for label in selected_source_labels]
                )
                core_p = _Path("bank_core.db")
                arch_p = _Path("bank_archive.db")
                db_reg = None
                if core_p.exists() or arch_p.exists():
                    db_reg = BankDatabaseRegistry(".")

                compiler = RequirementIRCompiler()
                irs = compiler.compile_all(result.requirements, result.dependencies)
                orch = EvidenceOrchestrator(
                    db_registry=db_reg,
                    coverage=CoverageRegistry(),
                    governance=GovernanceController(),
                    mode=eval_mode,
                )
                eval_reports = []
                for ir in irs:
                    rep = orch.evaluate_requirement(
                        ir,
                        entity_id=eval_entity,
                        doc_chunks=evidence_chunks,
                        log_lines_by_source=log_lines_by_source,
                        source_manifest=source_manifest,
                        as_of=eval_as_of,
                    )
                    eval_reports.append((ir, rep))
                st.session_state["step3_reports"] = eval_reports
                st.session_state["step3_source_manifest"] = source_manifest

            step3_reports = st.session_state.get("step3_reports")
            if step3_reports:
                manifest_rows = [
                    {
                        "Requirement": ir.requirement_id,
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
                    for ir, rep in step3_reports
                    for item in rep.source_manifest
                    if ir.requirement_id in item.requirements_used
                ]
                if manifest_rows:
                    with st.expander("Selected evidence source manifest"):
                        st.dataframe(manifest_rows, use_container_width=True)
                verdict_counts = {"PASS": 0, "FAIL": 0, "INCONCLUSIVE": 0, "NON_EVALUABLE": 0}
                for _, rep in step3_reports:
                    v_str = rep.result.verdict.value
                    verdict_counts[v_str] = verdict_counts.get(v_str, 0) + 1
                mc1, mc2, mc3, mc4 = st.columns(4)
                mc1.metric("PASS", verdict_counts["PASS"])
                mc2.metric("FAIL", verdict_counts["FAIL"])
                mc3.metric("INCONCLUSIVE", verdict_counts["INCONCLUSIVE"])
                mc4.metric("NON_EVALUABLE", verdict_counts["NON_EVALUABLE"])

                for ir, rep in step3_reports:
                    res = rep.result
                    v_val = res.verdict.value
                    with st.container(border=True):
                        st.markdown(f"#### {ir.requirement_id} — `{v_val}`")
                        st.caption(ir.raw_text)
                        st.caption(
                            f"Binding: {rep.binding_status} — {rep.binding_reason or 'no binding reason provided'}"
                        )
                        st.caption(
                            f"Mode/provider: {rep.mode}/{rep.configured_provider} → {rep.provider} · "
                            f"Model: {rep.model_name} "
                            f"({rep.model_status}) · API calls: {rep.actual_api_calls} · "
                            f"Cache hits: {rep.cache_hits} · Retries: {rep.retry_attempts} · "
                            f"Failures: {rep.api_failures} · Tokens: {rep.input_tokens}/"
                            f"{rep.output_tokens} in/out · Latency: {rep.latency_ms:.1f} ms"
                        )
                        if rep.source_issues:
                            st.warning("Evidence ingestion issues: " + "; ".join(rep.source_issues))
                        if rep.cross_source_interpretations:
                            with st.expander("Cross-source interpretation (diagnostic only)"):
                                st.json(
                                    [
                                        interpretation.model_dump(mode="json")
                                        for interpretation in rep.cross_source_interpretations
                                    ]
                                )
                        if res.explanation_text:
                            st.markdown(f"**Summary:** {res.explanation_text}")
                        if res.aspect_coverage:
                            st.markdown("**Aspect Coverage**")
                            st.dataframe(
                                [
                                    {
                                        "Aspect": str(ac.aspect),
                                        "Status": str(ac.status),
                                        "Evidence Count": len(ac.supporting_atom_ids) + len(ac.violating_atom_ids),
                                    }
                                    for ac in res.aspect_coverage
                                ],
                                use_container_width=True,
                            )
                        suff = res.faithfulness.sufficiency_passed if res.faithfulness else False
                        nec = res.faithfulness.necessity_passed if res.faithfulness else False
                        st.markdown(
                            f"**Proof Core Atoms:** `{res.minimal_core_atom_ids}` | "
                            f"**Counterfactual Flip Set:** `{res.counterfactual_flip_set}` | "
                            f"**Sufficient:** `{suff}` | "
                            f"**Necessary:** `{nec}`"
                        )
                        if res.evidence_requests:
                            st.warning(f"Missing Evidence / Requests: {'; '.join(res.evidence_requests)}")
                        if res.sensitivity and res.sensitivity.label == "extraction_sensitive":
                            st.info(f"Extraction Sensitivity: decisive uncertain fields = {res.sensitivity.decisive_uncertain_fields}")


render_stage1()
