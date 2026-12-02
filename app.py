from __future__ import annotations

import streamlit as st

from src.pipeline import ControlExtractionPipeline

st.set_page_config(
    page_title="AI for Controls — Step 1: Requirement Extraction",
    layout="wide",
)

st.title("AI for Controls — Step 1: Document-Based Control Requirement Extraction")
st.caption(
    "Hierarchical Graph-Based Control Requirement Reconstruction (PDF, DOCX, TXT, Markdown)"
)

SUPPORTED_TYPES = ["pdf", "docx", "txt", "md"]

uploaded_file = st.file_uploader(
    "Upload a control document",
    type=SUPPORTED_TYPES,
    help="Supported formats: PDF (including scanned PDFs via OCR if Tesseract is installed), DOCX, TXT, Markdown",
)

if uploaded_file is not None:
    st.info(f"Selected file: **{uploaded_file.name}** ({uploaded_file.size:,} bytes)")

    if st.button("Start Extraction", type="primary"):
        with st.status("Running extraction pipeline...", expanded=True) as status:
            st.write("Stage A–F: Parsing document, discovering fragments, building context graph, associating & reconstructing requirements...")
            pipeline = ControlExtractionPipeline()
            try:
                result = pipeline.run_bytes(uploaded_file.getvalue(), uploaded_file.name)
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

    tab_reqs, tab_deps, tab_review, tab_frags, tab_sections, tab_unresolved = st.tabs(
        [
            f"Reconstructed Requirements ({meta.num_requirements})",
            f"Requirement Dependencies ({len(result.dependencies)})",
            f"Manual Review ({meta.num_review_required})",
            f"All Fragments ({meta.num_fragments})",
            f"Document Sections ({meta.num_sections})",
            f"Unresolved Fragments ({meta.num_unresolved_fragments})",
        ]
    )

    with tab_reqs:
        if not result.requirements:
            st.info("No requirements were reconstructed from this document.")
        for req in result.requirements:
            badge = "⚠️ Review Required" if req.review_required else "✅ Verified"
            with st.expander(f"{req.requirement_id} — {req.requirement_text[:100]} [{badge}]", expanded=True):
                st.markdown(f"**Reconstructed Requirement:** {req.requirement_text}")
                c1, c2, c3, c4 = st.columns(4)
                c1.markdown(f"**Action:** `{req.action}`")
                c2.markdown(f"**Actor:** `{req.actor}`")
                c3.markdown(f"**Scope:** `{req.scope}`")
                c4.markdown(f"**Frequency:** `{req.frequency}`")

                c5, c6, c7, c8 = st.columns(4)
                c5.markdown(f"**Condition:** `{req.condition}`")
                c6.markdown(f"**Deadline:** `{req.deadline}`")
                c7.markdown(f"**Exception:** `{req.exception}`")
                c8.markdown(f"**Confidence:** `{req.confidence}`")

                if req.purpose:
                    st.markdown(f"**Purpose:** `{req.purpose}`")
                st.markdown(f"**Association Explanation:** {req.association_explanation}")
                if req.review_reasons:
                    st.warning("Review Reasons: " + "; ".join(req.review_reasons))

                st.markdown("**Source Traceability:**")
                for src in req.source_fragments:
                    st.markdown(
                        f"- `[{src.fragment_id}]` (Page: `{src.page}`, Section: `{src.section}`, "
                        f"Attr: `{src.attribute}`): \"{src.text}\""
                    )

    with tab_deps:
        if not result.dependencies:
            st.info("No inter-requirement dependencies were detected.")
        for dep in result.dependencies:
            badge = "⚠️ Review Required" if dep.review_required else "✅ Verified"
            st.markdown(
                f"- **{dep.source_requirement_id}** `[{dep.relationship_type.value}]` "
                f"**{dep.target_requirement_id}** (Confidence: `{dep.confidence}`, {badge})  \n"
                f"  *Explanation:* {dep.explanation}  \n"
                f"  *Evidence:* \"{dep.evidence}\""
            )

    with tab_review:
        review_reqs = [r for r in result.requirements if r.review_required]
        if not review_reqs:
            st.success("No requirements flagged for manual review.")
        for req in review_reqs:
            st.markdown(f"### {req.requirement_id}: {req.requirement_text}")
            st.warning("; ".join(req.review_reasons))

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
