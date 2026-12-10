from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import docx
import pymupdf
from pydantic import BaseModel, Field

DEV_DOC_TEMPLATES = ("dev_lib_alpha", "dev_lib_beta")
TEST_DOC_TEMPLATES = ("test_lib_gamma", "test_lib_delta")


class GoldRequirement(BaseModel):
    req_id: str
    doc_id: str
    clause_id: Optional[str] = None
    actor: Optional[str] = None
    modality: str = "must"
    action: str
    object: str
    scope: str
    frequency: Optional[str] = None
    deadline: Optional[str] = None
    condition: Optional[str] = None
    exception: Optional[str] = None
    approval_requirement: Optional[str] = None
    evidence_requirement: Optional[str] = None
    exact_quote: str
    is_superseded_or_archived: bool = False


class GoldFragmentLink(BaseModel):
    fragment_text: str
    category: Literal["qualifier", "exception", "table_row", "definition", "anaphora", "cross_document", "anchorless"]
    target_req_id: Optional[str] = None  # None when truly anchorless


class GoldMetadata(BaseModel):
    doc_id: str
    version: Optional[str] = None
    effective_date: Optional[str] = None
    status: Literal["active", "draft", "superseded", "archived"] = "active"
    applicable_scope: str = "enterprise"
    supersedes_doc_id: Optional[str] = None


class GoldDependency(BaseModel):
    source_req_id: str
    target_req_id: str
    relation: str


class ControlDocumentSpec(BaseModel):
    doc_id: str
    file_path: str
    fmt: Literal["txt", "md", "docx", "pdf"]
    metadata: GoldMetadata
    text_blocks: List[str] = Field(default_factory=list)
    table_rows: List[List[str]] = Field(default_factory=list)


class GeneratedControlLibrary(BaseModel):
    library_id: str
    seed: int
    split: Literal["dev", "test"]
    template_family: str
    source_type: Literal["generated"] = "generated"
    documents: List[ControlDocumentSpec] = Field(default_factory=list)
    gold_requirements: List[GoldRequirement] = Field(default_factory=list)
    gold_fragment_links: List[GoldFragmentLink] = Field(default_factory=list)
    gold_dependencies: List[GoldDependency] = Field(default_factory=list)
    gold_conflicts: List[Tuple[str, str]] = Field(default_factory=list)
    gold_duplicates: List[Tuple[str, str]] = Field(default_factory=list)


def _write_doc_file(
    path: Path,
    fmt: str,
    title: str,
    meta_lines: List[str],
    sections: List[Tuple[str, List[str]]],
    table_rows: Optional[List[List[str]]] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "txt":
        lines = [title, ""] + meta_lines + [""]
        for heading, body in sections:
            lines.extend([heading, ""] + body + [""])
        if table_rows:
            for r in table_rows:
                lines.append(" | ".join(r))
        path.write_text("\n".join(lines), encoding="utf-8")
    elif fmt == "md":
        lines = [f"# {title}", ""] + meta_lines + [""]
        for heading, body in sections:
            lines.extend([f"## {heading}", ""] + body + [""])
        if table_rows:
            lines.append("| " + " | ".join(table_rows[0]) + " |")
            lines.append("| " + " | ".join(["---"] * len(table_rows[0])) + " |")
            for r in table_rows[1:]:
                lines.append("| " + " | ".join(r) + " |")
        path.write_text("\n".join(lines), encoding="utf-8")
    elif fmt == "docx":
        doc = docx.Document()
        doc.add_heading(title, level=1)
        for ml in meta_lines:
            doc.add_paragraph(ml)
        for heading, body in sections:
            doc.add_heading(heading, level=2)
            for b in body:
                doc.add_paragraph(b)
        if table_rows:
            tbl = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
            tbl.style = "Table Grid"
            for r_i, row in enumerate(table_rows):
                for c_i, val in enumerate(row):
                    tbl.cell(r_i, c_i).text = val
        doc.save(str(path))
    elif fmt == "pdf":
        pdf = pymupdf.open()
        page = pdf.new_page()
        y = 50
        for line in [title] + meta_lines:
            page.insert_text((50, y), line, fontsize=11)
            y += 16
        for heading, body in sections:
            if y > 740:
                page = pdf.new_page()
                y = 50
            page.insert_text((50, y), heading, fontsize=12)
            y += 18
            for b in body:
                for chunk in [b[i:i + 85] for i in range(0, len(b), 85)]:
                    if y > 760:
                        page = pdf.new_page()
                        y = 50
                    page.insert_text((55, y), chunk, fontsize=10)
                    y += 14
                y += 4
        if table_rows:
            y += 6
            for r in table_rows:
                if y > 760:
                    page = pdf.new_page()
                    y = 50
                page.insert_text((55, y), " | ".join(r), fontsize=10)
                y += 14
        pdf.save(str(path))
        pdf.close()


def generate_control_libraries(
    output_dir: Path,
    seeds: Tuple[int, ...] = (42, 43, 44, 45, 46),
    libs_per_split_per_seed: int = 4,
) -> Tuple[List[GeneratedControlLibrary], str]:
    """
    Generate >= 40 multi-document control libraries (3-6 docs each) across DOCX, PDF, TXT, MD.
    Splits strictly by template family and library (never by item).
    """
    libraries: List[GeneratedControlLibrary] = []
    formats = ("txt", "md", "docx", "pdf")

    for seed in seeds:
        rng = random.Random(seed)
        for split, tpls in (("dev", DEV_DOC_TEMPLATES), ("test", TEST_DOC_TEMPLATES)):
            for i in range(libs_per_split_per_seed):
                tpl = tpls[i % len(tpls)]
                lib_id = f"LIB-{split.upper()}-S{seed}-{i + 1:02d}"
                lib_dir = output_dir / lib_id

                # Template variation between dev and test
                if tpl.startswith("dev"):
                    actor_main = "Security Operations Team"
                    actor_db = "Database Reliability Team"
                    scope_prod = "production environments"
                    scope_nonprod = "staging environments"
                    sla_cur = "14 calendar days"
                    sla_old = "30 calendar days"
                else:
                    actor_main = "Enterprise Cyber Defense"
                    actor_db = "Platform Storage Team"
                    scope_prod = "tier-1 banking systems"
                    scope_nonprod = "sandbox enclaves"
                    sla_cur = "7 calendar days"
                    sla_old = "45 calendar days"

                fmt1 = formats[(i + seed) % len(formats)]
                fmt2 = formats[(i + seed + 1) % len(formats)]
                fmt3 = formats[(i + seed + 2) % len(formats)]
                fmt4 = formats[(i + seed + 3) % len(formats)]

                # Doc 1: Active primary control document (with distant qualifier, exception, table + pointer, definition)
                d1_id = f"{lib_id}-DOC1"
                d1_path = lib_dir / f"01_core_standard.{fmt1}"
                q1_text = f"1.1 Critical findings must be remediated within {sla_cur} by the {actor_main}."
                q1_qual = f"Per Section 1.1, this applies to {scope_prod} only."
                q1_exc = "Per Section 1.1, emergency break-glass accounts are exempt from this approval."
                q1_tbl_ptr = "The Compliance Officer must ensure that the retention periods in Table 1 are applied."
                d1_sections = [
                    ("1. Definitions and Scope", [
                        "Definition: Critical finding means any vulnerability rated CVSS 9.0 or higher.",
                        q1_text,
                        "2. Remediation Evidence",
                        "Validation scans must be archived after remediation.",
                    ]),
                    ("3. Scope Qualifiers and Exemptions", [
                        q1_qual,
                        q1_exc,
                        "Note: Background informational banners do not govern control execution.",
                    ]),
                    ("4. Retention Schedule", [
                        q1_tbl_ptr,
                        "Table 1: Retention schedule",
                    ]),
                ]
                d1_table = [
                    ["Record Type", "Retention / Online", "Retention / Archive"],
                    ["Audit logs", "12 months", "7 years"],
                    ["Access requests", "6 months", "3 years"],
                ]
                d1_meta_lines = [
                    f"Document ID: {d1_id}",
                    "Version: 2.0",
                    "Effective Date: 2026-01-15",
                    "Status: Active",
                    f"Applicable Scope: {scope_prod}",
                    f"Supersedes: {lib_id}-DOC2 v1.0",
                ]
                _write_doc_file(d1_path, fmt1, f"{lib_id} Core Control Standard", d1_meta_lines, d1_sections, d1_table)

                # Doc 2: Superseded v1.0 control document with conflicting older SLA
                d2_id = f"{lib_id}-DOC2"
                d2_path = lib_dir / f"02_legacy_standard.{fmt2}"
                q2_old = f"1.1 Critical findings must be remediated within {sla_old} by the {actor_main}."
                _write_doc_file(
                    d2_path, fmt2, f"{lib_id} Legacy Control Standard",
                    [f"Document ID: {d2_id}", "Version: 1.0", "Effective Date: 2024-01-01", "Status: Superseded", f"Applicable Scope: {scope_prod}"],
                    [("1. Legacy Remediation", [q2_old])],
                )

                # Doc 3: Active disjoint-scope control document (nonprod/staging) + duplicate check
                d3_id = f"{lib_id}-DOC3"
                d3_path = lib_dir / f"03_nonprod_standard.{fmt3}"
                q3_text = f"1.1 Staging findings must be reviewed monthly by the {actor_db}."
                q3_dup = f"Database backups must be performed daily by the {actor_db}."
                _write_doc_file(
                    d3_path, fmt3, f"{lib_id} Non-Production Control Standard",
                    [f"Document ID: {d3_id}", "Version: 1.0", "Effective Date: 2026-02-01", "Status: Active", f"Applicable Scope: {scope_nonprod}"],
                    [("1. Non-Production Controls", [q3_text, q3_dup])],
                )

                # Doc 4: Decoy control document sharing generic vocabulary (access, data, system, record, exception) + Draft status
                d4_id = f"{lib_id}-DOC4"
                d4_path = lib_dir / f"04_decoy_facilities_draft.{fmt4}"
                q4_decoy = "1.1 Physical visitor badges must be returned at reception before leaving the building."
                _write_doc_file(
                    d4_path, fmt4, f"{lib_id} Facilities Access Notice (Draft)",
                    [f"Document ID: {d4_id}", "Status: Draft"],  # Intentionally missing version & effective_date
                    [("1. General Access and Record Notes", [
                        "This document discusses system access, data records, control exceptions, and policy governance in general terms.",
                        q4_decoy,
                    ])],
                )

                gold_reqs = [
                    GoldRequirement(
                        req_id=f"{lib_id}-R1", doc_id=d1_id, clause_id="1.1",
                        actor=actor_main, modality="must", action="remediate",
                        object="critical findings", scope=scope_prod, deadline=sla_cur,
                        condition=scope_prod, exception=q1_exc, exact_quote=q1_text,
                    ),
                    GoldRequirement(
                        req_id=f"{lib_id}-R2", doc_id=d1_id,
                        actor=actor_main, modality="must", action="archive",
                        object="validation scans", scope="validation scans",
                        condition="after remediation", exact_quote="Validation scans must be archived after remediation.",
                    ),
                    GoldRequirement(
                        req_id=f"{lib_id}-R3", doc_id=d1_id,
                        actor="Compliance Officer", modality="must", action="retain",
                        object="Audit logs", scope="Audit logs",
                        exact_quote="Audit logs | 12 months | 7 years",
                    ),
                    GoldRequirement(
                        req_id=f"{lib_id}-R4", doc_id=d1_id,
                        actor="Compliance Officer", modality="must", action="retain",
                        object="Access requests", scope="Access requests",
                        exact_quote="Access requests | 6 months | 3 years",
                    ),
                    GoldRequirement(
                        req_id=f"{lib_id}-R5", doc_id=d2_id, clause_id="1.1",
                        actor=actor_main, modality="must", action="remediate",
                        object="critical findings", scope=scope_prod, deadline=sla_old,
                        exact_quote=q2_old, is_superseded_or_archived=True,
                    ),
                    GoldRequirement(
                        req_id=f"{lib_id}-R6", doc_id=d3_id, clause_id="1.1",
                        actor=actor_db, modality="must", action="review",
                        object="staging findings", scope=scope_nonprod, frequency="monthly",
                        exact_quote=q3_text,
                    ),
                    GoldRequirement(
                        req_id=f"{lib_id}-R7", doc_id=d3_id,
                        actor=actor_db, modality="must", action="perform",
                        object="database backups", scope="database backups", frequency="daily",
                        exact_quote=q3_dup,
                    ),
                ]
                gold_links = [
                    GoldFragmentLink(fragment_text=q1_qual, category="qualifier", target_req_id=f"{lib_id}-R1"),
                    GoldFragmentLink(fragment_text=q1_exc, category="exception", target_req_id=f"{lib_id}-R1"),
                    GoldFragmentLink(fragment_text="Audit logs | 12 months | 7 years", category="table_row", target_req_id=f"{lib_id}-R3"),
                    GoldFragmentLink(fragment_text="Definition: Critical finding means any vulnerability rated CVSS 9.0 or higher.", category="definition", target_req_id=f"{lib_id}-R1"),
                    GoldFragmentLink(fragment_text="Note: Background informational banners do not govern control execution.", category="anchorless", target_req_id=None),
                ]
                gold_deps = [
                    GoldDependency(source_req_id=f"{lib_id}-R5", target_req_id=f"{lib_id}-R1", relation="DUPLICATES"),
                ]
                libraries.append(
                    GeneratedControlLibrary(
                        library_id=lib_id,
                        seed=seed,
                        split=split,  # type: ignore[arg-type]
                        template_family=tpl,
                        documents=[
                            ControlDocumentSpec(
                                doc_id=d1_id, file_path=str(d1_path), fmt=fmt1,  # type: ignore[arg-type]
                                metadata=GoldMetadata(doc_id=d1_id, version="2.0", effective_date="2026-01-15", status="active", applicable_scope=scope_prod, supersedes_doc_id=d2_id),
                                text_blocks=[q1_text, q1_qual, q1_exc, q1_tbl_ptr],
                                table_rows=d1_table,
                            ),
                            ControlDocumentSpec(
                                doc_id=d2_id, file_path=str(d2_path), fmt=fmt2,  # type: ignore[arg-type]
                                metadata=GoldMetadata(doc_id=d2_id, version="1.0", effective_date="2024-01-01", status="superseded", applicable_scope=scope_prod),
                                text_blocks=[q2_old],
                            ),
                            ControlDocumentSpec(
                                doc_id=d3_id, file_path=str(d3_path), fmt=fmt3,  # type: ignore[arg-type]
                                metadata=GoldMetadata(doc_id=d3_id, version="1.0", effective_date="2026-02-01", status="active", applicable_scope=scope_nonprod),
                                text_blocks=[q3_text, q3_dup],
                            ),
                            ControlDocumentSpec(
                                doc_id=d4_id, file_path=str(d4_path), fmt=fmt4,  # type: ignore[arg-type]
                                metadata=GoldMetadata(doc_id=d4_id, version=None, effective_date=None, status="draft", applicable_scope="facilities"),
                                text_blocks=[q4_decoy],
                            ),
                        ],
                        gold_requirements=gold_reqs,
                        gold_fragment_links=gold_links,
                        gold_dependencies=gold_deps,
                        gold_conflicts=[(f"{lib_id}-R1", f"{lib_id}-R5")],
                    )
                )

    sig = "|".join(f"{lib.library_id}:{lib.split}:{lib.template_family}:{lib.seed}" for lib in libraries)
    split_hash = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]
    return libraries, split_hash
