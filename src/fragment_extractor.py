from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import spacy

from .models import AttributeType, BlockType, ParsedDocument, RequirementFragment, TableCell
from .taxonomy import TerminologyNormalizer

PROHIBITION_RE = re.compile(
    r"\b(must\s+not|shall\s+not|should\s+not|may\s+not|prohibited\s+from|is\s+not\s+permitted|are\s+not\s+permitted|never)\b",
    re.IGNORECASE,
)

PERMISSION_RE = re.compile(
    r"\b(may(?:\s+only)?|is\s+permitted\s+to|are\s+permitted\s+to|is\s+allowed\s+to|are\s+allowed\s+to)\b",
    re.IGNORECASE,
)

RETENTION_RE = re.compile(
    r"\b((?:retain(?:ed)?(?:\s+\w+){0,4}\s+(?:for\s+)?(?:at\s+least\s+)?|(?:minimum\s+)?retention\s+(?:period\s+)?(?:of\s+)?|for\s+at\s+least\s+)"
    r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty-four|thirty-six)[-\s]+(?:days?|weeks?|months?|years?)|"
    r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve)[-\s]+year\s+(?:minimum\s+)?retention)\b",
    re.IGNORECASE,
)

RETENTION_START_RE = re.compile(
    r"\b((?:from|after|following)\s+(?:the\s+)?(?:date\s+(?:of\s+|(?:the\s+)?\w+\s+is\s+created)|completion\s+of\s+|termination\s+of\s+|creation\s+of\s+)[^,.;]*)\b",
    re.IGNORECASE,
)

APPROVAL_RE = re.compile(
    r"\b((?:prior\s+)?approv(?:ed|al)\s+(?:by|from|of)\s+[^,.;]+|must\s+be\s+approved\s+by\s+[^,.;]+|requires?\s+approval\s+from\s+[^,.;]+)\b",
    re.IGNORECASE,
)

EVIDENCE_RE = re.compile(
    r"\b(evidence\s+of\s+[^,.;]+|audit\s+(?:trail|log|logs|record|records)|documented\s+(?:proof|evidence|records?)|"
    r"maintain\s+(?:records?|logs?|documentation)\s+of\s+[^,.;]+)\b",
    re.IGNORECASE,
)

DEPENDENCY_RE = re.compile(
    r"\b(prior\s+to\s+[^,.;]+|before\s+[^,.;]+|only\s+after\s+[^,.;]+|once\s+[^,.;]+\s+(?:is|are)\s+completed)\b",
    re.IGNORECASE,
)

OBLIGATION_RE = re.compile(
    r"\b(must(?:\s+not)?|shall(?:\s+not)?|should(?:\s+not)?|may(?:\s+not)?|required\s+to|is\s+required|are\s+required|"
    r"(?:is|are)\s+expected\s+to|expected\s+to|"
    r"have\s+to|has\s+to|need\s+to|needs\s+to|prohibited\s+from|ensure\s+that|undergo|"
    r"is\s+responsible\s+for|are\s+responsible\s+for|will\s+(?:perform|conduct|review|approve|maintain|monitor|log|encrypt|restrict|retain))\b",
    re.IGNORECASE,
)

FREQUENCY_RE = re.compile(
    r"\b((?:every|each)\s+(?:(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve)\s+)?(?:calendar\s+|business\s+)?(?:days?|weeks?|months?|quarter|years?|hours?)|"
    r"at\s+least\s+(?:once|twice)\s+(?:a|per|every)\s+(?:(?:\d+|one|two|three|four|five|six)\s+)?(?:day|week|month|quarter|year|months|years)|"
    r"daily|weekly|bi-?weekly|monthly|quarterly|semi-?annually|annually|yearly|periodically|"
    r"on\s+a\s+(?:daily|weekly|monthly|quarterly|annual|regular|periodic)\s+basis|"
    r"normal\s+review\s+cycle|event-triggered)\b",
    re.IGNORECASE,
)

DEADLINE_RE = re.compile(
    r"\b(within\s+\d+\s+(?:calendar\s+|business\s+)?(?:days?|hours?|minutes?|weeks?|months?)|"
    r"by\s+the\s+end\s+of\s+(?:the\s+)?(?:next\s+)?(?:business\s+)?(?:day|week|month|quarter|year)|"
    r"no\s+later\s+than\s+[^,.;]+|prior\s+to\s+[^,.;]+|immediately\s+(?:upon|after|following))\b",
    re.IGNORECASE,
)

CONDITION_RE = re.compile(
    r"\b(if\s+[^,.;]+|when\s+[^,.;]+|whenever\s+[^,.;]+|where\s+[^,.;]+|"
    r"in\s+the\s+event\s+(?:of|that)\s+[^,.;]+|upon\s+[^,.;]+|(?<!the\s)following\s+(?!table\b|section\b|matrix\b|list\b|schedule\b)[^,.;]+|"
    r"provided\s+that\s+[^,.;]+|(?:is|are)\s+subject\s+to\s+[^.;]+)\b",
    re.IGNORECASE,
)

EXCEPTION_RE = re.compile(
    r"\b(except(?:ed)?(?:\s+for|\s+when|\s+where)?|excluding|excluded\s+from|exempt(?:ed)?\s+from|"
    r"does\s+not\s+apply|do\s+not\s+apply|not\s+applicable|unless\s+|"
    r"outside\s+the\s+(?:normal|standard))\b",
    re.IGNORECASE,
)

PURPOSE_RE = re.compile(
    r"\b(in\s+order\s+to\s+[^.;]+|to\s+ensure\s+[^.;]+|to\s+prevent\s+[^.;]+|"
    r"for\s+the\s+purpose\s+of\s+[^.;]+|so\s+that\s+[^.;]+)\b",
    re.IGNORECASE,
)

REFERENCE_RE = re.compile(
    r"\b((?:section|clause|article|appendix|table|policy|standard)\s+\d+(?:\.\d+)*|"
    r"as\s+defined\s+in\s+[^,.;]+|pursuant\s+to\s+[^,.;]+|in\s+accordance\s+with\s+[^,.;]+)\b",
    re.IGNORECASE,
)

ACTOR_RE = re.compile(
    r"\b((?:Individual\s+)?(?:IT\s+)?(?:Security|Compliance|Risk|Audit|Database|System|Network|Operations|Identity|Access|"
    r"Application|Administration|Engineering|Governance|Privacy|Finance|Legal|Business|Cloud|Platform|DevOps)\s+"
    r"(?:Team|Department|Officer|Administrator|Admin|Manager|Owners?|Committee|Lead)|"
    r"CISO|CIO|CTO|DBA|System\s+Owners?|Control\s+Owners?|Data\s+Owners?|Application\s+Owners?|"
    r"Database\s+Administration\s+Team|(?:Senior|Executive|IT)\s+Management|Management\s+Committee|Administrators?|Auditors?)\b",
    re.IGNORECASE,
)

COREF_RE = re.compile(
    r"\b(these\s+\w+|such\s+\w+|those\s+\w+|the\s+(?:request|results?|records?|reviews?|evidence)|that\s+request|"
    r"this\s+(?:control|requirement|review|process|policy|standard|access|record)|the\s+above)\b",
    re.IGNORECASE,
)

APPLIES_TO_RE = re.compile(
    r"^(?:this\s+(?:requirement\s+|rule\s+|control\s+)?(?:applies|does\s+not\s+apply)\s+to|applies\s+to\s+.+?\s+only)\b",
    re.IGNORECASE,
)

CLAUSE_PREFIX_RE = re.compile(r"^\s*(\d+\.\d+(?:\.\d+)*)\s+(.+)$")


DESCRIPTIVE_INTRO_RE = re.compile(
    r"^(?:this\s+(?:policy|standard|document|guideline|section)\s+"
    r"(?:defines|describes|outlines|establishes|applies\s+to|sets\s+forth|provides\s+an?\s+overview)|"
    r"the\s+purpose\s+of\s+this\s+(?:policy|standard|document)\s+is|"
    r"the\s+following\s+(?:table|section|matrix|list|schedule)\s+"
    r"(?:defines|describes|lists|shows|summarizes|outlines|specifies)|"
    r"table\s+\d+\s+(?:defines|lists|shows|summarizes|specifies))\b",
    re.IGNORECASE,
)

TABLE_HEADER_MAP = {
    "retention_start_point": ("start point", "retention start", "commencement", "trigger"),
    "actor": ("actor", "owner", "responsible role", "responsible", "role", "assigned to", "team", "custodian", "control owner"),
    "frequency": ("frequency", "cadence", "schedule", "review cycle", "interval"),
    "retention_period": ("retention", "retention period", "retention duration", "archival period", "retention / online", "retention / archive"),
    "deadline": ("deadline", "sla", "timeframe", "due", "resolution time"),
    "condition": ("condition", "conditions", "applicability", "criteria"),
    "exception": ("exception", "exceptions", "exemption", "exclusion"),
    "approval_requirement": ("approval", "approver", "authorization"),
    "evidence_requirement": ("evidence", "artifact", "proof", "audit trail"),
    "scope": ("scope", "system", "asset", "target", "applies to", "tier", "category", "record category", "record type", "document type", "data type", "artifact type"),
    "action": ("control", "requirement", "control objective", "obligation", "description", "activity", "action"),
}


def _map_table_header(header: str) -> Optional[str]:
    h = re.sub(r"\s+", " ", header.strip().lower())
    if not h:
        return None
    for attr, aliases in TABLE_HEADER_MAP.items():
        if h in aliases or any(
            alias == h or h.startswith(alias + " ") or h.endswith(" " + alias)
            for alias in aliases
        ):
            return attr
    return None


def _load_spacy():
    try:
        return spacy.load("en_core_web_sm")
    except Exception:
        nlp = spacy.blank("en")
        nlp.add_pipe("sentencizer")
        return nlp


class FragmentExtractor:
    """Stage B: Discovers requirement-bearing fragments and extracts attributes."""

    def __init__(self, normalizer: Optional[TerminologyNormalizer] = None) -> None:
        self.nlp = _load_spacy()
        self.normalizer = normalizer or TerminologyNormalizer()

    def extract(
        self,
        parsed_doc: ParsedDocument,
        document_id: Optional[str] = None,
    ) -> List[RequirementFragment]:
        fragments: List[RequirementFragment] = []
        frag_counter = 0
        current_role_heading: Optional[str] = None
        last_section_id: Optional[str] = None

        for block in parsed_doc.blocks:
            if block.section_id != last_section_id:
                current_role_heading = None
                last_section_id = block.section_id

            if block.block_type == BlockType.CAPTION:
                continue

            if block.block_type == BlockType.HEADING:
                # Check if heading itself names a role
                m_role = ACTOR_RE.search(block.text)
                current_role_heading = m_role.group(0).strip() if m_role else None
                continue

            # Detect role-heading paragraphs like "Compliance Officer:" or "IT Security Team:"
            if block.block_type == BlockType.PARAGRAPH and len(block.text) < 80 and block.text.rstrip().endswith(":"):
                candidate_role = block.text.rstrip(":").strip()
                m_role = ACTOR_RE.search(candidate_role)
                if m_role:
                    current_role_heading = m_role.group(0).strip()
                    continue
                elif len(candidate_role.split()) <= 5:
                    current_role_heading = candidate_role
                    continue

            if block.block_type not in (BlockType.LIST_ITEM, BlockType.PARAGRAPH):
                current_role_heading = None

            if block.block_type == BlockType.TABLE_ROW:
                frag = self._analyze_table_row(
                    block=block,
                    document_id=document_id,
                    document_name=parsed_doc.document_name,
                )
                if frag is not None:
                    frag_counter += 1
                    frag.fragment_id = f"frag-{frag_counter}"
                    frag.terminology_mappings = self.normalizer.normalize_fragment(
                        text=frag.text,
                        candidate_terms=frag.noun_chunks,
                        section_title=frag.section_title,
                    )
                    fragments.append(frag)
                continue

            doc = self.nlp(block.text)
            sentences = [s.text.strip() for s in doc.sents if s.text.strip()]

            for raw_sent in sentences:
                for sent in self._split_compound_obligations(raw_sent):
                    if len(sent) < 8:
                        continue
                    if DESCRIPTIVE_INTRO_RE.match(sent) and not OBLIGATION_RE.search(sent):
                        continue
                    frag = self._analyze_sentence(
                        sent=sent,
                        block_id=block.block_id,
                        block_type=block.block_type,
                        section_id=block.section_id,
                        section_number=block.section_number,
                        section_title=block.section_title,
                        page=block.page,
                        order_index=block.order_index,
                        inherited_actor=current_role_heading if block.block_type == BlockType.LIST_ITEM else None,
                    )
                    if frag is not None:
                        frag_counter += 1
                        frag.fragment_id = f"frag-{frag_counter}"
                        frag.document_id = document_id
                        frag.document_name = parsed_doc.document_name
                        frag.section_hierarchy = list(block.section_hierarchy)
                        frag.table_id = block.table_id
                        frag.terminology_mappings = self.normalizer.normalize_fragment(
                            text=frag.text,
                            candidate_terms=frag.noun_chunks,
                            section_title=frag.section_title,
                        )
                        fragments.append(frag)

        return fragments

    def _analyze_table_row(
        self,
        block,
        document_id: Optional[str],
        document_name: str,
    ) -> Optional[RequirementFragment]:
        """Extract a structured RequirementFragment from a parsed TABLE_ROW preserving header-value mapping and cell provenance."""
        cell_attr_pairs: Dict[str, List[Tuple[str, str]]] = {}
        cell_attr_cells: Dict[str, List[TableCell]] = {}
        prose_candidates: List[Tuple[str, TableCell]] = []
        row_header: Optional[str] = None

        row_cells_objs: List[TableCell] = list(block.cells or [])
        if not row_cells_objs and block.table_data and len(block.table_data) >= 2:
            headers, row_vals = block.table_data[0], block.table_data[1]
            r_idx = block.row_index or 1
            rh = row_vals[0] if row_vals else None
            for i, val in enumerate(row_vals):
                hdr = headers[i] if i < len(headers) else f"col_{i + 1}"
                row_cells_objs.append(
                    TableCell(
                        row_index=r_idx,
                        col_index=i,
                        header=hdr,
                        row_header=rh,
                        value=val,
                    )
                )

        for cell in row_cells_objs:
            val = cell.value.strip()
            if not val:
                continue
            if cell.col_index == 0 and cell.row_header:
                row_header = cell.row_header
            hdr = cell.header or ""
            mapped = _map_table_header(hdr)
            if mapped:
                if mapped == "action":
                    prose_candidates.append((val, cell))
                cell_attr_pairs.setdefault(mapped, []).append((hdr, val))
                cell_attr_cells.setdefault(mapped, []).append(cell)
            else:
                prose_candidates.append((val, cell))

        cell_attrs: Dict[str, str] = {}
        for attr_k, pairs in cell_attr_pairs.items():
            if len(pairs) == 1:
                cell_attrs[attr_k] = pairs[0][1]
            elif attr_k == "retention_period":
                # Keep clean joined display string without raw header prefixes inside values
                sub_parts = []
                for h, v in pairs:
                    sub_lbl = h.split("/")[-1].strip().lower() if "/" in h else ""
                    sub_parts.append(f"{v} {sub_lbl}".strip() if sub_lbl else v)
                cell_attrs[attr_k] = " and ".join(sub_parts)
            else:
                cell_attrs[attr_k] = "; ".join(f"{h}: {v}" if h else v for h, v in pairs)

        # Run sentence-level analysis on prose cell (if any) or full row text
        base_frag = self._analyze_sentence(
            sent=block.text,
            block_id=block.block_id,
            block_type=block.block_type,
            section_id=block.section_id,
            section_number=block.section_number,
            section_title=block.section_title,
            page=block.page,
            order_index=block.order_index,
        )
        # If prose cell itself contains an explicit obligation, analyze it for cleaner action/object/scope
        prose_frag = None
        prose_cell: Optional[TableCell] = None
        for cand, cand_cell in prose_candidates:
            if OBLIGATION_RE.search(cand):
                prose_frag = self._analyze_sentence(
                    sent=cand,
                    block_id=block.block_id,
                    block_type=block.block_type,
                    section_id=block.section_id,
                    section_number=block.section_number,
                    section_title=block.section_title,
                    page=block.page,
                    order_index=block.order_index,
                )
                if prose_frag:
                    prose_cell = cand_cell
                    break

        chosen = prose_frag or base_frag
        if chosen is None and not cell_attrs:
            return None

        if chosen is None:
            # Structured table row without modal verb (e.g. Control | Responsible Role | Frequency | Retention)
            doc = self.nlp(block.text)
            entities = list({e.text.strip() for e in getattr(doc, "ents", []) if e.text.strip()})
            noun_chunks = (
                [nc.text.strip() for nc in doc.noun_chunks if len(nc.text.strip()) > 2]
                if doc.has_annotation("DEP")
                else []
            )
            primary_attr = AttributeType.ACTION
            if "frequency" in cell_attrs and "action" not in cell_attrs:
                primary_attr = AttributeType.FREQUENCY
            elif "scope" in cell_attrs and "action" not in cell_attrs:
                primary_attr = AttributeType.SCOPE
            chosen = RequirementFragment(
                fragment_id="",
                text=block.text,
                block_id=block.block_id,
                block_type=block.block_type,
                section_id=block.section_id,
                section_number=block.section_number,
                section_title=block.section_title,
                page=block.page,
                order_index=block.order_index,
                is_anchor=False,
                is_exception="exception" in cell_attrs,
                obligation_strength=0.0,
                primary_attribute=primary_attr,
                attributes={"modality": "unknown"},
                entities=entities,
                noun_chunks=noun_chunks,
            )

        # Merge explicit table-column attributes (header-mapped attributes are authoritative for their cell)
        attr_cells: Dict[str, List[TableCell]] = {}
        if prose_frag and prose_cell is not None:
            for k_pf, v_pf in prose_frag.attributes.items():
                if v_pf and k_pf != "modality":
                    attr_cells[k_pf] = [prose_cell]

        if not prose_frag and cell_attrs:
            chosen.attributes.pop("object", None)
            chosen.attributes.pop("scope", None)
            chosen.attributes.pop("action", None)
            if "actor" not in cell_attrs:
                chosen.attributes.pop("actor", None)
            if "retention_period" in cell_attrs and "action" not in cell_attrs:
                chosen.attributes["action"] = "retain"
                if row_header:
                    chosen.attributes["object"] = row_header
                    chosen.attributes["scope"] = row_header
        for k, v in cell_attrs.items():
            cells_for_k = cell_attr_cells.get(k, [])
            if k == "action" and prose_frag and prose_frag.attributes.get("action"):
                # Keep parsed verb action and store nominal control name as object/scope if missing
                if "object" not in chosen.attributes:
                    chosen.attributes["object"] = v
                    if cells_for_k:
                        attr_cells["object"] = cells_for_k
                if "scope" not in chosen.attributes:
                    chosen.attributes["scope"] = v
                    if cells_for_k:
                        attr_cells["scope"] = cells_for_k
            elif k == "action":
                chosen.attributes["action"] = v
                chosen.attributes["object"] = v
                chosen.attributes["scope"] = v
                if cells_for_k:
                    attr_cells["action"] = cells_for_k
                    attr_cells["object"] = cells_for_k
                    attr_cells["scope"] = cells_for_k
            else:
                chosen.attributes[k] = v
                if cells_for_k:
                    attr_cells[k] = cells_for_k

        # Ensure table text preserves full row context while keeping prose_frag NLP extractions
        chosen.text = block.text
        chosen.document_id = document_id
        chosen.document_name = document_name
        chosen.block_type = BlockType.TABLE_ROW
        chosen.section_hierarchy = list(block.section_hierarchy)
        chosen.table_id = block.table_id
        chosen.row_index = block.row_index
        chosen.column_headers = list(block.column_headers or (block.table_data[0] if block.table_data else []))
        chosen.row_header = row_header
        chosen.attribute_cells = attr_cells
        chosen.extraction_method = "table_header_mapping" if (cell_attrs and not prose_frag) else "hybrid_nlp"
        if "exception" in cell_attrs and not OBLIGATION_RE.search(block.text):
            chosen.is_exception = True
            chosen.is_anchor = False
        return chosen

    @staticmethod
    def _split_compound_obligations(sent: str) -> List[str]:
        parts = re.split(r"(?:,\s+(?:and|but|while)\s+|;\s+)", sent)
        if len(parts) < 2:
            return [sent]
        # Only split if at least 2 clauses independently contain an explicit obligation
        ob_parts = [p.strip() for p in parts if OBLIGATION_RE.search(p)]
        if len(ob_parts) >= 2:
            return [p.strip() for p in parts if len(p.strip()) >= 8]
        return [sent]

    def _analyze_sentence(
        self,
        sent: str,
        block_id: str,
        block_type: BlockType,
        section_id: Optional[str],
        section_number: Optional[str],
        section_title: Optional[str],
        page: Optional[int],
        order_index: int,
        inherited_actor: Optional[str] = None,
    ) -> Optional[RequirementFragment]:
        attributes: Dict[str, str] = {}
        clause_id: Optional[str] = None
        if block_type != BlockType.TABLE_ROW:
            cm = CLAUSE_PREFIX_RE.match(sent)
            if cm:
                clause_id = cm.group(1).strip()
                sent = cm.group(2).strip()

        ob_match = OBLIGATION_RE.search(sent)
        freq_match = FREQUENCY_RE.search(sent)
        dead_match = DEADLINE_RE.search(sent)
        cond_match = CONDITION_RE.search(sent)
        applies_match = APPLIES_TO_RE.match(sent)
        exc_match = EXCEPTION_RE.search(sent)
        purp_match = PURPOSE_RE.search(sent)
        ref_matches = REFERENCE_RE.findall(sent)
        actor_match = ACTOR_RE.search(sent)
        coref_matches = COREF_RE.findall(sent)

        prohib_match = PROHIBITION_RE.search(sent)
        perm_match = PERMISSION_RE.search(sent)
        ret_match = RETENTION_RE.search(sent)
        ret_start_match = RETENTION_START_RE.search(sent)
        appr_match = APPROVAL_RE.search(sent)
        evid_match = EVIDENCE_RE.search(sent) if block_type != BlockType.TABLE_ROW else None
        dep_match = DEPENDENCY_RE.search(sent)

        # Keep only sentences that have at least one requirement-bearing signal
        has_signal = any(
            [
                ob_match, freq_match, dead_match, cond_match, applies_match, exc_match,
                purp_match, ref_matches, ret_match, appr_match, evid_match, dep_match,
            ]
        )
        if not has_signal:
            return None

        if prohib_match:
            attributes["modality"] = "must_not"
        elif perm_match:
            attributes["modality"] = "may"
        elif ob_match and "should" in ob_match.group(0).lower():
            attributes["modality"] = "should"
        elif ob_match:
            attributes["modality"] = "must"
        else:
            attributes["modality"] = "unknown"

        if freq_match:
            attributes["frequency"] = freq_match.group(0).strip()
        if dead_match:
            attributes["deadline"] = dead_match.group(0).strip()
            attributes["time_period"] = dead_match.group(0).strip()
        if ret_match:
            attributes["retention_period"] = ret_match.group(0).strip()
        if ret_start_match:
            attributes["retention_start_point"] = ret_start_match.group(0).strip()
        if appr_match:
            attributes["approval_requirement"] = appr_match.group(0).strip()
        if evid_match:
            attributes["evidence_requirement"] = evid_match.group(0).strip()
        if dep_match:
            attributes["dependency"] = dep_match.group(0).strip()
        if cond_match:
            attributes["condition"] = cond_match.group(0).strip()
        elif applies_match:
            cleaned_cond = re.sub(
                r"^(?:this\s+(?:requirement\s+|rule\s+|control\s+)?(?:applies|does\s+not\s+apply)\s+to|applies\s+to)\s+",
                "",
                sent.strip(),
                flags=re.IGNORECASE,
            ).rstrip(".")
            attributes["condition"] = cleaned_cond
        if exc_match:
            cleaned_exc = re.sub(
                r"^(?:(?:note|footnote\s*\d*)\s*[:\-]\s*|\*+\s*)",
                "",
                sent.strip(),
                flags=re.IGNORECASE,
            )
            attributes["exception"] = cleaned_exc
        if purp_match:
            attributes["purpose"] = purp_match.group(0).strip()
        if actor_match and not (
            appr_match and appr_match.start() <= actor_match.start() and actor_match.end() <= appr_match.end()
        ):
            attributes["actor"] = actor_match.group(0).strip()
        elif inherited_actor:
            attributes["actor"] = inherited_actor

        # Use spaCy for entities, noun chunks, and action/scope/actor extraction
        doc = self.nlp(sent)
        entities = list(
            {
                ent.text.strip()
                for ent in getattr(doc, "ents", [])
                if ent.text.strip()
            }
        )
        noun_chunks = []
        # Do not extract object/scope/action/actor from pure qualifier/exception fragments
        if applies_match or (exc_match and not ob_match):
            attributes.pop("actor", None)
            attributes.pop("object", None)
            attributes.pop("scope", None)
            attributes.pop("action", None)
        elif doc.has_annotation("DEP"):
            noun_chunks = [
                nc.text.strip()
                for nc in doc.noun_chunks
                if len(nc.text.strip()) > 2
            ]
            # Dependency-based actor fallback (active nsubj or passive agent)
            if "actor" not in attributes:
                dep_actor = self._extract_actor_from_dep(doc)
                if dep_actor:
                    attributes["actor"] = dep_actor

            # Extract qualifying "with <condition>" modifier on subject (e.g. "Employees with approved emergency access exceptions...")
            if "condition" not in attributes:
                subj_cond = self._extract_subject_condition(doc)
                if subj_cond:
                    attributes["condition"] = subj_cond

            # Extract action & scope from dependency parse if obligation exists
            if ob_match:
                action_str, scope_str = self._extract_action_and_scope(doc, sent)
                if action_str:
                    attributes["action"] = action_str
                if scope_str:
                    attributes["scope"] = scope_str
                    attributes["object"] = self._extract_object_head(doc, scope_str)
            elif noun_chunks:
                attributes.setdefault("object", noun_chunks[0])
        else:
            if ob_match:
                attributes["action"] = sent.strip()

        is_exception = bool(exc_match) and not bool(ob_match)
        starts_with_coref = bool(coref_matches) and (
            sent.lower().startswith(coref_matches[0].lower())
            or bool(
                re.match(
                    r"^(?:evidence|records?|approval|retention|documentation|copies)\s+(?:of|for|from)\s+(?:these|such|those|the\s+above)\b",
                    sent.lower(),
                )
            )
        )
        is_distinct_results_retention = bool(
            ret_match and re.match(r"^the\s+results?\b", sent.lower())
        )
        is_anchor = bool(ob_match) and not is_exception and (not starts_with_coref or is_distinct_results_retention)

        # Determine primary attribute
        if is_exception:
            primary_attr = AttributeType.EXCEPTION
        elif applies_match:
            primary_attr = AttributeType.CONDITION
        elif ob_match and "scope" in attributes:
            primary_attr = AttributeType.ACTION_AND_SCOPE
        elif ob_match:
            primary_attr = AttributeType.ACTION
        elif freq_match:
            primary_attr = AttributeType.FREQUENCY
        elif dead_match:
            primary_attr = AttributeType.DEADLINE
        elif cond_match:
            primary_attr = AttributeType.CONDITION
        elif purp_match:
            primary_attr = AttributeType.PURPOSE
        elif ref_matches:
            primary_attr = AttributeType.REFERENCE
        else:
            primary_attr = AttributeType.SCOPE

        obligation_strength = 0.0
        if ob_match:
            kw = ob_match.group(0).lower()
            if "must" in kw or "shall" in kw or "required" in kw or "prohibited" in kw:
                obligation_strength = 1.0
            elif "should" in kw or "will" in kw:
                obligation_strength = 0.8
            else:
                obligation_strength = 0.6

        return RequirementFragment(
            fragment_id="",
            clause_id=clause_id,
            text=sent,
            block_id=block_id,
            block_type=block_type,
            section_id=section_id,
            section_number=section_number,
            section_title=section_title,
            page=page,
            order_index=order_index,
            extraction_method=(
                "role_heading_inheritance"
                if (inherited_actor and not actor_match)
                else "hybrid_nlp"
            ),
            is_anchor=is_anchor,
            is_exception=is_exception,
            obligation_strength=obligation_strength,
            primary_attribute=primary_attr,
            attributes=attributes,
            entities=entities,
            noun_chunks=noun_chunks,
            references=[r.strip() for r in ref_matches],
            coref_hints=[c.strip() for c in coref_matches],
        )

    def _extract_subject_condition(self, doc) -> Optional[str]:
        for tok in doc:
            if tok.dep_ == "nsubj" and tok.head.dep_ == "ROOT":
                for child in tok.children:
                    if child.dep_ == "prep" and child.text.lower() == "with":
                        for pobj in child.children:
                            if pobj.dep_ == "pobj":
                                subtree = sorted(pobj.subtree, key=lambda t: t.i)
                                cond = " ".join(t.text for t in subtree).strip()
                                if cond and len(cond.split()) <= 8:
                                    return cond
        return None

    def _extract_actor_from_dep(self, doc) -> Optional[str]:
        pronouns = {"it", "they", "this", "that", "these", "those", "which", "who"}
        # 1. Passive agent: "by the Change Advisory Board" (skip if under "approve" -> belongs in approval_requirement)
        for tok in doc:
            if tok.dep_ == "agent" and tok.head.lemma_ != "approve":
                for child in tok.children:
                    if child.dep_ == "pobj":
                        subtree = sorted(child.subtree, key=lambda t: t.i)
                        cand = " ".join(t.text for t in subtree if t.pos_ != "DET").strip()
                        if cand and cand.lower() not in pronouns and len(cand.split()) <= 6:
                            return cand
        # 2. Active subject on ROOT verb only (avoid subordinate clauses and inanimate nouns)
        inanimate = {
            "result", "results", "record", "records", "log", "logs", "copy", "copies",
            "data", "backup", "backups", "exception", "exceptions", "policy",
            "schedule", "activity", "activities", "action", "actions", "event", "events",
            "permission", "permissions", "system", "systems", "account", "accounts",
            "information", "authentication", "access", "request", "requests",
        }
        for tok in doc:
            is_expected_subj = tok.dep_ == "nsubjpass" and tok.head.dep_ == "ROOT" and tok.head.lemma_ in ("expect", "require")
            if ((tok.dep_ == "nsubj" and tok.head.dep_ == "ROOT") or is_expected_subj) and tok.head.pos_ in ("VERB", "AUX"):
                if tok.text.lower() in pronouns or tok.lemma_.lower() in inanimate or tok.text.lower() in inanimate:
                    return None
                # Collect subject noun phrase excluding prep/relcl/acl subtrees
                excluded_tokens = set()
                for child in tok.children:
                    if child.dep_ in ("relcl", "acl", "prep"):
                        excluded_tokens.update(child.subtree)
                subtree = sorted(
                    [t for t in tok.subtree if t not in excluded_tokens],
                    key=lambda t: t.i,
                )
                cand = " ".join(t.text for t in subtree if t.pos_ != "DET").strip()
                if cand and cand.lower() not in pronouns and len(cand.split()) <= 6:
                    if any(c.dep_ in ("dobj", "xcomp", "prep") for c in tok.head.children) or any(
                        c.text.lower() == "responsible" for c in tok.head.children
                    ):
                        return cand
        return None

    def _extract_action_and_scope(self, doc, sent: str) -> Tuple[Optional[str], Optional[str]]:
        modal_verbs = [
            tok.head
            for tok in doc
            if tok.dep_ == "aux"
            and tok.text.lower() in ("must", "shall", "should", "may", "can", "will")
            and tok.head.pos_ in ("VERB", "AUX")
        ]
        root_verbs = modal_verbs or [tok for tok in doc if tok.dep_ == "ROOT" and tok.pos_ in ("VERB", "AUX")]
        if not root_verbs:
            return sent.strip(), None
        root = root_verbs[0]

        # Handle "is/are responsible for <gerund>"
        if root.lemma_ == "be":
            for child in root.children:
                if child.text.lower() == "responsible":
                    for gc in child.children:
                        if gc.text.lower() == "for":
                            for pcomp in gc.children:
                                if pcomp.pos_ == "VERB":
                                    action = f"responsible for {pcomp.text}"
                                    dobj = [c for c in pcomp.children if c.dep_ in ("dobj", "pobj")]
                                    scope = " ".join(t.text for t in sorted(dobj[0].subtree, key=lambda t: t.i)).replace(" - ", "-") if dobj else None
                                    return action, scope
                    return "responsible", None

        # Unwrap "expected to <verb>" / "required to <verb>"
        if root.lemma_ in ("expect", "require"):
            xcomps = [c for c in root.children if c.dep_ == "xcomp" and c.pos_ == "VERB"]
            if xcomps:
                xc = xcomps[0]
                dobj = [c for c in xc.children if c.dep_ in ("dobj", "pobj")]
                scope = " ".join(t.text for t in sorted(dobj[0].subtree, key=lambda t: t.i)).replace(" - ", "-") if dobj else None
                return xc.text, scope

        # Collect verb phrase (avoid bare "be"/"are" and pre-root subject modifiers)
        verb_tokens = [root]
        for child in root.children:
            if child.dep_ in ("xcomp", "ccomp") and child.i < root.i:
                continue
            if child.dep_ in ("xcomp", "ccomp", "prt", "neg", "auxpass") and child.pos_ in ("VERB", "PART", "ADV", "AUX"):
                verb_tokens.append(child)
            elif child.dep_ == "conj" and child.pos_ == "VERB" and child.i > root.i:
                verb_tokens.append(child)
        verb_tokens = sorted(verb_tokens, key=lambda t: t.i)
        # Strip bare "be" if a meaningful past participle / verb is already present
        if len(verb_tokens) > 1:
            filtered = [t for t in verb_tokens if t.lemma_ != "be"]
            if filtered:
                verb_tokens = filtered
        action = " ".join(t.text for t in verb_tokens)

        # Collect direct object / passive subject as scope
        scope_parts = []
        for child in root.children:
            if child.dep_ in ("dobj", "nsubjpass", "pobj", "attr"):
                subtree = sorted(child.subtree, key=lambda t: t.i)
                scope_parts.append(" ".join(t.text for t in subtree))
        if not scope_parts:
            for tok in doc:
                if tok.dep_ in ("dobj", "nsubjpass") and tok.head in verb_tokens:
                    subtree = sorted(tok.subtree, key=lambda t: t.i)
                    scope_parts.append(" ".join(t.text for t in subtree))
        if not scope_parts:
            aux_toks = [t for t in root.children if t.dep_ == "aux"]
            if aux_toks and aux_toks[0].i > 0:
                pre_modal = doc[: aux_toks[0].i].text.strip().rstrip(",")
                if pre_modal:
                    scope_parts.append(pre_modal)

        scope = scope_parts[0] if scope_parts else None
        return action, scope

    @staticmethod
    def _extract_object_head(doc, scope_str: str) -> str:
        """Extract a concise target object noun phrase from the dependency parse or scope string."""
        for nc in doc.noun_chunks:
            nc_txt = nc.text.strip().replace(" - ", "-")
            if nc_txt.lower() in scope_str.lower().replace(" - ", "-") and len(nc_txt) >= 3:
                # Prefer direct object / passive subject noun chunks
                if nc.root.dep_ in ("dobj", "nsubjpass", "pobj", "attr"):
                    return nc_txt
        return scope_str.replace(" - ", "-")
