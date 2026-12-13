from __future__ import annotations

import io
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import docx
import pymupdf

from .models import BlockType, DocumentBlock, DocumentSection, ParsedDocument, TableCell

HEADING_NUMBER_RE = re.compile(
    r"^(?:(?:Section|Article|Clause|Control)\s+)?(\d+(?:\.\d+)*)\s*[:.\-–]?\s+(.+)$",
    re.IGNORECASE,
)
CLAUSE_START_RE = re.compile(r"^\d+(?:\.\d+)+\.?\s+\S")
MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
LIST_ITEM_RE = re.compile(r"^(?:[-*•]|\d+[.)]|\([a-zA-Z0-9]+\)|[a-zA-Z][.)])\s+(.+)$")
CAPTION_RE = re.compile(
    r"^(?:Table|Figure|Exhibit|Schedule)\s+\d+(?:\.\d+)*(?:\s*\(cont(?:inued)?\.?\))?\s*(?:[:.\-–]\s*.*)?$",
    re.IGNORECASE,
)
FOOTNOTE_RE = re.compile(
    r"^(?:(?:\*+|†|‡)\s+\S+|Note\s*[:\-]\s+.+|Footnote\s*\d*\s*[:\-]\s+.+|\[\d+\]\s+.+)$",
    re.IGNORECASE,
)
MODAL_GUARD_RE = re.compile(
    r"\b(must|shall|should|may|required\s+to|expected\s+to|is\s+responsible\s+for)\b",
    re.IGNORECASE,
)


# Restore boundaries lost when a converter joins a numbered uppercase
# heading to the following sentence. Require at least two heading words.
_INLINE_HEADING = re.compile(
    r"(?<!\S)(\d+(?:\.\d+)*\.[ \t]+[A-Z][A-Z-]+(?:[ \t]+(?:&|[A-Z][A-Z-]+)){1,9})"
    r"(?=[ \t]+[A-Z][a-z])"
)


def _restore_headings(text: str) -> str:
    boundaries = set()
    for match in _INLINE_HEADING.finditer(text):
        if match.start():
            boundaries.add(match.start() - 1)
        boundaries.add(match.end())
    if not boundaries:
        return text
    chars = list(text)
    for index in boundaries:
        chars[index] = "\n"
    return "".join(chars)


def _docx_parts(doc):
    from docx.oxml.text.paragraph import CT_P
    from docx.text.paragraph import Paragraph

    for child in doc.element.body.iterchildren():
        if not isinstance(child, CT_P):
            yield child, None
            continue
        text = _restore_headings(Paragraph(child, doc).text)
        # Keep ordinary soft wraps inside their original paragraph.
        parts = re.split(r"\n(?=\d+(?:\.\d+)*\.\s+[A-Z][A-Z-]+\b)", text)
        for part in parts:
            heading, sep, body = part.partition("\n")
            if sep and heading.isupper() and HEADING_NUMBER_RE.match(heading):
                yield child, heading
                yield child, body
            else:
                yield child, part


def _pdf_section_blocks(blocks):
    """Keep numbered headings separate when the PDF groups several sections together."""
    for block in blocks:
        lines = []
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            raw = "".join(span.get("text", "") for span in spans)
            restored = _restore_headings(raw)
            if restored == raw:
                lines.append(line)
            else:
                for part in restored.splitlines():
                    lines.append({**line, "spans": [{**spans[0], "text": part}]})
        # Some PDF producers group the bold role label with the first bullet.
        if len(lines) >= 2:
            label = lines[0].get("spans", [])
            bullet = "".join(x.get("text", "") for x in lines[1].get("spans", [])).strip()
            if (bullet.startswith("\u2022") and label
                    and all("bold" in x.get("font", "").lower() for x in label)):
                yield {**block, "lines": lines[:1], "list_label": True}
                lines = lines[1:]
        start = 0
        for index, line in enumerate(lines):
            title = "".join(span.get("text", "") for span in line.get("spans", [])).strip()
            if HEADING_NUMBER_RE.match(title) and title.isupper() and _is_likely_heading_line(title):
                if start < index:
                    yield {**block, "lines": lines[start:index]}
                yield {**block, "lines": [line]}
                start = index + 1
        if not start or start < len(lines):
            yield {**block, "lines": lines[start:]}


def _extract_heading_info(text: str) -> Tuple[Optional[str], str]:
    m = HEADING_NUMBER_RE.match(text.strip())
    if m:
        return m.group(1), m.group(2).strip()
    return None, text.strip()


def _is_likely_heading_line(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 120 or MODAL_GUARD_RE.search(s):
        return False
    if CAPTION_RE.match(s) or FOOTNOTE_RE.match(s):
        return False
    if HEADING_NUMBER_RE.match(s) and not s.endswith(".") and len(s.split()) <= 12:
        return True
    if s.isupper() and len(s.split()) <= 10:
        return True
    return False


def _flatten_multirow_headers(raw_rows: List[List[str]]) -> Tuple[List[str], int]:
    """
    Normalize whitespace, flatten 2-row merged headers (e.g. 'Retention' + 'Online'/'Archive'
    -> 'Retention / Online', 'Retention / Archive'), and deduplicate remaining duplicate headers.
    Returns (headers, data_start_index).
    """
    if not raw_rows:
        return [], 0
    row0 = [re.sub(r"\s+", " ", c).strip() for c in raw_rows[0]]
    data_start = 1
    if len(raw_rows) >= 2:
        row1 = [re.sub(r"\s+", " ", c).strip() for c in raw_rows[1]]
        is_sub_hdr = (
            len(row1) == len(row0)
            and row1[0] == ""
            and any(row1[1:])
            and all(
                (not c) or (len(c.split()) <= 3 and not any(ch.isdigit() for ch in c))
                for c in row1[1:]
            )
        )
        if is_sub_hdr:
            row0 = [
                f"{h} / {sub}" if (h and sub and h.lower() != sub.lower()) else (sub or h)
                for h, sub in zip(row0, row1)
            ]
            data_start = 2

    seen_counts: Dict[str, int] = {}
    unique_headers: List[str] = []
    for h in row0:
        if not h:
            unique_headers.append(h)
            continue
        cnt = seen_counts.get(h, 0) + 1
        seen_counts[h] = cnt
        unique_headers.append(h if cnt == 1 else f"{h}_{cnt}")
    return unique_headers, data_start


def _recover_boundary_split_words(
    table: Any,
    extracted: List[List[Any]],
    row_index: int,
    row_cells: List[str],
    page_words: List[Tuple[float, float, float, float, str, int, int, int]],
) -> List[str]:
    """Reassign any word crossing a detected column boundary by its center point."""
    column_count = len(row_cells)
    row_count = len(extracted)
    table_cells = getattr(table, "cells", [])
    if column_count < 2 or len(table_cells) != column_count * row_count:
        return row_cells

    boxes = [table_cells[col * row_count + row_index] for col in range(column_count)]
    if any(box is None for box in boxes):
        return row_cells
    boundaries = [boxes[0][0]] + [box[2] for box in boxes]
    if any(boundaries[i] >= boundaries[i + 1] for i in range(column_count)):
        return row_cells
    row_top = min(box[1] for box in boxes)
    row_bottom = max(box[3] for box in boxes)
    words = [
        word for word in page_words
        if row_top <= (word[1] + word[3]) / 2 <= row_bottom
        and boundaries[0] <= (word[0] + word[2]) / 2 <= boundaries[-1]
    ]
    if not any(
        word[0] < boundary < word[2]
        for word in words
        for boundary in boundaries[1:-1]
    ):
        return row_cells

    columns: List[List[Tuple[int, int, int, str]]] = [[] for _ in range(column_count)]
    for word in words:
        center_x = (word[0] + word[2]) / 2
        col_index = next(
            (i for i in range(column_count - 1) if center_x < boundaries[i + 1]),
            column_count - 1,
        )
        columns[col_index].append((word[5], word[6], word[7], word[4]))
    return [
        " ".join(token for _, _, _, token in sorted(column_words))
        for column_words in columns
    ]


def _section_hierarchy(section_stack: List[DocumentSection]) -> List[str]:
    return [f"{s.number}. {s.title}" if s.number else s.title for s in section_stack]


def _build_table_row_payload(
    headers: List[str],
    row_cells: List[str],
    row_index: int,
    merged_flags: Optional[List[bool]] = None,
) -> Tuple[str, List[TableCell], bool]:
    row_header = row_cells[0] if row_cells else None
    cells: List[TableCell] = []
    text_parts: List[str] = []
    uncertain = len(row_cells) != len(headers) or any(not h for h in headers)
    for col_idx, val in enumerate(row_cells):
        hdr = headers[col_idx] if col_idx < len(headers) and headers[col_idx] else f"col_{col_idx + 1}"
        is_m = merged_flags[col_idx] if merged_flags and col_idx < len(merged_flags) else False
        if is_m:
            uncertain = True
        cells.append(
            TableCell(
                row_index=row_index,
                col_index=col_idx,
                header=hdr,
                row_header=row_header,
                value=val,
                is_merged=is_m,
            )
        )
        if val:
            if col_idx < len(headers) and headers[col_idx]:
                text_parts.append(f"{headers[col_idx]}: {val}")
            else:
                text_parts.append(val)
    return "; ".join(text_parts), cells, uncertain


class DocumentParser:
    """Stage A: Parses PDF, DOCX, TXT, and Markdown while preserving structure and traceability."""

    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

    def parse_file(self, file_path: str | Path) -> ParsedDocument:
        path = Path(file_path)
        ext = path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {ext}. Supported: {sorted(self.SUPPORTED_EXTENSIONS)}")

        if ext == ".pdf":
            return self._parse_pdf(path)
        elif ext == ".docx":
            return self._parse_docx(path)
        else:
            return self._parse_text_or_md(path, ext.lstrip("."))

    def parse_bytes(self, data: bytes, filename: str) -> ParsedDocument:
        ext = Path(filename).suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {ext}. Supported: {sorted(self.SUPPORTED_EXTENSIONS)}")

        if ext == ".pdf":
            return self._parse_pdf_bytes(data, filename)
        elif ext == ".docx":
            return self._parse_docx_bytes(data, filename)
        else:
            text = data.decode("utf-8", errors="replace")
            return self._parse_text_content(text, filename, ext.lstrip("."))

    # ------------------------------------------------------------------
    # PDF Parsing (with OCR fallback for scanned pages)
    # ------------------------------------------------------------------
    def _parse_pdf(self, path: Path) -> ParsedDocument:
        with open(path, "rb") as f:
            return self._parse_pdf_bytes(f.read(), path.name)

    def _parse_pdf_bytes(self, data: bytes, filename: str) -> ParsedDocument:
        doc = pymupdf.open(stream=data, filetype="pdf")
        warnings: List[str] = []
        sections: List[DocumentSection] = []
        blocks: List[DocumentBlock] = []
        captions: List[str] = []
        footnotes: List[str] = []
        table_metas: Dict[str, Dict[str, Any]] = {}

        meta = doc.metadata or {}
        title = meta.get("title") or Path(filename).stem

        current_section: Optional[DocumentSection] = None
        section_stack: List[DocumentSection] = []
        list_stack: List[Tuple[int, str]] = []
        order_idx = 0
        sec_counter = 0
        table_counter = 0
        last_table_id: Optional[str] = None
        pending_caption: Optional[str] = None
        last_block_was_table = False
        pages_processed: List[int] = []
        empty_pages: List[int] = []

        for page_idx in range(len(doc)):
            page_num = page_idx + 1
            pages_processed.append(page_num)
            blocks_before_page = len(blocks)
            page = doc[page_idx]
            page_text = page.get_text("text").strip()

            # OCR fallback if page has no/minimal text
            if len(page_text) < 20:
                ocr_text, ocr_warn = self._try_ocr_page(page, page_num)
                if ocr_warn:
                    warnings.append(ocr_warn)
                if ocr_text:
                    page_text = ocr_text
                    for line in page_text.splitlines():
                        line_s = line.strip()
                        if not line_s:
                            continue
                        order_idx += 1
                        if _is_likely_heading_line(line_s):
                            sec_counter += 1
                            num, stitle = _extract_heading_info(line_s)
                            level = len(num.split(".")) if num else 1
                            while section_stack and section_stack[-1].level >= level:
                                section_stack.pop()
                            parent_id = section_stack[-1].section_id if section_stack else None
                            sec = DocumentSection(
                                section_id=f"sec-{sec_counter}",
                                title=stitle,
                                number=num or str(sec_counter),
                                level=level,
                                parent_id=parent_id,
                                page_start=page_num,
                                page_end=page_num,
                            )
                            sections.append(sec)
                            section_stack.append(sec)
                            current_section = sec
                            list_stack.clear()
                            blocks.append(
                                DocumentBlock(
                                    block_id=f"blk-{order_idx}",
                                    block_type=BlockType.HEADING,
                                    text=line_s,
                                    section_id=sec.section_id,
                                    section_number=sec.number,
                                    section_title=sec.title,
                                    section_hierarchy=_section_hierarchy(section_stack),
                                    page=page_num,
                                    order_index=order_idx,
                                )
                            )
                        else:
                            btype = BlockType.LIST_ITEM if LIST_ITEM_RE.match(line_s) else BlockType.PARAGRAPH
                            blocks.append(
                                DocumentBlock(
                                    block_id=f"blk-{order_idx}",
                                    block_type=btype,
                                    text=line_s,
                                    section_id=current_section.section_id if current_section else None,
                                    section_number=current_section.number if current_section else None,
                                    section_title=current_section.title if current_section else None,
                                    section_hierarchy=_section_hierarchy(section_stack),
                                    page=page_num,
                                    order_index=order_idx,
                                )
                            )
                    continue

            table_positions = {}
            # Extract tables on page if supported
            table_bboxes: List[Tuple[float, float, float, float]] = []
            try:
                tables = page.find_tables()
                for tbl in tables:
                    extracted = tbl.extract()
                    if extracted and len(extracted) >= 2:
                        page_words = page.get_text("words")
                        if getattr(tbl, "bbox", None):
                            table_bboxes.append(tuple(tbl.bbox))
                        headers = [str(c or "").strip() for c in extracted[0]]
                        prev_meta = table_metas.get(last_table_id) if last_table_id else None
                        is_cont = bool(
                            prev_meta
                            and prev_meta.get("headers") == headers
                            and prev_meta.get("page_end") == page_num - 1
                        ) or bool(pending_caption and "cont" in pending_caption.lower())

                        if is_cont and last_table_id:
                            t_id = last_table_id
                            table_metas[t_id]["page_end"] = page_num
                            table_metas[t_id]["is_continuation"] = True
                            row_start = int(table_metas[t_id]["row_count"])
                        else:
                            table_counter += 1
                            t_id = f"tbl-{table_counter}"
                            row_start = 0
                            table_metas[t_id] = {
                                "table_id": t_id,
                                "caption": pending_caption,
                                "headers": headers,
                                "row_headers": [],
                                "footnotes": [],
                                "page": page_num,
                                "page_end": page_num,
                                "is_continuation": False,
                                "uncertain": any(not h for h in headers),
                                "uncertainty_reason": "Blank table column header(s) detected." if any(not h for h in headers) else None,
                                "section_id": current_section.section_id if current_section else None,
                                "section_number": current_section.number if current_section else None,
                                "section_title": current_section.title if current_section else None,
                                "row_count": 0,
                            }
                        pending_caption = None

                        for r_offset, row in enumerate(extracted[1:], start=1):
                            row_cells = [str(c or "").strip() for c in row]
                            if not any(row_cells):
                                continue
                            row_cells = _recover_boundary_split_words(
                                tbl, extracted, r_offset, row_cells, page_words
                            )
                            r_idx = row_start + r_offset
                            row_text, cells, row_uncertain = _build_table_row_payload(headers, row_cells, r_idx)
                            if row_uncertain:
                                table_metas[t_id]["uncertain"] = True
                                table_metas[t_id]["uncertainty_reason"] = (
                                    table_metas[t_id].get("uncertainty_reason")
                                    or "Irregular table row cell count or blank header."
                                )
                            if row_cells and row_cells[0]:
                                table_metas[t_id]["row_headers"].append(row_cells[0])
                            table_metas[t_id]["row_count"] = r_idx
                            order_idx += 1
                            blocks.append(
                                DocumentBlock(
                                    block_id=f"blk-{order_idx}",
                                    block_type=BlockType.TABLE_ROW,
                                    text=row_text,
                                    section_id=current_section.section_id if current_section else None,
                                    section_number=current_section.number if current_section else None,
                                    section_title=current_section.title if current_section else None,
                                    section_hierarchy=_section_hierarchy(section_stack),
                                    page=page_num,
                                    order_index=order_idx,
                                    table_id=t_id,
                                    row_index=r_idx,
                                    column_headers=headers,
                                    cells=cells,
                                    table_data=[headers, row_cells],
                                )
                            )
                            if getattr(tbl, "bbox", None):
                                table_positions[blocks[-1].block_id] = tbl.bbox[1]
                            last_table_id = t_id
                            last_block_was_table = True
            except Exception:
                pass

            # Table discovery runs before prose. Insert rows at their physical
            # position so they inherit the section above the table on this page.
            pending_rows = [row for row in blocks[blocks_before_page:] if row.block_id in table_positions]
            if pending_rows:
                blocks[blocks_before_page:] = [b for b in blocks[blocks_before_page:] if b.block_id not in table_positions]
                pending_rows.sort(key=lambda row: (table_positions[row.block_id], row.order_index), reverse=True)

            def place_rows(top):
                while pending_rows and table_positions[pending_rows[-1].block_id] <= top:
                    row = pending_rows.pop()
                    if current_section:
                        row.section_id = current_section.section_id
                        row.section_number = current_section.number
                        row.section_title = current_section.title
                        row.section_hierarchy = _section_hierarchy(section_stack)
                    blocks.append(row)

            # Extract text blocks with font info to detect headings
            page_dict = page.get_text("dict")
            text_blocks = page_dict.get("blocks", [])
            if pending_rows:
                # Footers can be the first drawing operation in the content stream.
                text_blocks = sorted(text_blocks, key=lambda b: b.get("bbox", (0, 0))[1])
            for b in _pdf_section_blocks(text_blocks):
                if b.get("type") != 0:
                    continue
                bbox = b.get("bbox")
                if bbox and pending_rows:
                    place_rows(bbox[1])
                if bbox and table_bboxes:
                    cx = (bbox[0] + bbox[2]) / 2.0
                    cy = (bbox[1] + bbox[3]) / 2.0
                    if any(tb[0] - 2 <= cx <= tb[2] + 2 and tb[1] - 2 <= cy <= tb[3] + 2 for tb in table_bboxes):
                        continue

                lines_text = []
                max_font_size = 0.0
                is_bold = False
                first_x0 = float(bbox[0]) if bbox else 0.0
                for line in b.get("lines", []):
                    spans = line.get("spans", [])
                    line_str = "".join(s.get("text", "") for s in spans).strip()
                    if line_str:
                        lines_text.append(line_str)
                    for s in spans:
                        max_font_size = max(max_font_size, float(s.get("size", 0)))
                        if "bold" in s.get("font", "").lower() or (s.get("flags", 0) & 16):
                            is_bold = True

                block_text = " ".join(lines_text).strip()
                if not block_text:
                    continue

                if CAPTION_RE.match(block_text):
                    order_idx += 1
                    captions.append(block_text)
                    pending_caption = block_text
                    last_block_was_table = False
                    blocks.append(
                        DocumentBlock(
                            block_id=f"blk-{order_idx}",
                            block_type=BlockType.CAPTION,
                            text=block_text,
                            section_id=current_section.section_id if current_section else None,
                            section_number=current_section.number if current_section else None,
                            section_title=current_section.title if current_section else None,
                            section_hierarchy=_section_hierarchy(section_stack),
                            page=page_num,
                            order_index=order_idx,
                        )
                    )
                    continue

                if FOOTNOTE_RE.match(block_text):
                    order_idx += 1
                    footnotes.append(block_text)
                    if last_block_was_table and last_table_id and last_table_id in table_metas:
                        table_metas[last_table_id]["footnotes"].append(block_text)
                    blocks.append(
                        DocumentBlock(
                            block_id=f"blk-{order_idx}",
                            block_type=BlockType.FOOTNOTE,
                            text=block_text,
                            section_id=current_section.section_id if current_section else None,
                            section_number=current_section.number if current_section else None,
                            section_title=current_section.title if current_section else None,
                            section_hierarchy=_section_hierarchy(section_stack),
                            page=page_num,
                            order_index=order_idx,
                            table_id=last_table_id if last_block_was_table else None,
                        )
                    )
                    continue

                is_heading = False
                if len(block_text) < 120 and (
                    (is_bold and max_font_size >= 11.5 and not block_text.endswith("."))
                    or _is_likely_heading_line(block_text)
                ):
                    is_heading = True

                order_idx += 1
                if is_heading:
                    last_block_was_table = False
                    num, stitle = _extract_heading_info(block_text)
                    # Treat unnumbered first heading on page 1 as document title, not Section 1
                    if num is None and sec_counter == 0 and page_num == 1:
                        title = stitle
                        continue
                    sec_counter += 1
                    level = len(num.split(".")) if num else 1
                    while section_stack and section_stack[-1].level >= level:
                        section_stack.pop()
                    parent_id = section_stack[-1].section_id if section_stack else None
                    sec = DocumentSection(
                        section_id=f"sec-{sec_counter}",
                        title=stitle,
                        number=num or str(sec_counter),
                        level=level,
                        parent_id=parent_id,
                        page_start=page_num,
                        page_end=page_num,
                    )
                    sections.append(sec)
                    section_stack.append(sec)
                    current_section = sec
                    list_stack.clear()
                    blocks.append(
                        DocumentBlock(
                            block_id=f"blk-{order_idx}",
                            block_type=BlockType.HEADING,
                            text=block_text,
                            section_id=sec.section_id,
                            section_number=sec.number,
                            section_title=sec.title,
                            section_hierarchy=_section_hierarchy(section_stack),
                            page=page_num,
                            order_index=order_idx,
                        )
                    )
                else:
                    last_block_was_table = False
                    if current_section:
                        current_section.page_end = page_num
                    if b.get("list_label"):
                        block_text = block_text.rstrip(":") + ":"
                    is_list = bool(LIST_ITEM_RE.match(block_text))
                    btype = BlockType.LIST_ITEM if is_list else BlockType.PARAGRAPH
                    list_lvl = None
                    parent_blk_id = None
                    if is_list:
                        list_lvl = max(0, int((first_x0 - 72.0) // 18.0)) if first_x0 > 72.0 else 0
                        while list_stack and list_stack[-1][0] >= list_lvl:
                            list_stack.pop()
                        parent_blk_id = list_stack[-1][1] if list_stack else None
                        list_stack.append((list_lvl, f"blk-{order_idx}"))
                    else:
                        list_stack.clear()
                    blocks.append(
                        DocumentBlock(
                            block_id=f"blk-{order_idx}",
                            block_type=btype,
                            text=block_text,
                            section_id=current_section.section_id if current_section else None,
                            section_number=current_section.number if current_section else None,
                            section_title=current_section.title if current_section else None,
                            section_hierarchy=_section_hierarchy(section_stack),
                            page=page_num,
                            order_index=order_idx,
                            parent_block_id=parent_blk_id,
                            list_level=list_lvl,
                        )
                    )
            if table_positions:
                place_rows(float("inf"))
                for pos, block in enumerate(blocks[blocks_before_page:], blocks_before_page + 1):
                    block.order_index = pos
            if len(blocks) == blocks_before_page:
                empty_pages.append(page_num)
                warnings.append(f"Page {page_num} is empty (no extractable text or tables).")

        meta_out = dict(meta)
        meta_out["tables"] = list(table_metas.values())
        meta_out["pages_processed"] = pages_processed
        meta_out["empty_pages"] = empty_pages
        return ParsedDocument(
            document_name=filename,
            file_type="pdf",
            title=title,
            num_pages=len(doc),
            sections=sections,
            blocks=blocks,
            captions=captions,
            footnotes=footnotes,
            warnings=warnings,
            metadata=meta_out,
        )

    def _try_ocr_page(self, page: Any, page_num: int) -> Tuple[str, Optional[str]]:
        try:
            import pytesseract
            from PIL import Image

            pix = page.get_pixmap(dpi=200)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            text = pytesseract.image_to_string(img)
            return text.strip(), None
        except Exception as e:
            return "", f"Page {page_num} appears scanned; OCR unavailable or failed ({e})."

    # ------------------------------------------------------------------
    # DOCX Parsing
    # ------------------------------------------------------------------
    def _parse_docx(self, path: Path) -> ParsedDocument:
        with open(path, "rb") as f:
            return self._parse_docx_bytes(f.read(), path.name)

    def _parse_docx_bytes(self, data: bytes, filename: str) -> ParsedDocument:
        doc = docx.Document(io.BytesIO(data))
        sections: List[DocumentSection] = []
        blocks: List[DocumentBlock] = []
        captions: List[str] = []
        footnotes: List[str] = []
        table_metas: Dict[str, Dict[str, Any]] = {}
        section_stack: List[DocumentSection] = []
        list_stack: List[Tuple[int, str]] = []
        current_section: Optional[DocumentSection] = None
        order_idx = 0
        sec_counter = 0
        table_counter = 0
        last_table_id: Optional[str] = None
        pending_caption: Optional[str] = None
        last_block_was_table = False

        # Iterate body elements in reading order (paragraphs & tables)
        from docx.oxml.table import CT_Tbl
        from docx.oxml.text.paragraph import CT_P
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        title = (doc.core_properties.title if doc.core_properties and doc.core_properties.title else None) or Path(filename).stem

        for child, part in _docx_parts(doc):
            if isinstance(child, CT_P):
                para = Paragraph(child, doc)
                text = part.strip()
                if not text:
                    continue
                style_name = (para.style.name or "").lower() if para.style else ""

                if CAPTION_RE.match(text) or style_name.startswith("caption"):
                    order_idx += 1
                    captions.append(text)
                    pending_caption = text
                    last_block_was_table = False
                    blocks.append(
                        DocumentBlock(
                            block_id=f"blk-{order_idx}",
                            block_type=BlockType.CAPTION,
                            text=text,
                            section_id=current_section.section_id if current_section else None,
                            section_number=current_section.number if current_section else None,
                            section_title=current_section.title if current_section else None,
                            section_hierarchy=_section_hierarchy(section_stack),
                            order_index=order_idx,
                        )
                    )
                    continue

                if FOOTNOTE_RE.match(text) or "footnote" in style_name:
                    order_idx += 1
                    footnotes.append(text)
                    if last_block_was_table and last_table_id and last_table_id in table_metas:
                        table_metas[last_table_id]["footnotes"].append(text)
                    blocks.append(
                        DocumentBlock(
                            block_id=f"blk-{order_idx}",
                            block_type=BlockType.FOOTNOTE,
                            text=text,
                            section_id=current_section.section_id if current_section else None,
                            section_number=current_section.number if current_section else None,
                            section_title=current_section.title if current_section else None,
                            section_hierarchy=_section_hierarchy(section_stack),
                            order_index=order_idx,
                            table_id=last_table_id if last_block_was_table else None,
                        )
                    )
                    continue

                is_heading = style_name.startswith("heading") or _is_likely_heading_line(text)
                order_idx += 1

                if is_heading:
                    last_block_was_table = False
                    sec_counter += 1
                    num, stitle = _extract_heading_info(text)
                    level = 1
                    if style_name.startswith("heading"):
                        try:
                            level = int(style_name.replace("heading", "").strip())
                        except ValueError:
                            level = 1
                    elif num:
                        level = len(num.split("."))

                    while section_stack and section_stack[-1].level >= level:
                        section_stack.pop()
                    parent_id = section_stack[-1].section_id if section_stack else None

                    sec = DocumentSection(
                        section_id=f"sec-{sec_counter}",
                        title=stitle,
                        number=num or str(sec_counter),
                        level=level,
                        parent_id=parent_id,
                    )
                    sections.append(sec)
                    section_stack.append(sec)
                    current_section = sec
                    list_stack.clear()
                    blocks.append(
                        DocumentBlock(
                            block_id=f"blk-{order_idx}",
                            block_type=BlockType.HEADING,
                            text=text,
                            section_id=sec.section_id,
                            section_number=sec.number,
                            section_title=sec.title,
                            section_hierarchy=_section_hierarchy(section_stack),
                            order_index=order_idx,
                        )
                    )
                else:
                    last_block_was_table = False
                    p_pr = para._element.pPr
                    has_num_pr = p_pr is not None and p_pr.numPr is not None
                    is_list = "list" in style_name or has_num_pr or bool(LIST_ITEM_RE.match(text))
                    btype = BlockType.LIST_ITEM if is_list else BlockType.PARAGRAPH
                    list_lvl = None
                    parent_blk_id = None
                    if is_list:
                        list_lvl = 0
                        if has_num_pr and p_pr.numPr.ilvl is not None:
                            try:
                                list_lvl = int(p_pr.numPr.ilvl.val)
                            except Exception:
                                list_lvl = 0
                        elif "list" in style_name:
                            m_lvl = re.search(r"(\d+)$", style_name)
                            if m_lvl:
                                list_lvl = max(int(m_lvl.group(1)) - 1, 0)
                        while list_stack and list_stack[-1][0] >= list_lvl:
                            list_stack.pop()
                        parent_blk_id = list_stack[-1][1] if list_stack else None
                        list_stack.append((list_lvl, f"blk-{order_idx}"))
                    else:
                        list_stack.clear()

                    blocks.append(
                        DocumentBlock(
                            block_id=f"blk-{order_idx}",
                            block_type=btype,
                            text=text,
                            section_id=current_section.section_id if current_section else None,
                            section_number=current_section.number if current_section else None,
                            section_title=current_section.title if current_section else None,
                            section_hierarchy=_section_hierarchy(section_stack),
                            order_index=order_idx,
                            parent_block_id=parent_blk_id,
                            list_level=list_lvl,
                        )
                    )
            elif isinstance(child, CT_Tbl):
                list_stack.clear()
                table = Table(child, doc)
                rows = [[re.sub(r"\s+", " ", cell.text).strip() for cell in row.cells] for row in table.rows]
                if not rows:
                    continue
                headers, data_start_idx = _flatten_multirow_headers(rows)
                seen_tcs: set[Any] = set()
                is_cont = bool(pending_caption and "cont" in pending_caption.lower()) or bool(
                    last_table_id
                    and table_metas.get(last_table_id, {}).get("headers") == headers
                    and last_block_was_table
                )
                if is_cont and last_table_id:
                    t_id = last_table_id
                    table_metas[t_id]["is_continuation"] = True
                    row_start = int(table_metas[t_id]["row_count"])
                else:
                    table_counter += 1
                    t_id = f"tbl-{table_counter}"
                    row_start = 0
                    table_metas[t_id] = {
                        "table_id": t_id,
                        "caption": pending_caption,
                        "headers": headers,
                        "row_headers": [],
                        "footnotes": [],
                        "page": None,
                        "page_end": None,
                        "is_continuation": False,
                        "uncertain": any(not h for h in headers),
                        "uncertainty_reason": "Blank table column header(s) detected." if any(not h for h in headers) else None,
                        "section_id": current_section.section_id if current_section else None,
                        "section_number": current_section.number if current_section else None,
                        "section_title": current_section.title if current_section else None,
                        "row_count": 0,
                    }
                pending_caption = None

                prev_col0 = ""
                for r_offset, row_obj in enumerate(table.rows[data_start_idx:], start=1):
                    row = [re.sub(r"\s+", " ", cell.text).strip() for cell in row_obj.cells]
                    if not any(row):
                        continue
                    if row and row[0] == "" and prev_col0:
                        row[0] = prev_col0
                    elif row and row[0]:
                        prev_col0 = row[0]
                    merged_flags: List[bool] = []
                    seen_row_tcs: set[Any] = set()
                    for cell_obj in row_obj.cells:
                        tc = cell_obj._tc
                        tc_pr = tc.tcPr
                        has_merge_xml = False
                        if tc_pr is not None:
                            for child_el in tc_pr:
                                tag_local = child_el.tag.split("}")[-1]
                                if tag_local in ("vMerge", "gridSpan"):
                                    if tag_local == "vMerge":
                                        has_merge_xml = True
                                    else:
                                        val_attr = next((v for k, v in child_el.attrib.items() if k.endswith("val")), "1")
                                        if str(val_attr) != "1":
                                            has_merge_xml = True
                        is_m = (tc in seen_tcs) or (tc in seen_row_tcs) or has_merge_xml
                        merged_flags.append(is_m)
                        seen_tcs.add(tc)
                        seen_row_tcs.add(tc)
                    r_idx = row_start + r_offset
                    row_text, cells, row_uncertain = _build_table_row_payload(
                        headers, row, r_idx, merged_flags=merged_flags
                    )
                    if row_uncertain:
                        table_metas[t_id]["uncertain"] = True
                        if any(merged_flags):
                            table_metas[t_id]["uncertainty_reason"] = "Merged table cells detected; verify cell alignment."
                    if row and row[0]:
                        table_metas[t_id]["row_headers"].append(row[0])
                    table_metas[t_id]["row_count"] = r_idx
                    order_idx += 1
                    blocks.append(
                        DocumentBlock(
                            block_id=f"blk-{order_idx}",
                            block_type=BlockType.TABLE_ROW,
                            text=row_text,
                            section_id=current_section.section_id if current_section else None,
                            section_number=current_section.number if current_section else None,
                            section_title=current_section.title if current_section else None,
                            section_hierarchy=_section_hierarchy(section_stack),
                            order_index=order_idx,
                            table_id=t_id,
                            row_index=r_idx,
                            column_headers=headers,
                            cells=cells,
                            table_data=[headers, row],
                        )
                    )
                    last_table_id = t_id
                    last_block_was_table = True

        return ParsedDocument(
            document_name=filename,
            file_type="docx",
            title=title,
            sections=sections,
            blocks=blocks,
            captions=captions,
            footnotes=footnotes,
            metadata={"tables": list(table_metas.values())},
        )

    # ------------------------------------------------------------------
    # TXT & Markdown Parsing
    # ------------------------------------------------------------------
    def _parse_text_or_md(self, path: Path, file_type: str) -> ParsedDocument:
        text = path.read_text(encoding="utf-8", errors="replace")
        return self._parse_text_content(text, path.name, file_type)

    def _parse_text_content(self, text: str, filename: str, file_type: str) -> ParsedDocument:
        sections: List[DocumentSection] = []
        blocks: List[DocumentBlock] = []
        captions: List[str] = []
        footnotes: List[str] = []
        table_metas: Dict[str, Dict[str, Any]] = {}
        section_stack: List[DocumentSection] = []
        list_stack: List[Tuple[int, str]] = []
        current_section: Optional[DocumentSection] = None
        order_idx = 0
        sec_counter = 0
        table_counter = 0

        lines = _restore_headings(text).splitlines()
        char_offset = 0
        table_headers: Optional[List[str]] = None
        active_table_id: Optional[str] = None
        last_table_id: Optional[str] = None
        pending_caption: Optional[str] = None
        last_block_was_table = False
        para_buf: List[str] = []
        para_start: Optional[int] = None

        def flush_para(end_offset: int) -> None:
            nonlocal order_idx, para_buf, para_start
            if not para_buf:
                return
            joined = " ".join(para_buf).strip()
            order_idx += 1
            list_stack.clear()
            blocks.append(
                DocumentBlock(
                    block_id=f"blk-{order_idx}",
                    block_type=BlockType.PARAGRAPH,
                    text=joined,
                    section_id=current_section.section_id if current_section else None,
                    section_number=current_section.number if current_section else None,
                    section_title=current_section.title if current_section else None,
                    section_hierarchy=_section_hierarchy(section_stack),
                    order_index=order_idx,
                    char_start=para_start,
                    char_end=end_offset,
                )
            )
            para_buf = []
            para_start = None

        for line in lines:
            raw_len = len(line) + 1
            s = line.strip()
            if not s:
                flush_para(char_offset)
                table_headers = None
                active_table_id = None
                char_offset += raw_len
                continue

            # Markdown table row
            if s.startswith("|") and s.endswith("|"):
                flush_para(char_offset)
                cells_raw = [c.strip() for c in s.strip("|").split("|")]
                if all(re.match(r"^:?-+:?$", c) for c in cells_raw if c):
                    char_offset += raw_len
                    continue
                if table_headers is None:
                    table_headers = cells_raw
                    is_cont = bool(pending_caption and "cont" in pending_caption.lower())
                    if is_cont and last_table_id and table_metas.get(last_table_id, {}).get("headers") == table_headers:
                        active_table_id = last_table_id
                        table_metas[active_table_id]["is_continuation"] = True
                    else:
                        table_counter += 1
                        active_table_id = f"tbl-{table_counter}"
                        table_metas[active_table_id] = {
                            "table_id": active_table_id,
                            "caption": pending_caption,
                            "headers": table_headers,
                            "row_headers": [],
                            "footnotes": [],
                            "page": None,
                            "page_end": None,
                            "is_continuation": is_cont,
                            "uncertain": any(not h for h in table_headers),
                            "uncertainty_reason": "Blank table column header(s) detected." if any(not h for h in table_headers) else None,
                            "section_id": current_section.section_id if current_section else None,
                            "section_number": current_section.number if current_section else None,
                            "section_title": current_section.title if current_section else None,
                            "row_count": 0,
                        }
                    pending_caption = None
                else:
                    t_id = active_table_id or f"tbl-{table_counter or 1}"
                    r_idx = int(table_metas[t_id]["row_count"]) + 1
                    row_text, cells, row_uncertain = _build_table_row_payload(table_headers, cells_raw, r_idx)
                    if row_uncertain:
                        table_metas[t_id]["uncertain"] = True
                        table_metas[t_id]["uncertainty_reason"] = (
                            table_metas[t_id].get("uncertainty_reason")
                            or "Irregular table row cell count or blank header."
                        )
                    if cells_raw and cells_raw[0]:
                        table_metas[t_id]["row_headers"].append(cells_raw[0])
                    table_metas[t_id]["row_count"] = r_idx
                    order_idx += 1
                    blocks.append(
                        DocumentBlock(
                            block_id=f"blk-{order_idx}",
                            block_type=BlockType.TABLE_ROW,
                            text=row_text,
                            section_id=current_section.section_id if current_section else None,
                            section_number=current_section.number if current_section else None,
                            section_title=current_section.title if current_section else None,
                            section_hierarchy=_section_hierarchy(section_stack),
                            order_index=order_idx,
                            char_start=char_offset,
                            char_end=char_offset + len(line),
                            table_id=t_id,
                            row_index=r_idx,
                            column_headers=table_headers,
                            cells=cells,
                            table_data=[table_headers, cells_raw],
                        )
                    )
                    last_table_id = t_id
                    last_block_was_table = True
                char_offset += raw_len
                continue
            else:
                table_headers = None
                active_table_id = None

            if CAPTION_RE.match(s):
                flush_para(char_offset)
                order_idx += 1
                captions.append(s)
                pending_caption = s
                last_block_was_table = False
                blocks.append(
                    DocumentBlock(
                        block_id=f"blk-{order_idx}",
                        block_type=BlockType.CAPTION,
                        text=s,
                        section_id=current_section.section_id if current_section else None,
                        section_number=current_section.number if current_section else None,
                        section_title=current_section.title if current_section else None,
                        section_hierarchy=_section_hierarchy(section_stack),
                        order_index=order_idx,
                        char_start=char_offset,
                        char_end=char_offset + len(line),
                    )
                )
                char_offset += raw_len
                continue

            if FOOTNOTE_RE.match(s):
                flush_para(char_offset)
                order_idx += 1
                footnotes.append(s)
                if last_block_was_table and last_table_id and last_table_id in table_metas:
                    table_metas[last_table_id]["footnotes"].append(s)
                blocks.append(
                    DocumentBlock(
                        block_id=f"blk-{order_idx}",
                        block_type=BlockType.FOOTNOTE,
                        text=s,
                        section_id=current_section.section_id if current_section else None,
                        section_number=current_section.number if current_section else None,
                        section_title=current_section.title if current_section else None,
                        section_hierarchy=_section_hierarchy(section_stack),
                        order_index=order_idx,
                        char_start=char_offset,
                        char_end=char_offset + len(line),
                        table_id=last_table_id if last_block_was_table else None,
                    )
                )
                char_offset += raw_len
                continue

            md_m = MD_HEADING_RE.match(s)
            is_heading = (bool(md_m) and not MODAL_GUARD_RE.search(s)) or _is_likely_heading_line(s)

            if is_heading and not md_m and sec_counter == 0 and s.isupper() and not HEADING_NUMBER_RE.match(s) and any(
                HEADING_NUMBER_RE.match(l.strip()) for l in lines[:60]
            ):
                # document title: keep as a paragraph, do not consume section number 1
                para_buf.append(s) if False else None
                flush_para(char_offset)
                order_idx += 1
                blocks.append(DocumentBlock(block_id=f"blk-{order_idx}", block_type=BlockType.PARAGRAPH, text=s,
                                            order_index=order_idx, char_start=char_offset, char_end=char_offset + len(line)))
                char_offset += raw_len
                continue
            if is_heading:
                flush_para(char_offset)
                order_idx += 1
                last_block_was_table = False
                sec_counter += 1
                if md_m:
                    level = len(md_m.group(1))
                    heading_body = md_m.group(2).strip()
                    num, stitle = _extract_heading_info(heading_body)
                else:
                    num, stitle = _extract_heading_info(s)
                    level = len(num.split(".")) if num else 1

                while section_stack and section_stack[-1].level >= level:
                    section_stack.pop()
                parent_id = section_stack[-1].section_id if section_stack else None

                sec = DocumentSection(
                    section_id=f"sec-{sec_counter}",
                    title=stitle,
                    number=num or str(sec_counter),
                    level=level,
                    parent_id=parent_id,
                )
                sections.append(sec)
                section_stack.append(sec)
                current_section = sec
                list_stack.clear()
                blocks.append(
                    DocumentBlock(
                        block_id=f"blk-{order_idx}",
                        block_type=BlockType.HEADING,
                        text=s,
                        section_id=sec.section_id,
                        section_number=sec.number,
                        section_title=sec.title,
                        section_hierarchy=_section_hierarchy(section_stack),
                        order_index=order_idx,
                        char_start=char_offset,
                        char_end=char_offset + len(line),
                    )
                )
            else:
                last_block_was_table = False
                is_list = bool(LIST_ITEM_RE.match(s))
                if not is_list:
                    # a numbered clause ("3.2 The outcome ...") always opens its own block so clause ids survive
                    if CLAUSE_START_RE.match(s):
                        flush_para(char_offset)
                    if para_start is None:
                        para_start = char_offset
                    para_buf.append(s)
                    char_offset += raw_len
                    continue
                flush_para(char_offset)
                order_idx += 1
                btype = BlockType.LIST_ITEM
                list_lvl = None
                parent_blk_id = None
                if is_list:
                    leading_ws = len(line) - len(line.lstrip(" \t"))
                    list_lvl = leading_ws // 2
                    while list_stack and list_stack[-1][0] >= list_lvl:
                        list_stack.pop()
                    parent_blk_id = list_stack[-1][1] if list_stack else None
                    list_stack.append((list_lvl, f"blk-{order_idx}"))
                else:
                    list_stack.clear()
                blocks.append(
                    DocumentBlock(
                        block_id=f"blk-{order_idx}",
                        block_type=btype,
                        text=s,
                        section_id=current_section.section_id if current_section else None,
                        section_number=current_section.number if current_section else None,
                        section_title=current_section.title if current_section else None,
                        section_hierarchy=_section_hierarchy(section_stack),
                        order_index=order_idx,
                        char_start=char_offset,
                        char_end=char_offset + len(line),
                        parent_block_id=parent_blk_id,
                        list_level=list_lvl,
                    )
                )

            char_offset += raw_len

        flush_para(char_offset)
        return ParsedDocument(
            document_name=filename,
            file_type=file_type,
            title=Path(filename).stem,
            sections=sections,
            blocks=blocks,
            captions=captions,
            footnotes=footnotes,
            metadata={"tables": list(table_metas.values())},
        )
