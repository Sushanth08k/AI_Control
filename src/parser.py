from __future__ import annotations

import io
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import docx
import pymupdf

from .models import BlockType, DocumentBlock, DocumentSection, ParsedDocument

HEADING_NUMBER_RE = re.compile(
    r"^(?:(?:Section|Article|Clause|Control)\s+)?(\d+(?:\.\d+)*)\s*[:.\-–]?\s+(.+)$",
    re.IGNORECASE,
)
MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
LIST_ITEM_RE = re.compile(r"^(?:[-*•]|\d+[.)]|\([a-zA-Z0-9]+\)|[a-zA-Z][.)])\s+(.+)$")


def _extract_heading_info(text: str) -> Tuple[Optional[str], str]:
    m = HEADING_NUMBER_RE.match(text.strip())
    if m:
        return m.group(1), m.group(2).strip()
    return None, text.strip()


def _is_likely_heading_line(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 120:
        return False
    if HEADING_NUMBER_RE.match(s) and not s.endswith("."):
        return True
    if s.isupper() and len(s.split()) <= 10:
        return True
    return False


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

        meta = doc.metadata or {}
        title = meta.get("title") or Path(filename).stem

        current_section: Optional[DocumentSection] = None
        section_stack: List[DocumentSection] = []
        order_idx = 0
        sec_counter = 0

        for page_idx in range(len(doc)):
            page_num = page_idx + 1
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
                            sec = DocumentSection(
                                section_id=f"sec-{sec_counter}",
                                title=stitle,
                                number=num or str(sec_counter),
                                level=level,
                                page_start=page_num,
                                page_end=page_num,
                            )
                            sections.append(sec)
                            current_section = sec
                            blocks.append(
                                DocumentBlock(
                                    block_id=f"blk-{order_idx}",
                                    block_type=BlockType.HEADING,
                                    text=line_s,
                                    section_id=sec.section_id,
                                    section_number=sec.number,
                                    section_title=sec.title,
                                    page=page_num,
                                    order_index=order_idx,
                                )
                            )
                        else:
                            blocks.append(
                                DocumentBlock(
                                    block_id=f"blk-{order_idx}",
                                    block_type=BlockType.PARAGRAPH,
                                    text=line_s,
                                    section_id=current_section.section_id if current_section else None,
                                    section_number=current_section.number if current_section else None,
                                    section_title=current_section.title if current_section else None,
                                    page=page_num,
                                    order_index=order_idx,
                                )
                            )
                    continue

            # Extract tables on page if supported
            try:
                tables = page.find_tables()
                for tbl in tables:
                    extracted = tbl.extract()
                    if extracted and len(extracted) >= 2:
                        headers = [str(c or "").strip() for c in extracted[0]]
                        for r_idx, row in enumerate(extracted[1:], start=1):
                            row_cells = [str(c or "").strip() for c in row]
                            if not any(row_cells):
                                continue
                            row_text = "; ".join(
                                f"{headers[i]}: {row_cells[i]}" if i < len(headers) and headers[i] else row_cells[i]
                                for i in range(len(row_cells))
                                if row_cells[i]
                            )
                            order_idx += 1
                            blocks.append(
                                DocumentBlock(
                                    block_id=f"blk-{order_idx}",
                                    block_type=BlockType.TABLE_ROW,
                                    text=row_text,
                                    section_id=current_section.section_id if current_section else None,
                                    section_number=current_section.number if current_section else None,
                                    section_title=current_section.title if current_section else None,
                                    page=page_num,
                                    order_index=order_idx,
                                    table_data=[headers, row_cells],
                                )
                            )
            except Exception:
                pass

            # Extract text blocks with font info to detect headings
            page_dict = page.get_text("dict")
            for b in page_dict.get("blocks", []):
                if b.get("type") != 0:
                    continue
                lines_text = []
                max_font_size = 0.0
                is_bold = False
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

                is_heading = False
                if len(block_text) < 120 and (
                    (is_bold and max_font_size >= 11.5 and not block_text.endswith("."))
                    or _is_likely_heading_line(block_text)
                ):
                    is_heading = True

                order_idx += 1
                if is_heading:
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
                    blocks.append(
                        DocumentBlock(
                            block_id=f"blk-{order_idx}",
                            block_type=BlockType.HEADING,
                            text=block_text,
                            section_id=sec.section_id,
                            section_number=sec.number,
                            section_title=sec.title,
                            page=page_num,
                            order_index=order_idx,
                        )
                    )
                else:
                    if current_section:
                        current_section.page_end = page_num
                    btype = BlockType.LIST_ITEM if LIST_ITEM_RE.match(block_text) else BlockType.PARAGRAPH
                    blocks.append(
                        DocumentBlock(
                            block_id=f"blk-{order_idx}",
                            block_type=btype,
                            text=block_text,
                            section_id=current_section.section_id if current_section else None,
                            section_number=current_section.number if current_section else None,
                            section_title=current_section.title if current_section else None,
                            page=page_num,
                            order_index=order_idx,
                        )
                    )

        return ParsedDocument(
            document_name=filename,
            file_type="pdf",
            title=title,
            num_pages=len(doc),
            sections=sections,
            blocks=blocks,
            warnings=warnings,
            metadata=meta,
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
        section_stack: List[DocumentSection] = []
        current_section: Optional[DocumentSection] = None
        order_idx = 0
        sec_counter = 0

        # Iterate body elements in reading order (paragraphs & tables)
        from docx.document import Document as DocxDoc
        from docx.oxml.table import CT_Tbl
        from docx.oxml.text.paragraph import CT_P
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        for child in doc.element.body.iterchildren():
            if isinstance(child, CT_P):
                para = Paragraph(child, doc)
                text = para.text.strip()
                if not text:
                    continue
                style_name = (para.style.name or "").lower() if para.style else ""
                is_heading = style_name.startswith("heading") or _is_likely_heading_line(text)
                order_idx += 1

                if is_heading:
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
                    blocks.append(
                        DocumentBlock(
                            block_id=f"blk-{order_idx}",
                            block_type=BlockType.HEADING,
                            text=text,
                            section_id=sec.section_id,
                            section_number=sec.number,
                            section_title=sec.title,
                            order_index=order_idx,
                        )
                    )
                else:
                    btype = (
                        BlockType.LIST_ITEM
                        if ("list" in style_name or LIST_ITEM_RE.match(text))
                        else BlockType.PARAGRAPH
                    )
                    blocks.append(
                        DocumentBlock(
                            block_id=f"blk-{order_idx}",
                            block_type=btype,
                            text=text,
                            section_id=current_section.section_id if current_section else None,
                            section_number=current_section.number if current_section else None,
                            section_title=current_section.title if current_section else None,
                            order_index=order_idx,
                        )
                    )
            elif isinstance(child, CT_Tbl):
                table = Table(child, doc)
                rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
                if not rows:
                    continue
                headers = rows[0]
                for row in rows[1:]:
                    if not any(row):
                        continue
                    row_text = "; ".join(
                        f"{headers[i]}: {row[i]}" if i < len(headers) and headers[i] else row[i]
                        for i in range(len(row))
                        if row[i]
                    )
                    order_idx += 1
                    blocks.append(
                        DocumentBlock(
                            block_id=f"blk-{order_idx}",
                            block_type=BlockType.TABLE_ROW,
                            text=row_text,
                            section_id=current_section.section_id if current_section else None,
                            section_number=current_section.number if current_section else None,
                            section_title=current_section.title if current_section else None,
                            order_index=order_idx,
                            table_data=[headers, row],
                        )
                    )

        return ParsedDocument(
            document_name=filename,
            file_type="docx",
            title=Path(filename).stem,
            sections=sections,
            blocks=blocks,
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
        section_stack: List[DocumentSection] = []
        current_section: Optional[DocumentSection] = None
        order_idx = 0
        sec_counter = 0

        lines = text.splitlines()
        char_offset = 0
        table_headers: Optional[List[str]] = None

        for line in lines:
            raw_len = len(line) + 1
            s = line.strip()
            if not s:
                table_headers = None
                char_offset += raw_len
                continue

            # Markdown table row
            if s.startswith("|") and s.endswith("|"):
                cells = [c.strip() for c in s.strip("|").split("|")]
                if all(re.match(r"^:?-+:?$", c) for c in cells if c):
                    char_offset += raw_len
                    continue
                if table_headers is None:
                    table_headers = cells
                else:
                    row_text = "; ".join(
                        f"{table_headers[i]}: {cells[i]}"
                        if i < len(table_headers) and table_headers[i]
                        else cells[i]
                        for i in range(len(cells))
                        if cells[i]
                    )
                    order_idx += 1
                    blocks.append(
                        DocumentBlock(
                            block_id=f"blk-{order_idx}",
                            block_type=BlockType.TABLE_ROW,
                            text=row_text,
                            section_id=current_section.section_id if current_section else None,
                            section_number=current_section.number if current_section else None,
                            section_title=current_section.title if current_section else None,
                            order_index=order_idx,
                            char_start=char_offset,
                            char_end=char_offset + len(line),
                            table_data=[table_headers, cells],
                        )
                    )
                char_offset += raw_len
                continue
            else:
                table_headers = None

            md_m = MD_HEADING_RE.match(s)
            is_heading = bool(md_m) or _is_likely_heading_line(s)

            order_idx += 1
            if is_heading:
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
                blocks.append(
                    DocumentBlock(
                        block_id=f"blk-{order_idx}",
                        block_type=BlockType.HEADING,
                        text=s,
                        section_id=sec.section_id,
                        section_number=sec.number,
                        section_title=sec.title,
                        order_index=order_idx,
                        char_start=char_offset,
                        char_end=char_offset + len(line),
                    )
                )
            else:
                btype = BlockType.LIST_ITEM if LIST_ITEM_RE.match(s) else BlockType.PARAGRAPH
                blocks.append(
                    DocumentBlock(
                        block_id=f"blk-{order_idx}",
                        block_type=btype,
                        text=s,
                        section_id=current_section.section_id if current_section else None,
                        section_number=current_section.number if current_section else None,
                        section_title=current_section.title if current_section else None,
                        order_index=order_idx,
                        char_start=char_offset,
                        char_end=char_offset + len(line),
                    )
                )

            char_offset += raw_len

        return ParsedDocument(
            document_name=filename,
            file_type=file_type,
            title=Path(filename).stem,
            sections=sections,
            blocks=blocks,
        )
