"""Structure-aware parser and chunker for Markdown, HTML, and PDF documents.

Key properties:
- Extracts heading hierarchies and prepends heading paths before embedding.
- Preserves small tables as single Markdown chunks; splits large tables by row groups
  with the header row repeated on every chunk.
- Never crosses a heading boundary when packing prose chunks.
- Computes SHA-256 content hashes so unchanged documents can be skipped on re-ingestion.
- Also supports a fixed-size baseline chunker for ablation comparison.
"""

from __future__ import annotations

import hashlib
import re
from html.parser import HTMLParser
from pathlib import Path

from app.retrieval.types import Chunk

_WORD_RE = re.compile(r"\S+")


def estimate_tokens(text: str) -> int:
    """Fast deterministic token approximation (~1.3 tokens per whitespace word)."""
    words = len(_WORD_RE.findall(text))
    return max(1, int(round(words * 1.3))) if words else 0


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "doc"


class _SimpleHTMLToMarkdown(HTMLParser):
    """Zero-dependency HTML to structured Markdown converter preserving headings and tables."""

    def __init__(self) -> None:
        super().__init__()
        self.meta: dict[str, str] = {}
        self.title: str = ""
        self._in_title = False
        self._in_tag: str | None = None
        self._buffer: list[str] = []
        self._lines: list[str] = []
        self._in_table = False
        self._current_row: list[str] = []
        self._table_rows: list[list[str]] = []
        self._in_cell = False
        self._cell_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        t = tag.lower()
        if t == "meta" and "name" in attr_map and "content" in attr_map:
            self.meta[attr_map["name"].lower()] = attr_map["content"]
        elif t == "title":
            self._in_title = True
        elif t in {"h1", "h2", "h3", "h4", "p", "li"}:
            self._in_tag = t
            self._buffer = []
        elif t == "table":
            self._in_table = True
            self._table_rows = []
        elif t == "tr" and self._in_table:
            self._current_row = []
        elif t in {"th", "td"} and self._in_table:
            self._in_cell = True
            self._cell_buf = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = False
        elif t in {"h1", "h2", "h3", "h4"} and self._in_tag == t:
            text = " ".join("".join(self._buffer).split())
            if text:
                level = int(t[1])
                self._lines.append(f"{'#' * level} {text}")
            self._in_tag = None
        elif t == "p" and self._in_tag == "p":
            text = " ".join("".join(self._buffer).split())
            if text:
                self._lines.append(text)
            self._in_tag = None
        elif t == "li" and self._in_tag == "li":
            text = " ".join("".join(self._buffer).split())
            if text:
                self._lines.append(f"- {text}")
            self._in_tag = None
        elif t in {"th", "td"} and self._in_cell:
            cell = " ".join("".join(self._cell_buf).split())
            self._current_row.append(cell)
            self._in_cell = False
        elif t == "tr" and self._in_table and self._current_row:
            self._table_rows.append(self._current_row)
            self._current_row = []
        elif t == "table" and self._in_table:
            self._flush_table()
            self._in_table = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif self._in_cell:
            self._cell_buf.append(data)
        elif self._in_tag:
            self._buffer.append(data)

    def _flush_table(self) -> None:
        if not self._table_rows:
            return
        header = self._table_rows[0]
        self._lines.append("| " + " | ".join(header) + " |")
        self._lines.append("| " + " | ".join(["---"] * len(header)) + " |")
        for row in self._table_rows[1:]:
            self._lines.append("| " + " | ".join(row) + " |")
        self._lines.append("")

    def get_markdown(self) -> str:
        return "\n\n".join(line for line in self._lines if line.strip())


def parse_file_to_markdown(path: Path) -> tuple[str, dict[str, str]]:
    """Load Markdown, HTML, or PDF (if PyMuPDF installed) into structured Markdown + metadata."""
    suffix = path.suffix.lower()
    if suffix in {".md", ".markdown", ".txt"}:
        raw = path.read_text(encoding="utf-8")
        meta = _extract_md_metadata(raw, path)
        return raw, meta
    if suffix in {".html", ".htm"}:
        raw_html = path.read_text(encoding="utf-8")
        parser = _SimpleHTMLToMarkdown()
        parser.feed(raw_html)
        md = parser.get_markdown()
        meta = {
            "title": parser.title.strip() or path.stem.replace("_", " ").title(),
            "version": parser.meta.get("version", "v1.0"),
            "date": parser.meta.get("date", ""),
            "source_url": parser.meta.get("source", f"https://docs.citerag.local/{path.stem}"),
            "doc_format": "html",
        }
        return md, meta
    if suffix == ".pdf":
        try:
            import fitz  # PyMuPDF
        except ImportError as exc:
            raise RuntimeError(
                f"PyMuPDF is required to parse PDF files ({path.name}). Install with: pip install pymupdf"
            ) from exc
        doc = fitz.open(str(path))
        pages: list[str] = []
        for idx, page in enumerate(doc, start=1):
            pages.append(f"## Page {idx}\n\n{page.get_text('text')}")
        meta = {
            "title": doc.metadata.get("title") or path.stem.replace("_", " ").title(),
            "version": "v1.0",
            "date": "",
            "source_url": f"file://{path.name}",
            "doc_format": "pdf",
        }
        return "\n\n".join(pages), meta
    raise ValueError(f"Unsupported document format: {path.suffix}")


def _extract_md_metadata(raw: str, path: Path) -> dict[str, str]:
    title = path.stem.replace("_", " ").title()
    version = "v1.0"
    date = ""
    source_url = f"https://docs.citerag.local/{path.stem}"
    for line in raw.splitlines()[:20]:
        s = line.strip()
        if s.startswith("# ") and title == path.stem.replace("_", " ").title():
            title = s[2:].strip()
        elif s.lower().startswith("version:"):
            version = s.split(":", 1)[1].strip()
        elif s.lower().startswith("date:"):
            date = s.split(":", 1)[1].strip()
        elif s.lower().startswith("source:"):
            source_url = s.split(":", 1)[1].strip()
    return {
        "title": title,
        "version": version,
        "date": date,
        "source_url": source_url,
        "doc_format": "md",
    }


def _split_blocks(markdown_text: str) -> list[tuple[str, str]]:
    """Split markdown into (kind, content) tuples: heading | table | prose."""
    blocks: list[tuple[str, str]] = []
    lines = markdown_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue
        if re.match(r"^#{1,6}\s+", line):
            blocks.append(("heading", line))
            i += 1
            continue
        if line.lstrip().startswith("|") and "|" in line[1:]:
            tbl_lines = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                tbl_lines.append(lines[i].rstrip())
                i += 1
            blocks.append(("table", "\n".join(tbl_lines)))
            continue
        prose_lines = []
        while i < len(lines):
            cur = lines[i].rstrip()
            if not cur.strip():
                i += 1
                break
            if re.match(r"^#{1,6}\s+", cur) or (cur.lstrip().startswith("|") and "|" in cur[1:]):
                break
            prose_lines.append(cur)
            i += 1
        if prose_lines:
            blocks.append(("prose", "\n".join(prose_lines)))
    return blocks


def chunk_table(table_md: str, max_tokens: int) -> list[str]:
    """Keep small tables intact; split large tables by row groups repeating header."""
    if estimate_tokens(table_md) <= max_tokens:
        return [table_md]
    lines = [ln for ln in table_md.splitlines() if ln.strip()]
    if len(lines) <= 2:
        return [table_md]
    header = lines[:2]
    data_rows = lines[2:]
    chunks: list[str] = []
    group: list[str] = []
    header_tokens = estimate_tokens("\n".join(header))
    cur_tokens = header_tokens
    for row in data_rows:
        rt = estimate_tokens(row)
        if group and cur_tokens + rt > max_tokens:
            chunks.append("\n".join(header + group))
            group = [row]
            cur_tokens = header_tokens + rt
        else:
            group.append(row)
            cur_tokens += rt
    if group:
        chunks.append("\n".join(header + group))
    return chunks


def chunk_document_structure_aware(
    markdown_text: str,
    doc_id: str,
    title: str,
    version: str = "v1.0",
    date: str = "",
    source_url: str = "",
    doc_format: str = "md",
    target_tokens: int = 380,
    overlap_ratio: float = 0.12,
) -> list[Chunk]:
    """Produce structure-aware chunks that respect heading boundaries and table integrity."""
    blocks = _split_blocks(markdown_text)
    heading_stack: list[tuple[int, str]] = []
    sections: list[tuple[str, list[tuple[str, str]]]] = []
    current_path = title
    current_items: list[tuple[str, str]] = []

    for kind, content in blocks:
        if kind == "heading":
            if current_items:
                sections.append((current_path, current_items))
                current_items = []
            match = re.match(r"^(#{1,6})\s+(.*)$", content)
            level = len(match.group(1)) if match else 1
            text = match.group(2).strip() if match else content.strip()
            heading_stack = [(lv, h) for lv, h in heading_stack if lv < level]
            heading_stack.append((level, text))
            current_path = " > ".join(h for _, h in heading_stack)
        else:
            current_items.append((kind, content))

    if current_items:
        sections.append((current_path, current_items))

    raw_chunks: list[Chunk] = []
    overlap_words = max(8, int(round(target_tokens * overlap_ratio / 1.3)))
    page_counter = 1
    chunk_idx = 0

    for heading_path, items in sections:
        prose_buffer: list[str] = []
        prose_tokens = 0

        def flush_prose(hp: str = heading_path, page_num: int = page_counter) -> None:
            nonlocal chunk_idx, prose_buffer, prose_tokens
            if not prose_buffer:
                return
            body = "\n\n".join(prose_buffer).strip()
            if not body:
                prose_buffer = []
                prose_tokens = 0
                return
            embedded = f"[{title} | {version}] {hp}\n{body}"
            cid = f"{doc_id}::c{chunk_idx:03d}"
            raw_chunks.append(
                Chunk(
                    id=cid,
                    doc_id=doc_id,
                    title=title,
                    heading_path=hp,
                    text=body,
                    embedded_text=embedded,
                    page=page_num,
                    source_url=source_url,
                    version=version,
                    date=date,
                    doc_format=doc_format,
                    chunk_type="prose",
                    token_count=estimate_tokens(body),
                    content_hash=sha256_text(embedded),
                )
            )
            chunk_idx += 1
            prose_buffer = []
            prose_tokens = 0

        for kind, content in items:
            # Skip bare metadata lines right under H1
            if kind == "prose" and all(
                re.match(r"^(version|date|source|status):", ln.strip(), re.I)
                for ln in content.splitlines()
                if ln.strip()
            ):
                continue

            if kind == "table":
                flush_prose()
                for tbl_part in chunk_table(content, max_tokens=max(target_tokens, 420)):
                    embedded = f"[{title} | {version}] {heading_path} (Table)\n{tbl_part}"
                    cid = f"{doc_id}::c{chunk_idx:03d}"
                    raw_chunks.append(
                        Chunk(
                            id=cid,
                            doc_id=doc_id,
                            title=title,
                            heading_path=heading_path,
                            text=tbl_part,
                            embedded_text=embedded,
                            page=page_counter,
                            source_url=source_url,
                            version=version,
                            date=date,
                            doc_format=doc_format,
                            chunk_type="table",
                            token_count=estimate_tokens(tbl_part),
                            content_hash=sha256_text(embedded),
                        )
                    )
                    chunk_idx += 1
            else:
                ct = estimate_tokens(content)
                if prose_buffer and prose_tokens + ct > target_tokens:
                    prev_text = "\n\n".join(prose_buffer)
                    flush_prose()
                    # Carry small trailing overlap inside the same heading section
                    tail = prev_text.split()[-overlap_words:]
                    if tail and len(tail) >= 8:
                        prose_buffer = [" ".join(tail)]
                        prose_tokens = estimate_tokens(prose_buffer[0])
                prose_buffer.append(content)
                prose_tokens += ct

        flush_prose()
        if chunk_idx % 4 == 0:
            page_counter += 1

    # Link sibling neighbours for optional context expansion & UI source viewer
    for idx, ch in enumerate(raw_chunks):
        if idx > 0:
            ch.prev_chunk_id = raw_chunks[idx - 1].id
        if idx < len(raw_chunks) - 1:
            ch.next_chunk_id = raw_chunks[idx + 1].id

    return raw_chunks


def chunk_document_fixed(
    text: str,
    doc_id: str,
    title: str,
    char_size: int = 1000,
    char_overlap: int = 100,
    version: str = "v1.0",
) -> list[Chunk]:
    """Fixed-size baseline chunker used solely for ablation comparison against structure-aware."""
    chunks: list[Chunk] = []
    step = max(1, char_size - char_overlap)
    idx = 0
    for start in range(0, len(text), step):
        piece = text[start : start + char_size].strip()
        if not piece:
            continue
        cid = f"{doc_id}::fixed{idx:03d}"
        chunks.append(
            Chunk(
                id=cid,
                doc_id=doc_id,
                title=title,
                heading_path=title,
                text=piece,
                embedded_text=piece,
                page=1 + (idx // 3),
                version=version,
                chunk_type="prose",
                token_count=estimate_tokens(piece),
                content_hash=sha256_text(piece),
            )
        )
        idx += 1
        if start + char_size >= len(text):
            break
    return chunks


def doc_id_from_path(path: Path) -> str:
    stem = path.stem.lower()
    mapping = {
        "citerag_platform_v1": "citerag-spec-v1",
        "citerag_platform_v2": "citerag-spec-v2",
        "fastapi_production_guide": "fastapi-ops",
        "hybrid_retrieval_handbook": "retrieval-handbook",
        "evaluation_ragas_guide": "eval-methodology",
        "security_and_cicd_policy": "security-cicd",
        "deployment_freetier_guide": "deployment-freetier",
    }
    return mapping.get(stem, _slugify(stem))
