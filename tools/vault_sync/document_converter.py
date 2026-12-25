from __future__ import annotations

import contextlib
import csv
import datetime
import email
import email.policy
import html
import importlib.util
import io
import json
import mailbox
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

from tools.vault_sync.markdown import normalize_markdown
from tools.vault_sync.ocr import DEFAULT_OCR_LANGUAGES, AppleVisionOcr, TesseractOcr, select_ocr_engine

PANDOC_EXTENSIONS = {
    ".docx",
    ".epub",
    ".html",
    ".htm",
    ".ipynb",
    ".odt",
    ".org",
    ".pptx",
    ".rst",
    ".rtf",
    ".tex",
    ".xlsx",
}
TEXT_EXTENSIONS = {
    ".log",
    ".markdown",
    ".md",
    ".mdx",
    ".sql",
    ".text",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}


class ConversionError(RuntimeError):
    pass


@dataclass(frozen=True)
class ConversionOptions:
    """Opt-in conversion behavior, configured per document source."""

    pdf_visuals: bool = False
    ocr_languages: tuple[str, ...] = DEFAULT_OCR_LANGUAGES
    ocr_cache_dir: Path | None = None

    @property
    def fingerprint(self) -> str:
        """Identify the output-affecting options, so changing them reconverts sources."""
        return f"pdf-visuals:{'+'.join(self.ocr_languages)}" if self.pdf_visuals else ""


@dataclass
class ConversionResult:
    markdown: str
    converter: str
    source_type: str
    warnings: list[str] = field(default_factory=list)


def conversion_capabilities() -> dict[str, bool]:
    return {
        "pandoc": shutil.which("pandoc") is not None,
        "pdftotext": shutil.which("pdftotext") is not None,
        "pdf_pymupdf4llm": importlib.util.find_spec("pymupdf4llm") is not None,
        "pdf_python_fallback": importlib.util.find_spec("pypdf") is not None,
        "docx_python": importlib.util.find_spec("docx") is not None,
        "pptx_python": importlib.util.find_spec("pptx") is not None,
        "xlsx_python": importlib.util.find_spec("openpyxl") is not None,
        "email_native": True,
        "calendar_contacts_subtitles_native": True,
        "pdf_ocr": shutil.which("pdftoppm") is not None and shutil.which("tesseract") is not None,
        "pdf_visuals": importlib.util.find_spec("pypdfium2") is not None
        and importlib.util.find_spec("PIL") is not None,
        "ocr_apple_vision": AppleVisionOcr.available(),
        "ocr_tesseract": TesseractOcr.available(),
        "legacy_office": shutil.which("libreoffice") is not None or shutil.which("textutil") is not None,
    }


def convert_document(path: Path, options: ConversionOptions | None = None) -> ConversionResult:
    suffix = path.suffix.lower()
    if suffix in TEXT_EXTENSIONS:
        return ConversionResult(_read_text(path), "text", suffix.lstrip(".") or "text")
    if suffix == ".pdf":
        if options is not None and options.pdf_visuals:
            return _convert_pdf_with_visuals(path, options)
        return _convert_pdf(path)
    if suffix == ".csv" or suffix == ".tsv":
        return _convert_delimited(path, "\t" if suffix == ".tsv" else ",")
    if suffix == ".json":
        return _convert_json(path)
    if suffix == ".eml":
        return _convert_eml(path)
    if suffix == ".mbox":
        return _convert_mbox(path)
    if suffix == ".ics":
        return _convert_ics(path)
    if suffix == ".vcf":
        return _convert_vcf(path)
    if suffix in {".srt", ".vtt"}:
        return _convert_subtitles(path)
    if suffix == ".doc":
        return _convert_legacy_doc(path)
    if suffix == ".docx" and importlib.util.find_spec("docx") is not None:
        return _convert_docx(path)
    if suffix == ".pptx" and importlib.util.find_spec("pptx") is not None:
        return _convert_pptx(path)
    if suffix == ".xlsx" and importlib.util.find_spec("openpyxl") is not None:
        return _convert_xlsx(path)
    if suffix == ".ipynb":
        return _convert_notebook(path)
    if suffix in PANDOC_EXTENSIONS:
        return _convert_with_pandoc(path)
    raise ConversionError(f"unsupported document type: {suffix or '<none>'}")


def _read_text(path: Path) -> str:
    try:
        return normalize_markdown(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError:
        return normalize_markdown(path.read_text(encoding="utf-8", errors="replace"))


def _run(command: list[str], *, timeout: int = 180) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(command, capture_output=True, text=True, check=False, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ConversionError(f"converter failed: {command[0]}: {error}") from error


def _convert_with_pandoc(path: Path) -> ConversionResult:
    if shutil.which("pandoc") is None:
        if path.suffix.lower() in {".html", ".htm"}:
            return ConversionResult(_html_fallback(_read_text(path)), "html.parser", "html")
        raise ConversionError(f"pandoc is required to convert {path.suffix.lower()} files")
    result = _run(["pandoc", str(path), "--to=gfm", "--wrap=none"])
    if result.returncode != 0 or not result.stdout.strip():
        detail = result.stderr.strip() or "empty converter output"
        raise ConversionError(f"pandoc could not convert {path.name}: {detail}")
    return ConversionResult(normalize_markdown(result.stdout), "pandoc", path.suffix.lower().lstrip("."))


def _convert_legacy_doc(path: Path) -> ConversionResult:
    with tempfile.TemporaryDirectory() as tempdir:
        temporary = Path(tempdir)
        if shutil.which("libreoffice"):
            result = _run(
                [
                    "libreoffice",
                    "--headless",
                    "--convert-to",
                    "docx",
                    "--outdir",
                    str(temporary),
                    str(path),
                ]
            )
            converted = temporary / f"{path.stem}.docx"
            if result.returncode == 0 and converted.exists():
                output = _convert_with_pandoc(converted)
                output.converter = "libreoffice+pandoc"
                return output
        if shutil.which("textutil") and shutil.which("pandoc"):
            converted = temporary / f"{path.stem}.html"
            result = _run(["textutil", "-convert", "html", str(path), "-output", str(converted)])
            if result.returncode == 0 and converted.exists():
                output = _convert_with_pandoc(converted)
                output.converter = "textutil+pandoc"
                return output
    raise ConversionError("legacy .doc conversion requires LibreOffice or textutil plus pandoc")


def _convert_pdf_with_visuals(path: Path, options: ConversionOptions) -> ConversionResult:
    if importlib.util.find_spec("pypdfium2") is None or importlib.util.find_spec("PIL") is None:
        raise ConversionError("pdf_visuals needs pypdfium2 and pillow; install tools/vault_sync/requirements.txt")
    ocr = select_ocr_engine(options.ocr_languages, cache_dir=options.ocr_cache_dir)
    if ocr is None:
        raise ConversionError("pdf_visuals needs a local OCR engine: Apple Vision (macOS) or Tesseract")
    from tools.vault_sync.pdf_visual import extract_pdf, render_pdf_markdown

    content = extract_pdf(path, ocr=ocr)
    if not any(page.blocks for page in content.pages):
        return _convert_pdf(path)
    warnings = [f"{content.unread_figures} pictures had no readable text"] if content.unread_figures else []
    return ConversionResult(render_pdf_markdown(content), f"pdf-visual+{ocr.name}", "pdf", warnings)


def _convert_pdf(path: Path) -> ConversionResult:
    # Prefer rich structure-preserving Markdown PDF extractor when installed locally.
    if importlib.util.find_spec("pymupdf4llm") is not None:
        try:
            import pymupdf4llm

            md_text = pymupdf4llm.to_markdown(str(path))
            if isinstance(md_text, str) and sum(c.isalnum() for c in md_text) >= 24:
                return ConversionResult(normalize_markdown(md_text), "pymupdf4llm", "pdf")
        except Exception:
            pass

    pages: list[str] = []
    converter = ""
    warnings: list[str] = []
    if shutil.which("pdftotext"):
        result = _run(["pdftotext", "-layout", "-enc", "UTF-8", str(path), "-"])
        if result.returncode == 0:
            pages = result.stdout.split("\f")
            converter = "pdftotext-layout"
    if not _has_useful_pdf_text(pages):
        fallback = _extract_pdf_with_pypdf(path)
        if _has_useful_pdf_text(fallback):
            pages = fallback
            converter = "pypdf-layout"
    if not _has_useful_pdf_text(pages):
        pages = _ocr_pdf(path)
        if _has_useful_pdf_text(pages):
            converter = "tesseract-ocr"
            warnings.append("PDF had no useful text layer; local OCR fallback was used")
    if not _has_useful_pdf_text(pages):
        raise ConversionError("PDF contains no extractable text and local OCR is unavailable or failed")
    cleaned = _clean_pdf_pages(pages)
    rendered = []
    for page_number, page in enumerate(cleaned, start=1):
        if len(cleaned) > 1:
            rendered.extend([f"## Page {page_number}", "", f"<!-- memento:pdf-page={page_number} -->", ""])
        rendered.extend([page.strip(), ""])
    return ConversionResult(normalize_markdown("\n".join(rendered)), converter, "pdf", warnings)


def _extract_pdf_with_pypdf(path: Path) -> list[str]:
    if importlib.util.find_spec("pypdf") is None:
        return []
    try:
        from pypdf import PdfReader

        reader = PdfReader(path)
        return [
            page.extract_text(extraction_mode="layout", layout_mode_space_vertically=False) or ""
            for page in reader.pages
        ]
    except Exception:
        return []


def _ocr_pdf(path: Path) -> list[str]:
    if shutil.which("pdftoppm") is None or shutil.which("tesseract") is None:
        return []
    with tempfile.TemporaryDirectory() as tempdir:
        prefix = Path(tempdir) / "page"
        rendered = _run(["pdftoppm", "-png", "-r", "200", str(path), str(prefix)], timeout=600)
        if rendered.returncode != 0:
            return []
        languages = _tesseract_languages()
        preferred = [value for value in ("por", "eng") if value in languages]
        language = "+".join(preferred) if preferred else None
        pages = []
        for image in sorted(Path(tempdir).glob("page-*.png")):
            command = ["tesseract", str(image), "stdout", "--psm", "1"]
            if language:
                command.extend(["-l", language])
            result = _run(command, timeout=300)
            pages.append(result.stdout if result.returncode == 0 else "")
        return pages


def _tesseract_languages() -> set[str]:
    result = _run(["tesseract", "--list-langs"])
    if result.returncode != 0:
        return set()
    return {line.strip() for line in result.stdout.splitlines()[1:] if line.strip()}


def _has_useful_pdf_text(pages: list[str]) -> bool:
    alphanumeric = sum(char.isalnum() for page in pages for char in page)
    return alphanumeric >= max(24, len(pages) * 8)


def _clean_pdf_pages(pages: list[str]) -> list[str]:
    normalized = [_dehyphenate_page(page) for page in pages if page.strip()]
    if len(normalized) < 3:
        return normalized
    edges: list[tuple[str, str]] = []
    for page in normalized:
        lines = [line.strip() for line in page.splitlines() if line.strip()]
        edges.append((lines[0] if lines else "", lines[-1] if lines else ""))
    threshold = max(2, (len(normalized) * 3 + 4) // 5)
    repeated = {
        value
        for value, count in Counter(value for pair in edges for value in pair if len(value) >= 3).items()
        if count >= threshold
    }
    cleaned = []
    for page in normalized:
        lines = page.splitlines()
        while lines and lines[0].strip() in repeated:
            lines.pop(0)
        while lines and lines[-1].strip() in repeated:
            lines.pop()
        cleaned.append("\n".join(lines).strip())
    return cleaned


def _dehyphenate_page(page: str) -> str:
    lines = page.replace("\r", "").splitlines()
    output: list[str] = []
    index = 0
    while index < len(lines):
        current = lines[index].rstrip()
        if index + 1 < len(lines) and re.search(r"[A-Za-zÀ-ÿ]-$", current):
            following = lines[index + 1].lstrip()
            if re.match(r"[a-zà-ÿ]", following):
                output.append(current[:-1] + following)
                index += 2
                continue
        output.append(current)
        index += 1
    return "\n".join(output)


def _convert_delimited(path: Path, delimiter: str) -> ConversionResult:
    content = path.read_text(encoding="utf-8-sig", errors="replace")
    rows = list(csv.reader(io.StringIO(content), delimiter=delimiter))
    if not rows:
        raise ConversionError(f"{path.name} has no rows")
    width = max(len(row) for row in rows)
    header = _pad_row(rows[0], width)
    lines = [_markdown_row(header), _markdown_row(["---"] * width)]
    lines.extend(_markdown_row(_pad_row(row, width)) for row in rows[1:])
    return ConversionResult(normalize_markdown("\n".join(lines)), "python-csv", path.suffix.lstrip("."))


def _format_docx_paragraph_runs(paragraph) -> str:
    runs = getattr(paragraph, "runs", None)
    if not runs:
        return paragraph.text.strip()
    pieces: list[str] = []
    for run in runs:
        text = run.text
        if not text:
            continue
        stripped = text.strip()
        if not stripped:
            pieces.append(text)
            continue
        leading = text[: len(text) - len(text.lstrip())]
        trailing = text[len(text.rstrip()) :]
        if run.bold and run.italic:
            pieces.append(f"{leading}***{stripped}***{trailing}")
        elif run.bold:
            pieces.append(f"{leading}**{stripped}**{trailing}")
        elif run.italic:
            pieces.append(f"{leading}*{stripped}*{trailing}")
        else:
            pieces.append(text)
    rendered = "".join(pieces).strip()
    return rendered or paragraph.text.strip()


def _convert_docx(path: Path) -> ConversionResult:
    from docx import Document
    from docx.table import Table

    document = Document(path)
    parts: list[str] = []
    for block in document.iter_inner_content():
        if isinstance(block, Table):
            rendered = _render_table([[cell.text for cell in row.cells] for row in block.rows])
            if rendered:
                parts.append("\n".join(rendered))
            continue
        paragraph = block
        raw_text = paragraph.text.strip()
        if not raw_text:
            continue
        style = ((paragraph.style.name if paragraph.style else "") or "").lower()
        if style.startswith("heading") or style == "title":
            if style == "title":
                level = 1
            else:
                match = re.search(r"(\d+)", style)
                level = min(int(match.group(1)), 6) if match else 2
            parts.append(f"{'#' * level} {raw_text}")
        elif "list bullet" in style or "bullet" in style:
            parts.append(f"- {_format_docx_paragraph_runs(paragraph)}")
        elif "list number" in style or "numbered" in style:
            parts.append(f"1. {_format_docx_paragraph_runs(paragraph)}")
        else:
            parts.append(_format_docx_paragraph_runs(paragraph))
    if not parts:
        raise ConversionError(f"{path.name} contains no extractable text")
    return ConversionResult(normalize_markdown("\n\n".join(parts)), "python-docx", "docx")


def _convert_pptx(path: Path) -> ConversionResult:
    from pptx import Presentation

    presentation = Presentation(path)
    parts: list[str] = []
    for slide_number, slide in enumerate(presentation.slides, start=1):
        slide_parts = [f"## Slide {slide_number}"]
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False):
                text = "\n".join(
                    paragraph.text.strip() for paragraph in shape.text_frame.paragraphs if paragraph.text.strip()
                )
                if text:
                    slide_parts.append(text)
            if getattr(shape, "has_table", False):
                rows = [[cell.text for cell in row.cells] for row in shape.table.rows]
                rendered = _render_table(rows)
                if rendered:
                    slide_parts.append("\n".join(rendered))
        if len(slide_parts) > 1:
            parts.append("\n\n".join(slide_parts))
    if not parts:
        raise ConversionError(f"{path.name} contains no extractable text")
    return ConversionResult(normalize_markdown("\n\n".join(parts)), "python-pptx", "pptx")


def _format_cell_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime.datetime):
        if value.hour == 0 and value.minute == 0 and value.second == 0:
            return value.strftime("%Y-%m-%d")
        return value.strftime("%Y-%m-%d %H:%M")
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return f"{value:.6f}".rstrip("0").rstrip(".")
    return str(value)


def _detect_header_index(rows: list[list[str]]) -> int:
    """Detect the real table header row when spreadsheets have 1-3 leading title/banner rows."""
    if len(rows) < 2:
        return 0
    best_idx = 0
    best_width = sum(1 for cell in rows[0] if cell.strip())
    for idx in range(1, min(len(rows), 5)):
        non_empty = sum(1 for cell in rows[idx] if cell.strip())
        if non_empty > best_width and best_width <= 2:
            best_idx = idx
            best_width = non_empty
    return best_idx


def _summarize_spreadsheet(header: list[str], data_rows: list[list[str]]) -> str:
    cols = [c.strip() for c in header if c.strip()]
    col_preview = ", ".join(cols[:12]) + ("…" if len(cols) > 12 else "")
    totals: list[str] = []
    for col_idx, col_name in enumerate(header):
        name = col_name.strip()
        if not name:
            continue
        nums: list[float] = []
        for row in data_rows:
            if col_idx >= len(row):
                continue
            raw = row[col_idx].strip().replace(",", "")
            if not raw or raw.startswith("http"):
                continue
            with contextlib.suppress(ValueError):
                nums.append(float(raw))
        if nums and len(nums) >= max(2, len(data_rows) // 2):
            total = sum(nums)
            lo = _format_cell_value(min(nums))
            hi = _format_cell_value(max(nums))
            totals.append(f"{name}: sum={_format_cell_value(total)} (min={lo}, max={hi})")
            if len(totals) >= 5:
                break
    summary = f"> Sheet summary: {len(data_rows)} data row(s) × {len(header)} column(s)"
    if col_preview:
        summary += f" | Columns: {col_preview}"
    if totals:
        summary += f" | Numeric stats: {'; '.join(totals)}"
    return summary


def _convert_xlsx(path: Path) -> ConversionResult:
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    parts: list[str] = []
    warnings: list[str] = []
    max_rows = 10_000
    max_columns = 256
    try:
        for worksheet in workbook.worksheets:
            rows: list[list[str]] = []
            if worksheet.max_column > max_columns:
                warnings.append(f"sheet {worksheet.title}: truncated after {max_columns} columns")
            for row_number, row in enumerate(
                worksheet.iter_rows(max_row=max_rows + 1, max_col=max_columns, values_only=True), start=1
            ):
                if row_number > max_rows:
                    warnings.append(f"sheet {worksheet.title}: truncated after {max_rows} rows")
                    break
                values = [_format_cell_value(value) for value in row[:max_columns]]
                while values and not values[-1]:
                    values.pop()
                if values:
                    rows.append(values)
            if not rows:
                continue
            header_idx = _detect_header_index(rows)
            banner_lines = [
                " — ".join(cell.strip() for cell in r if cell.strip())
                for r in rows[:header_idx]
                if any(cell.strip() for cell in r)
            ]
            table_rows = rows[header_idx:]
            summary_line = _summarize_spreadsheet(table_rows[0], table_rows[1:])
            section = [f"## Sheet: {worksheet.title}"]
            if banner_lines:
                section.append("\n".join(f"**{line}**" for line in banner_lines))
            section.append(summary_line)
            section.append("\n".join(_render_table(table_rows)))
            parts.append("\n\n".join(section))
    finally:
        workbook.close()
    if not parts:
        raise ConversionError(f"{path.name} contains no extractable cells")
    return ConversionResult(normalize_markdown("\n\n".join(parts)), "openpyxl", "xlsx", warnings)


def _convert_notebook(path: Path) -> ConversionResult:
    notebook = json.loads(path.read_text(encoding="utf-8-sig"))
    parts: list[str] = []
    for cell in notebook.get("cells", []):
        source = "".join(cell.get("source", [])).strip()
        if not source:
            continue
        if cell.get("cell_type") == "code":
            parts.append(f"```python\n{source}\n```")
        else:
            parts.append(source)
    if not parts:
        raise ConversionError(f"{path.name} contains no readable cells")
    return ConversionResult(normalize_markdown("\n\n".join(parts)), "python-json", "ipynb")


def _render_table(rows: list[list[object]]) -> list[str]:
    if not rows:
        return []
    string_rows = [["" if value is None else str(value) for value in row] for row in rows]
    width = max(len(row) for row in string_rows)
    header = _pad_row(string_rows[0], width)
    lines = [_markdown_row(header), _markdown_row(["---"] * width)]
    lines.extend(_markdown_row(_pad_row(row, width)) for row in string_rows[1:])
    return lines


def _pad_row(row: list[str], width: int) -> list[str]:
    return row + [""] * (width - len(row))


def _markdown_row(row: list[str]) -> str:
    values = [value.replace("|", "\\|").replace("\n", "<br>").strip() for value in row]
    return f"| {' | '.join(values)} |"


def _convert_json(path: Path) -> ConversionResult:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    body = f"```json\n{json.dumps(value, indent=2, ensure_ascii=False)}\n```"
    return ConversionResult(normalize_markdown(body), "python-json", "json")


def _render_email_message(msg: email.message.Message) -> str:
    subject = str(msg.get("subject") or "(no subject)").strip()
    sender = str(msg.get("from") or "").strip()
    recipient = str(msg.get("to") or "").strip()
    cc = str(msg.get("cc") or "").strip()
    date_header = str(msg.get("date") or "").strip()

    plain_parts: list[str] = []
    html_parts: list[str] = []
    attachments: list[str] = []

    if msg.is_multipart():
        for part in msg.walk():
            disposition = (part.get_content_disposition() or "").lower()
            filename = part.get_filename()
            if filename or disposition == "attachment":
                attachments.append(filename or "attachment")
                continue
            ctype = part.get_content_type().lower()
            if ctype not in {"text/plain", "text/html"}:
                continue
            payload = part.get_payload(decode=True)
            if not payload:
                continue
            charset = part.get_content_charset() or "utf-8"
            decoded = payload.decode(charset, errors="replace").strip()
            if not decoded:
                continue
            if ctype == "text/plain":
                plain_parts.append(decoded)
            else:
                html_parts.append(decoded)
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            charset = msg.get_content_charset() or "utf-8"
            decoded = payload.decode(charset, errors="replace").strip()
            if msg.get_content_type().lower() == "text/html":
                html_parts.append(decoded)
            else:
                plain_parts.append(decoded)

    body = "\n\n".join(plain_parts) if plain_parts else _html_fallback("\n\n".join(html_parts))
    lines = [f"# {subject}", ""]
    if sender:
        lines.append(f"- **From:** {sender}")
    if recipient:
        lines.append(f"- **To:** {recipient}")
    if cc:
        lines.append(f"- **Cc:** {cc}")
    if date_header:
        lines.append(f"- **Date:** {date_header}")
    if attachments:
        lines.append(f"- **Attachments:** {', '.join(attachments)}")
    lines.extend(["", body.strip()])
    return "\n".join(lines).strip()


def _convert_eml(path: Path) -> ConversionResult:
    msg = email.message_from_bytes(path.read_bytes(), policy=email.policy.default)
    rendered = _render_email_message(msg)
    if not rendered:
        raise ConversionError(f"{path.name} contains no readable email content")
    return ConversionResult(normalize_markdown(rendered), "python-email", "email")


def _convert_mbox(path: Path) -> ConversionResult:
    box = mailbox.mbox(str(path))
    parts: list[str] = []
    warnings: list[str] = []
    max_messages = 500
    try:
        for idx, msg in enumerate(box, start=1):
            if idx > max_messages:
                warnings.append(f"truncated after {max_messages} messages")
                break
            rendered = _render_email_message(msg)
            if rendered:
                # Demote top heading so each email becomes a clean section
                demoted = re.sub(r"^# ", f"## Email {idx}: ", rendered, count=1)
                parts.append(demoted)
    finally:
        box.close()
    if not parts:
        raise ConversionError(f"{path.name} contains no readable mbox messages")
    return ConversionResult(normalize_markdown("\n\n---\n\n".join(parts)), "python-mbox", "email", warnings)


def _convert_ics(path: Path) -> ConversionResult:
    raw = _read_text(path)
    # Unfold folded iCalendar lines (CRLF/LF followed by space or tab)
    unfolded = re.sub(r"\r?\n[ \t]", "", raw)
    events: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for line in unfolded.splitlines():
        if line == "BEGIN:VEVENT":
            current = {}
        elif line == "END:VEVENT" and current is not None:
            events.append(current)
            current = None
        elif current is not None and ":" in line:
            key_part, value = line.split(":", 1)
            key = key_part.split(";", 1)[0].upper()
            if key in {"SUMMARY", "DTSTART", "DTEND", "LOCATION", "DESCRIPTION", "ORGANIZER"}:
                current[key] = value.replace("\\n", " ").replace("\\,", ",").strip()
    if not events:
        raise ConversionError(f"{path.name} contains no calendar events")
    rows = [["Start", "End", "Summary", "Location", "Description"]]
    for ev in events[:2000]:
        rows.append(
            [
                ev.get("DTSTART", ""),
                ev.get("DTEND", ""),
                ev.get("SUMMARY", "(untitled)"),
                ev.get("LOCATION", ""),
                ev.get("DESCRIPTION", "")[:240],
            ]
        )
    body = f"# Calendar Events ({len(events)})\n\n" + "\n".join(_render_table(rows))
    return ConversionResult(normalize_markdown(body), "python-ics", "calendar")


def _convert_vcf(path: Path) -> ConversionResult:
    raw = _read_text(path)
    unfolded = re.sub(r"\r?\n[ \t]", "", raw)
    contacts: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for line in unfolded.splitlines():
        if line.upper() == "BEGIN:VCARD":
            current = {}
        elif line.upper() == "END:VCARD" and current is not None:
            contacts.append(current)
            current = None
        elif current is not None and ":" in line:
            key_part, value = line.split(":", 1)
            key = key_part.split(";", 1)[0].upper()
            if key in {"FN", "ORG", "EMAIL", "TEL", "TITLE", "NOTE"}:
                prev = current.get(key)
                clean_v = value.replace("\\n", " ").strip()
                current[key] = f"{prev}; {clean_v}" if prev else clean_v
    if not contacts:
        raise ConversionError(f"{path.name} contains no contacts")
    rows = [["Name", "Organization", "Email", "Phone", "Notes"]]
    for c in contacts[:2000]:
        rows.append(
            [
                c.get("FN", "(unnamed)"),
                c.get("ORG", ""),
                c.get("EMAIL", ""),
                c.get("TEL", ""),
                c.get("NOTE", "")[:200],
            ]
        )
    body = f"# Contacts ({len(contacts)})\n\n" + "\n".join(_render_table(rows))
    return ConversionResult(normalize_markdown(body), "python-vcf", "contacts")


def _convert_subtitles(path: Path) -> ConversionResult:
    raw = _read_text(path)
    blocks: list[str] = []
    current_ts = ""
    current_lines: list[str] = []
    ts_re = re.compile(r"^(\d{2}:\d{2}:\d{2})[.,]\d+\s*-->")
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped == "WEBVTT" or stripped.isdigit():
            if current_lines:
                prefix = f"[{current_ts}] " if current_ts else ""
                blocks.append(f"{prefix}{' '.join(current_lines)}")
                current_lines = []
                current_ts = ""
            continue
        match = ts_re.match(stripped)
        if match:
            current_ts = match.group(1)
            continue
        clean = re.sub(r"<[^>]+>", "", stripped).strip()
        if clean:
            current_lines.append(clean)
    if current_lines:
        prefix = f"[{current_ts}] " if current_ts else ""
        blocks.append(f"{prefix}{' '.join(current_lines)}")
    if not blocks:
        raise ConversionError(f"{path.name} contains no subtitle text")
    return ConversionResult(normalize_markdown("\n\n".join(blocks)), "python-subtitles", "transcript")


class _TextHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.href: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"p", "div", "br", "li", "h1", "h2", "h3", "h4"}:
            self.parts.append("\n")
        self.href = dict(attrs).get("href") if tag == "a" else self.href

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self.href:
            self.parts.append(f" ({self.href})")
            self.href = None
        if tag in {"p", "div", "li", "h1", "h2", "h3", "h4"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        self.parts.append(html.unescape(data))


def _html_fallback(content: str) -> str:
    parser = _TextHTMLParser()
    parser.feed(content)
    return normalize_markdown("".join(parser.parts))
