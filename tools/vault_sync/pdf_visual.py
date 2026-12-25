"""Layout-aware PDF extraction: prose, embedded screenshots, OCR, and source links.

Plain text extraction loses everything a designed PDF says through pictures. This
module walks each page in reading order and yields three kinds of blocks:

- ``heading`` and ``text`` from the PDF text layer (what the document's author wrote)
- ``figure`` for embedded pictures, read with local OCR and tied to the hyperlink
  that covers them (what the document is quoting)

Pages exported or scanned as one bitmap have no text layer. They are read with OCR
too, after separating the linked or framed pictures from the prose around them.
"""

from __future__ import annotations

import contextlib
import ctypes
import datetime
import itertools
import math
import re
import statistics
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import ImageDraw, ImageOps

from tools.vault_sync.capture_classifier import Capture, classify_capture, reading_order, x_status
from tools.vault_sync.capture_dates import publication, settled, url_date
from tools.vault_sync.link_realignment import MISPLACED, REALIGNED, realign_links
from tools.vault_sync.markdown import normalize_markdown
from tools.vault_sync.ocr import OcrEngine, OcrLine
from tools.vault_sync.page_frames import find_frames
from tools.vault_sync.post_dates import link_settles_date

if TYPE_CHECKING:
    from PIL.Image import Image

EXTRACTOR_VERSION = 1
RENDER_SCALE = 4
# (scale, contrast) of the extra readings of a date line; the last ones only settle doubts.
DATE_READINGS = ((8, True), (12, False), (6, False), (8, False), (12, True))
MIN_DATE_READINGS = 2
MAX_BACKGROUND_SHARE = 0.5
MIN_FIGURE_WIDTH = 60.0
MIN_FIGURE_HEIGHT = 18.0
MIN_UNLINKED_LETTERS = 20
PAGE_MARGIN_SHARE = 0.06
FLAT_IMAGE_SHARE = 0.85
MIN_TILES = 4
TILED_SHARE = 0.95
TILE_PROBES = 40
MAX_PROSE_SHARE = 0.4
MAX_FLAT_LETTERS = 20
MAX_FRAME_WIDTH_SHARE = 0.85
FRAME_MARGIN_SHARE = 0.05
FRAME_SCALE = 2
MIN_PROSE_CONFIDENCE = 0.3
MAX_BLANK_CONTRAST = 60
NEWS_WINDOW = 31
MIN_DATED_LINKS = 20
_HYPHEN_MARKERS = {0x02, 0xFFFE}
_SINGLE_LETTER_WORDS = set("AEOÀÉÓI")
_WORD = re.compile(r"[^\W\d_]+")
_DATE_LIKE = re.compile(r"(?:19|20)\d{2}|\d[\dOoIl|]?\s?[hH:.]\s?\d{2}|\d{1,2}[/.]\d{1,2}[/.]\d{2}")


@dataclass(frozen=True)
class Box:
    """A rectangle in PDF points, origin at the bottom-left of the page."""

    left: float
    bottom: float
    right: float
    top: float

    @property
    def width(self) -> float:
        return max(0.0, self.right - self.left)

    @property
    def height(self) -> float:
        return max(0.0, self.top - self.bottom)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def middle(self) -> float:
        return (self.top + self.bottom) / 2

    def intersect(self, other: Box) -> Box:
        return Box(
            max(self.left, other.left),
            max(self.bottom, other.bottom),
            min(self.right, other.right),
            min(self.top, other.top),
        )

    def union(self, other: Box) -> Box:
        return Box(
            min(self.left, other.left),
            min(self.bottom, other.bottom),
            max(self.right, other.right),
            max(self.top, other.top),
        )

    def covered_by(self, other: Box) -> float:
        return self.intersect(other).area / self.area if self.area else 0.0


class Placed(Protocol):
    @property
    def box(self) -> Box: ...


@dataclass
class TextLine:
    text: str
    box: Box
    size: float
    font: str
    hyphenated: bool = False
    rotated: bool = False
    links: list[str] = field(default_factory=list)


@dataclass
class FigureRegion:
    box: Box
    source_url: str | None


@dataclass
class Block:
    kind: str
    box: Box
    text: str
    level: int = 0
    links: list[str] = field(default_factory=list)
    hyphenated: bool = False
    capture: Capture | None = None
    ocr_confidence: float | None = None
    image_file: str | None = None


@dataclass
class PageContent:
    number: int
    width: float
    height: float
    blocks: list[Block]
    running_text: list[str]
    unplaced_links: list[str]


@dataclass
class PdfContent:
    page_count: int
    ocr_engine: str | None
    pages: list[PageContent]
    source_links: int
    unread_figures: int
    extractor_version: int = EXTRACTOR_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _Reading:
    """OCR of one picture, plus repeated readings of its date lines."""

    lines: list[OcrLine]
    rereads: list[list[str]]


@dataclass
class _RawPage:
    number: int
    width: float
    height: float
    lines: list[TextLine]
    margin_lines: list[TextLine]
    figures: list[FigureRegion]
    link_count: int
    unplaced_links: list[str]
    is_flat: bool = False


def extract_pdf(path: Path, *, ocr: OcrEngine | None, images_dir: Path | None = None) -> PdfContent:
    """Read a PDF into ordered blocks. Pictures are skipped when no OCR engine is given."""
    document = pdfium.PdfDocument(path)
    try:
        raw_pages = [_read_page(document, index) for index in range(len(document))]
        if ocr is not None:
            raw_pages = [_read_flat_page(document, raw, ocr) if raw.is_flat else raw for raw in raw_pages]
            _match_ocr_type_size(raw_pages)
            _mark_broken_words(raw_pages)
        body_size = _body_size(raw_pages)
        vocabulary = Counter(
            word.lower() for page in raw_pages for line in page.lines for word in _WORD.findall(line.text)
        )
        repeated = _repeated_margin_text(raw_pages)
        pages = []
        unread = 0
        readings: dict[int, _Reading] = {}
        latest = latest_quote(_page_links(raw_pages), _document_date(document))
        for raw in raw_pages:
            running = [line for line in raw.margin_lines if _is_running_text(line.text, repeated, raw.number)]
            lines = raw.lines + [line for line in raw.margin_lines if line not in running]
            lines = _merge_drop_caps(_without_page_tabs(lines, raw, body_size), body_size, vocabulary)
            figures: list[Block] = []
            if ocr is not None and raw.figures:
                figures, skipped = _read_figures(document, raw, ocr, images_dir, readings, latest)
                unread += skipped
            pages.append(
                PageContent(
                    number=raw.number,
                    width=round(raw.width, 1),
                    height=round(raw.height, 1),
                    blocks=_page_blocks(lines, figures, body_size),
                    running_text=[line.text for line in running],
                    unplaced_links=raw.unplaced_links,
                )
            )
        _resolve_sources(pages, readings, latest)
        return PdfContent(
            page_count=len(raw_pages),
            ocr_engine=ocr.name if ocr is not None else None,
            pages=pages,
            source_links=sum(page.link_count for page in raw_pages),
            unread_figures=unread,
        )
    finally:
        document.close()


def _resolve_sources(pages: list[PageContent], readings: dict[int, _Reading], latest: datetime.date | None) -> None:
    """Classify every picture once the whole document can confirm which link is whose."""
    figures = [block for page in pages for block in page.blocks if block.kind == "figure"]
    links = realign_links([(readings[id(block)].lines, block.links[0] if block.links else None) for block in figures])
    for block, link in zip(figures, links, strict=True):
        reading = readings[id(block)]
        capture = classify_capture(reading.lines, link.url, rereads=reading.rereads, latest=latest)
        block.capture = replace(capture, link_status=link.status, printed_url=link.printed_url)
        block.links = []


def render_pdf_markdown(content: PdfContent) -> str:
    """Generic Markdown: prose stays prose; pictures become quotes with their source."""
    output: list[str] = []
    for page in content.pages:
        if content.page_count > 1:
            output.extend([f"## Page {page.number}", "", f"<!-- memento:pdf-page={page.number} -->", ""])
        for block in page.blocks:
            output.extend([*render_block(block), ""])
        output.extend(f"- Link: <{url}>" for url in page.unplaced_links)
    return normalize_markdown("\n".join(output))


def render_block(block: Block) -> list[str]:
    if block.kind == "heading":
        return [f"{'#' * min(6, block.level + 2)} {block.text}"]
    if block.capture is None:
        links = " ".join(f"[link]({url})" for url in block.links)
        return [f"{block.text} {links}".strip()]
    capture = block.capture
    label = capture.kind.replace("_", " ")
    who = f"@{capture.handle}" if capture.handle else capture.source_host
    lines = [" · ".join(value for value in (f"**Screenshot: {label}**", who, capture.published_at) if value)]
    if capture.title:
        lines.extend(["", f"**{capture.title}**"])
    if capture.body:
        lines.extend(["", *capture.body.splitlines()])
    if capture.source_url:
        note = " (link corrected: the document printed it on a neighboring picture)"
        lines.extend(["", f"Source: <{capture.source_url}>{note if capture.link_status == REALIGNED else ''}"])
    elif capture.link_status == MISPLACED:
        lines.extend(["", "Source: not linked (the link printed here belongs to another picture)"])
    return [f"> {line}".rstrip() for line in lines]


# --- page reading ---------------------------------------------------------


def _read_page(document: pdfium.PdfDocument, index: int) -> _RawPage:
    page = document[index]
    try:
        width, height = page.get_size()
        page_box = Box(0, 0, width, height)
        links = list(_uri_links(document, page))
        lines = _deduplicate(_text_lines(page))
        images = _content_images(page, page_box, lines)
        figures = _figure_regions(links, images, lines, page_box)
        linked_figures = {figure.source_url for figure in figures}
        unplaced = []
        for url, box in links:
            if url in linked_figures:
                continue
            touched = [line for line in lines if line.box.covered_by(box) >= 0.5]
            if not touched:
                unplaced.append(url)
            for line in touched:
                if url not in line.links:
                    line.links.append(url)
        margin_lines = [line for line in lines if not line.rotated and _in_margin(line.box, height)]
        letters = sum(char.isalpha() for line in lines for char in line.text)
        return _RawPage(
            number=index + 1,
            width=width,
            height=height,
            lines=[line for line in lines if line not in margin_lines],
            margin_lines=margin_lines,
            figures=figures,
            link_count=len(links),
            unplaced_links=list(dict.fromkeys(unplaced)),
            is_flat=letters < MAX_FLAT_LETTERS and _is_one_picture(page, page_box),
        )
    finally:
        page.close()


def _in_margin(box: Box, page_height: float) -> bool:
    margin = PAGE_MARGIN_SHARE * page_height
    return box.top <= margin or box.bottom >= page_height - margin


def _is_one_picture(page: pdfium.PdfPage, page_box: Box) -> bool:
    return any(box.area >= FLAT_IMAGE_SHARE * page_box.area for box in _placed_images(page, page_box))


# --- pages without a text layer -------------------------------------------


def _read_flat_page(document: pdfium.PdfDocument, raw: _RawPage, ocr: OcrEngine) -> _RawPage:
    """Rebuild prose and pictures of a page that was scanned or merged into one bitmap."""
    page = document[raw.number - 1]
    try:
        page_box = Box(0, 0, raw.width, raw.height)
        links = list(_uri_links(document, page))
        figures = [
            FigureRegion(box, url)
            for url, box in links
            if box.width >= MIN_FIGURE_WIDTH
            and box.height >= MIN_FIGURE_HEIGHT
            and box.area <= MAX_BACKGROUND_SHARE * page_box.area
        ]
        for box in _framed_boxes(page, page_box):
            if all(max(box.covered_by(figure.box), figure.box.covered_by(box)) < 0.5 for figure in figures):
                figures.append(FigureRegion(box, None))
        rendered: Image = page.render(scale=RENDER_SCALE, may_draw_forms=False).to_pil().convert("RGB")
    finally:
        page.close()
    canvas = ImageDraw.Draw(rendered)
    for figure in figures:
        box = figure.box
        area = (box.left - 1, raw.height - box.top - 1, box.right + 1, raw.height - box.bottom + 1)
        canvas.rectangle([RENDER_SCALE * value for value in area], fill="white")
    lines = _page_ocr(rendered, raw, figures, ocr)
    placed = {figure.source_url for figure in figures}
    return replace(
        raw,
        lines=[line for line in lines if not _in_margin(line.box, raw.height)],
        margin_lines=[line for line in lines if _in_margin(line.box, raw.height)],
        figures=figures,
        unplaced_links=list(dict.fromkeys(url for url, _ in links if url not in placed)),
    )


def _page_ocr(rendered: Image, raw: _RawPage, figures: Sequence[FigureRegion], ocr: OcrEngine) -> list[TextLine]:
    """Read the prose, and read again side by side the lines that OCR joined across columns."""
    lines = _legible(ocr.recognize(rendered), Box(0, 0, raw.width, raw.height))
    gutter = _gutter_of_flat_page(lines, figures, raw.width)
    if gutter is None:
        return lines
    separated: list[TextLine] = []
    for line in lines:
        if not _crosses(line.box, gutter) or not _is_blank(rendered, gutter, line.box, raw.height):
            separated.append(line)
            continue
        bottom, top = line.box.bottom - 0.2 * line.size, line.box.top + 0.2 * line.size
        for left, right in ((line.box.left - 4, gutter), (gutter, line.box.right + 4)):
            box = Box(max(0.0, left), max(0.0, bottom), min(raw.width, right), min(raw.height, top))
            crop = _crop(rendered, box, raw.height)
            if crop is not None:
                separated.extend(_legible(ocr.recognize(crop), box))
    return separated


def _legible(lines: Iterable[OcrLine], area: Box) -> list[TextLine]:
    return [
        _ocr_text_line(line, area)
        for line in lines
        if line.confidence >= MIN_PROSE_CONFIDENCE and any(char.isalnum() for char in line.text)
    ]


def _gutter_of_flat_page(lines: Sequence[TextLine], figures: Sequence[FigureRegion], width: float) -> float | None:
    """Just before the left edge that most items of a second column share."""
    starts = Counter(
        round(item.box.left / 4) for item in [*lines, *figures] if 0.35 * width < item.box.left < 0.65 * width
    )
    if not starts:
        return None
    (edge, count) = starts.most_common(1)[0]
    return edge * 4 - 5.0 if count + starts[edge - 1] + starts[edge + 1] >= 2 else None


def _is_blank(rendered: Image, x: float, box: Box, page_height: float) -> bool:
    strip = _crop(rendered, Box(x - 2.5, box.bottom, x + 2.5, box.top), page_height)
    if strip is None:
        return False
    shades = strip.convert("L").tobytes()
    return max(shades) - min(shades) < MAX_BLANK_CONTRAST


def _framed_boxes(page: pdfium.PdfPage, page_box: Box) -> Iterator[Box]:
    for frame in find_frames(page.render(scale=FRAME_SCALE, may_draw_forms=False).to_pil()):
        left, top, right, bottom = (value / FRAME_SCALE for value in frame)
        box = Box(left, page_box.top - bottom, right, page_box.top - top)
        if (
            box.width <= MAX_FRAME_WIDTH_SHARE * page_box.width
            and box.height >= MIN_FIGURE_HEIGHT
            and box.area <= MAX_BACKGROUND_SHARE * page_box.area
            and min(box.bottom, page_box.top - box.top) >= FRAME_MARGIN_SHARE * page_box.height
        ):
            yield box


def _ocr_text_line(line: OcrLine, area: Box) -> TextLine:
    left = area.left + area.width * line.left
    top = area.top - area.height * line.top
    box = Box(left, top - area.height * line.height, left + area.width * line.width, top)
    hyphenated = re.search(r"[a-zà-ÿ]-$", line.text) is not None
    text = line.text[:-1] if hyphenated else line.text
    return TextLine(text=text, box=box, size=box.height, font="", hyphenated=hyphenated)


def _match_ocr_type_size(pages: Sequence[_RawPage]) -> None:
    """OCR boxes only approximate the type size: put them on the scale of the text layer.

    One accent or bracket can inflate the height of a line, so a line counts as larger
    type only when its letters are wider as well.
    """
    flat = [line for page in pages if page.is_flat for line in [*page.lines, *page.margin_lines]]
    if not flat:
        return
    typed = [page for page in pages if not page.is_flat]
    height = statistics.median(line.size for line in flat)
    letter = statistics.median(line.box.width / len(line.text) for line in flat)
    body_size = _body_size(typed) if any(page.lines for page in typed) else height
    for line in flat:
        ratio = min(line.size / height, line.box.width / len(line.text) / letter)
        line.size = body_size * (ratio if ratio >= 1.22 else 1.0)


def _mark_broken_words(pages: Sequence[_RawPage]) -> None:
    """OCR drops some end-of-line hyphens. Words seen whole inside other lines reveal them."""
    known = {
        word.lower()
        for page in pages
        for line in page.lines
        for word in _WORD.findall(line.text)[1:-1]
        if len(word) > 1
    }
    for page in pages:
        if not page.is_flat:
            continue
        for line, following in itertools.pairwise(page.lines):
            ending = re.search(r"([^\W\d_]+)$", line.text)
            start = re.match(r"[a-zà-ÿ]+", following.text)
            if line.hyphenated or ending is None or start is None:
                continue
            pieces = (ending[1].lower(), start[0])
            line.hyphenated = "".join(pieces) in known and not all(piece in known for piece in pieces)


# --- links, pictures, and characters --------------------------------------


def _uri_links(document: pdfium.PdfDocument, page: pdfium.PdfPage) -> Iterator[tuple[str, Box]]:
    position = ctypes.c_int(0)
    link = pdfium_c.FPDF_LINK()
    while pdfium_c.FPDFLink_Enumerate(page.raw, position, link):
        rectangle = pdfium_c.FS_RECTF()
        action = pdfium_c.FPDFLink_GetAction(link)
        if not action or pdfium_c.FPDFAction_GetType(action) != pdfium_c.PDFACTION_URI:
            continue
        if not pdfium_c.FPDFLink_GetAnnotRect(link, rectangle):
            continue
        size = pdfium_c.FPDFAction_GetURIPath(document.raw, action, None, 0)
        buffer = ctypes.create_string_buffer(size)
        pdfium_c.FPDFAction_GetURIPath(document.raw, action, buffer, size)
        url = buffer.value.decode("utf-8", "replace").strip()
        if re.match(r"https?://", url, re.IGNORECASE):
            horizontal = sorted((rectangle.left, rectangle.right))
            vertical = sorted((rectangle.bottom, rectangle.top))
            yield url, Box(horizontal[0], vertical[0], horizontal[1], vertical[1])


def _content_images(page: pdfium.PdfPage, page_box: Box, lines: Sequence[TextLine]) -> list[Box]:
    """Pictures that belong to the content, not the background."""
    images = list(_placed_images(page, page_box))
    if _is_tiled(images, page_box):
        return [box for box in _framed_boxes(page, page_box) if not _is_highlighted_prose(box, lines)]
    return [box for box in images if box.area <= MAX_BACKGROUND_SHARE * page_box.area]


def _is_highlighted_prose(box: Box, lines: Sequence[TextLine]) -> bool:
    """Marker colors behind the text layer look like a frame; screenshots have no text layer."""
    return sum(line.box.height for line in lines if line.box.covered_by(box) >= 0.5) >= MAX_PROSE_SHARE * box.height


def _is_tiled(images: Sequence[Box], page_box: Box) -> bool:
    """Some exporters flatten the page into many pieces that together cover all of it.

    The pieces cut through prose and screenshots alike, so their borders mean nothing.
    """
    if len(images) < MIN_TILES or any(box.area >= FLAT_IMAGE_SHARE * page_box.area for box in images):
        return False
    steps = [(index + 0.5) / TILE_PROBES for index in range(TILE_PROBES)]
    points = [(page_box.width * x, page_box.height * y) for x in steps for y in steps]
    covered = sum(any(box.left <= x <= box.right and box.bottom <= y <= box.top for box in images) for x, y in points)
    return covered >= TILED_SHARE * len(points)


def _placed_images(page: pdfium.PdfPage, page_box: Box) -> Iterator[Box]:
    for item in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE], max_depth=8):
        box = Box(*item.get_bounds())
        container = item.container
        while container is not None:
            box = _transform(box, container.get_matrix())
            container = container.container
        visible = box.intersect(page_box)
        if box.area and visible.area >= 0.5 * box.area:
            yield visible


def _transform(box: Box, matrix: pdfium.PdfMatrix) -> Box:
    points = [matrix.on_point(x, y) for x in (box.left, box.right) for y in (box.bottom, box.top)]
    return Box(
        min(x for x, _ in points), min(y for _, y in points), max(x for x, _ in points), max(y for _, y in points)
    )


def _text_lines(page: pdfium.PdfPage) -> list[TextLine]:
    textpage = page.get_textpage()
    try:
        builder = _LineBuilder(textpage)
        for index in range(pdfium_c.FPDFText_CountChars(textpage)):
            builder.add(index)
        return builder.finish()
    finally:
        textpage.close()


class _LineBuilder:
    """Group characters into lines, splitting at column jumps and type-size changes."""

    def __init__(self, textpage: pdfium.PdfTextPage) -> None:
        self.textpage = textpage
        self.lines: list[TextLine] = []
        self._rotated: dict[tuple[int, int], list[tuple[Box, str, int]]] = {}
        self._rectangle = pdfium_c.FS_RECTF()
        self._reset()

    def _reset(self) -> None:
        self._text: list[str] = []
        self._box: Box | None = None
        self._last: Box | None = None
        self._sizes: list[float] = []
        self._first_index = 0
        self._hyphenated = False

    def add(self, index: int) -> None:
        code = pdfium_c.FPDFText_GetUnicode(self.textpage, index)
        if code in _HYPHEN_MARKERS:
            self._hyphenated = bool(self._text)
            return
        character = chr(code)
        if character in "\r\n":
            self.flush()
            return
        if code == 0 or not character.isprintable() and not character.isspace():
            return
        if character.isspace():
            if self._text and self._text[-1] != " ":
                self._text.append(" ")
            return
        if not pdfium_c.FPDFText_GetLooseCharBox(self.textpage, index, self._rectangle):
            return
        area = self._rectangle
        box = Box(area.left, min(area.bottom, area.top), area.right, max(area.bottom, area.top))
        quarter = round(pdfium_c.FPDFText_GetCharAngle(self.textpage, index) / (math.pi / 2)) % 4
        if quarter % 2:
            baseline = round((box.left + box.right) / 2 / max(4.0, 0.6 * box.width))
            self._rotated.setdefault((quarter, baseline), []).append((box, character, index))
            return
        if self._last is not None and self._starts_new_line(self._last, box):
            self.flush()
        if self._box is None:
            self._first_index = index
        self._box = box if self._box is None else self._box.union(box)
        self._last = box
        self._sizes.append(box.height)
        self._text.append(character)
        self._hyphenated = False

    @staticmethod
    def _starts_new_line(last: Box, box: Box) -> bool:
        size = min(last.height, box.height)
        if size <= 0:
            return False
        jumped = box.left - last.right > max(12.0, 1.4 * size) or box.left < last.left - 2 * size
        resized = max(last.height, box.height) > 1.7 * size
        moved = abs(box.middle - last.middle) > 0.9 * max(last.height, box.height)
        return jumped or resized or moved

    def flush(self) -> None:
        text = re.sub(r"\s+", " ", "".join(self._text)).strip()
        if text and self._box is not None:
            self.lines.append(
                TextLine(
                    text=text,
                    box=self._box,
                    size=statistics.median(self._sizes),
                    font=self._font_name(self._first_index),
                    hyphenated=self._hyphenated,
                )
            )
        self._reset()

    def finish(self) -> list[TextLine]:
        """Close the last line and read sideways text along its own direction."""
        self.flush()
        for (quarter, _), characters in self._rotated.items():
            direction = -1 if quarter == 1 else 1
            characters.sort(key=lambda entry: direction * entry[0].middle)
            size = statistics.median(box.width for box, _, _ in characters)
            text = ""
            last: Box | None = None
            for box, character, _ in characters:
                gap = max(box.bottom - last.top, last.bottom - box.top) if last else 0.0
                text += (" " if gap > 0.12 * size else "") + character
                last = box
            union = characters[0][0]
            for box, _, _ in characters:
                union = union.union(box)
            self.lines.append(
                TextLine(text=text, box=union, size=size, font=self._font_name(characters[0][2]), rotated=True)
            )
        return self.lines

    def _font_name(self, index: int) -> str:
        flags = ctypes.c_int()
        size = pdfium_c.FPDFText_GetFontInfo(self.textpage, index, None, 0, flags)
        if size <= 0:
            return ""
        buffer = ctypes.create_string_buffer(size)
        pdfium_c.FPDFText_GetFontInfo(self.textpage, index, buffer, size, flags)
        return re.sub(r"^[A-Z]{6}\+", "", buffer.value.decode("utf-8", "replace"))


def _deduplicate(lines: list[TextLine]) -> list[TextLine]:
    """Drop the copies that outline and shadow effects leave on top of each other."""
    kept: list[TextLine] = []
    for line in lines:
        if not any(line.text == other.text and line.box.covered_by(other.box) >= 0.6 for other in kept):
            kept.append(line)
    return kept


def _figure_regions(
    links: Sequence[tuple[str, Box]], images: Sequence[Box], lines: Sequence[TextLine], page_box: Box
) -> list[FigureRegion]:
    figures: list[FigureRegion] = []
    for url, box in links:
        visible = box.intersect(page_box)
        if visible.width < MIN_FIGURE_WIDTH or visible.height < MIN_FIGURE_HEIGHT:
            continue
        if visible.area > MAX_BACKGROUND_SHARE * page_box.area and not images:
            continue
        has_picture = any(image.intersect(visible).area >= 0.4 * visible.area for image in images)
        pictures_area = sum(image.intersect(visible).area for image in images)
        has_text = any(line.box.covered_by(visible) >= 0.5 for line in lines)
        if (has_picture or pictures_area >= 0.5 * visible.area or not has_text) and not any(
            figure.source_url == url and visible.covered_by(figure.box) >= 0.9 for figure in figures
        ):
            figures.append(FigureRegion(box, url))
    for image in images:
        if image.width < MIN_FIGURE_WIDTH or image.height < MIN_FIGURE_HEIGHT:
            continue
        overlap = max((image.covered_by(figure.box) for figure in figures), default=0.0)
        inside = sum(figure.box.covered_by(image) >= 0.8 for figure in figures)
        if overlap < 0.5 and not inside:
            figures.append(FigureRegion(image, None))
    return figures


def _read_figures(
    document: pdfium.PdfDocument,
    raw: _RawPage,
    ocr: OcrEngine,
    images_dir: Path | None,
    readings: dict[int, _Reading],
    latest: datetime.date | None,
) -> tuple[list[Block], int]:
    page = document[raw.number - 1]
    try:
        return _read_page_figures(page, raw, ocr, images_dir, readings, latest)
    finally:
        page.close()


def _read_page_figures(
    page: pdfium.PdfPage,
    raw: _RawPage,
    ocr: OcrEngine,
    images_dir: Path | None,
    readings: dict[int, _Reading],
    latest: datetime.date | None,
) -> tuple[list[Block], int]:
    rendered: Image = page.render(scale=RENDER_SCALE, may_draw_forms=False).to_pil().convert("RGB")
    blocks: list[Block] = []
    skipped = 0
    for region in raw.figures:
        crop = _crop(rendered, region.box, raw.height)
        if crop is None:
            skipped += 1
            continue
        lines = ocr.recognize(crop)
        letters = sum(char.isalpha() for line in lines for char in line.text)
        if region.source_url is None and letters < MIN_UNLINKED_LETTERS:
            skipped += 1
            continue
        name = None
        if images_dir is not None:
            name = f"p{raw.number:03d}-{len(blocks) + 1:02d}.jpg"
            images_dir.mkdir(parents=True, exist_ok=True)
            crop.save(images_dir / name, quality=80, optimize=True)
        block = Block(
            kind="figure",
            box=region.box,
            text="\n".join(line.text for line in lines),
            links=[region.source_url] if region.source_url else [],
            ocr_confidence=round(statistics.fmean(line.confidence for line in lines), 3) if lines else None,
            image_file=name,
        )
        rereads = _reread_dates(page, region, lines, ocr, latest)
        readings[id(block)] = _Reading(lines, rereads)
        blocks.append(block)
    return blocks, skipped


def _reread_dates(
    page: pdfium.PdfPage, region: FigureRegion, lines: list[OcrLine], ocr: OcrEngine, latest: datetime.date | None
) -> list[list[str]]:
    """Read small date lines again at other resolutions, and more often when readings differ.

    One wrong digit still makes a valid date, so a single reading cannot be trusted.
    Post ids already encode the exact time, so linked posts skip this unless the picture
    disagrees with the link.
    """
    ordered = reading_order(lines)
    texts = [line.text for line in ordered]
    exact = x_status(region.source_url)[1]
    if exact is not None and link_settles_date(exact, texts, latest, region.source_url):
        return []
    rows = [index for index, text in enumerate(texts) if _DATE_LIKE.search(text)]
    if not rows:
        return []
    results = [publication(texts, region.source_url, latest)]
    rereads: list[list[str]] = []
    for scale, contrast in DATE_READINGS:
        reread = list(texts)
        for index in rows:
            reread[index] = _read_closer(page, region.box, ordered[index], ocr, scale, contrast) or texts[index]
        rereads.append(reread)
        results.append(publication(reread, region.source_url, latest))
        if len(rereads) >= MIN_DATE_READINGS and settled(results):
            break
    return rereads


def _read_closer(page: pdfium.PdfPage, box: Box, line: OcrLine, ocr: OcrEngine, scale: int, contrast: bool) -> str:
    width, height = page.get_size()
    padding = 0.6 * line.height
    top = box.top - max(0.0, line.top - padding) * box.height
    bottom = box.top - min(1.0, line.top + line.height + padding) * box.height
    margins = (max(0.0, box.left), max(0.0, bottom), max(0.0, width - box.right), max(0.0, height - top))
    strip = page.render(scale=scale, crop=margins, may_draw_forms=False).to_pil().convert("L")
    # Vision misses text that touches the border, and datelines are often pale gray.
    framed = ImageOps.expand(strip, border=20, fill=255)
    if contrast:
        framed = ImageOps.autocontrast(framed, cutoff=1)
    return " ".join(found.text for found in reading_order(ocr.recognize(framed.convert("RGB"))))


def _page_links(pages: Sequence[_RawPage]) -> Iterator[str]:
    for page in pages:
        yield from (figure.source_url for figure in page.figures if figure.source_url)
        yield from (url for line in page.lines for url in line.links)
        yield from page.unplaced_links


def latest_quote(links: Iterable[str], saved: datetime.date | None) -> datetime.date | None:
    """The last day the document can quote, so that a misread "05/05" cannot pass for "05/03".

    A publication that follows the news links to posts and articles up to its last day, and
    is saved weeks later. Links with a date in them tell that day, unless the most recent ones
    are too few to show that the document kept following the news until then.
    """
    limit = saved or datetime.datetime.now(tz=datetime.UTC).date()
    days = []
    for link in links:
        posted_at = x_status(link)[1]
        day = posted_at.date() if posted_at else url_date(link, limit)[1]
        if day is not None and day <= limit:
            days.append(day)
    last = max(days, default=None)
    if last is None or sum((last - day).days <= NEWS_WINDOW for day in days) < MIN_DATED_LINKS:
        return saved
    return min(limit, last + datetime.timedelta(days=1))


def _document_date(document: pdfium.PdfDocument) -> datetime.date | None:
    """The day the PDF was last saved: whatever it quotes was published before that."""
    metadata = document.get_metadata_dict()
    days = []
    for key in ("CreationDate", "ModDate"):
        match = re.match(r"D:(\d{4})(\d{2})(\d{2})", metadata.get(key, ""))
        if match:
            with contextlib.suppress(ValueError):
                days.append(datetime.date(int(match[1]), int(match[2]), int(match[3])))
    return max(days) if days else None


def _crop(rendered: Image, box: Box, page_height: float) -> Image | None:
    left = max(0, round(box.left * RENDER_SCALE))
    top = max(0, round((page_height - box.top) * RENDER_SCALE))
    right = min(rendered.width, round(box.right * RENDER_SCALE))
    bottom = min(rendered.height, round((page_height - box.bottom) * RENDER_SCALE))
    if right - left < 16 or bottom - top < 16:
        return None
    return rendered.crop((left, top, right, bottom))


# --- layout ---------------------------------------------------------------


def _body_size(pages: Iterable[_RawPage]) -> float:
    weights: Counter[float] = Counter()
    for page in pages:
        for line in page.lines:
            weights[round(line.size * 2) / 2] += len(line.text)
    return weights.most_common(1)[0][0] if weights else 12.0


def _margin_key(text: str) -> str:
    """Ignore page numbers and their side, since facing pages mirror the footer."""
    return " ".join(_WORD.findall(text.lower()))


def _repeated_margin_text(pages: Iterable[_RawPage]) -> set[str]:
    counts = Counter(key for page in pages for key in {_margin_key(line.text) for line in page.margin_lines})
    return {key for key, count in counts.items() if count >= 2}


def _is_running_text(text: str, repeated: set[str], page_number: int) -> bool:
    if _margin_key(text) in repeated or re.fullmatch(r"\W*\d{1,4}\W*", text):
        return True
    return len(text) <= 100 and re.search(rf"^{page_number}\b|\b{page_number}$", text) is not None


def _without_page_tabs(lines: list[TextLine], page: _RawPage, body_size: float) -> list[TextLine]:
    """Remove the big chapter numbers printed as tabs on the page edge."""
    edge = 0.1 * page.width
    return [
        line
        for line in lines
        if not (
            re.fullmatch(r"\d{1,2}", line.text)
            and line.size > 1.6 * body_size
            and (line.box.right < edge or line.box.left > page.width - edge)
        )
    ]


def _merge_drop_caps(lines: list[TextLine], body_size: float, vocabulary: Counter[str]) -> list[TextLine]:
    merged = list(lines)
    for cap in lines:
        if len(cap.text) != 1 or not cap.text.isupper() or cap.size < 1.6 * body_size:
            continue
        neighbors = [
            line
            for line in merged
            if line is not cap
            and -2 <= line.box.left - cap.box.right <= 1.2 * body_size
            and cap.box.bottom - body_size <= line.box.middle <= cap.box.top
            and line.size < cap.size
        ]
        if not neighbors:
            continue
        first = max(neighbors, key=lambda line: line.box.top)
        separator = _drop_cap_separator(cap.text, first.text, vocabulary)
        first.text = f"{cap.text}{separator}{first.text}"
        first.box = Box(cap.box.left, first.box.bottom, first.box.right, first.box.top)
        merged.remove(cap)
    return merged


def _drop_cap_separator(capital: str, following: str, vocabulary: Counter[str]) -> str:
    """A drop cap is either a word of its own ("O início") or its first letter ("Quando")."""
    match = _WORD.match(following)
    if match is None:
        return " " if following[:1].isalnum() else ""
    word = match[0].lower()
    joined = vocabulary[capital.lower() + word]
    alone = vocabulary[word] - 1
    if capital not in _SINGLE_LETTER_WORDS:
        return ""
    return "" if joined > alone else " "


def order_items[T: Placed](items: Sequence[T]) -> list[T]:
    """Column-aware reading order.

    Find the vertical gutter crossed by the least content, read each side in full,
    and let the few items that do cross it (titles, wide pictures) split the page
    into bands. Recursion handles three or more columns.
    """
    if len(items) < 2:
        return list(items)
    gutter = _find_gutter(items)
    if gutter is None:
        return sorted(items, key=lambda item: (-item.box.top, item.box.left))
    crossing = sorted((item for item in items if _crosses(item.box, gutter)), key=lambda item: -item.box.middle)
    remaining = [item for item in items if not _crosses(item.box, gutter)]
    ordered: list[T] = []
    for divider in [*crossing, None]:
        band = [item for item in remaining if divider is None or item.box.middle > divider.box.middle]
        remaining = [item for item in remaining if item not in band]
        ordered.extend(order_items([item for item in band if item.box.right <= gutter + 2]))
        ordered.extend(order_items([item for item in band if item.box.right > gutter + 2]))
        if divider is not None:
            ordered.append(divider)
    return ordered


def _crosses(box: Box, x: float) -> bool:
    return box.left < x - 2 and box.right > x + 2


def _find_gutter(items: Sequence[Placed]) -> float | None:
    total = sum(item.box.height for item in items)
    region_width = max(item.box.right for item in items) - min(item.box.left for item in items)
    best: tuple[float, float, float] | None = None
    for x in sorted({round(item.box.left - 1, 1) for item in items}):
        crossing = [item for item in items if _crosses(item.box, x)]
        left = [item for item in items if item not in crossing and item.box.right <= x + 2]
        right = [item for item in items if item not in crossing and item.box.right > x + 2]
        if not left or not right:
            continue
        crossed = sum(item.box.height for item in crossing)
        if crossed > 0.3 * total:
            continue
        if min(_span(left), _span(right)) < 0.15 * region_width or not _side_by_side(left, right):
            continue
        balance = min(sum(item.box.height for item in left), sum(item.box.height for item in right))
        score = (crossed, -balance, x)
        if best is None or score < best:
            best = score
    return best[2] if best else None


def _span(items: Sequence[Placed]) -> float:
    return max(item.box.right for item in items) - min(item.box.left for item in items)


def _side_by_side(left: Sequence[Placed], right: Sequence[Placed]) -> bool:
    top = min(max(item.box.top for item in left), max(item.box.top for item in right))
    bottom = max(min(item.box.bottom for item in left), min(item.box.bottom for item in right))
    return top > bottom


def _page_blocks(lines: list[TextLine], figures: list[Block], body_size: float) -> list[Block]:
    """Sideways text sits outside the columns: large titles come first, credits last."""
    sideways = [_text_block([line], body_size) for line in lines if line.rotated]
    titles = [block for block in sideways if block.kind == "heading"]
    credits = [block for block in sideways if block.kind != "heading"]
    return [*titles, *_column_blocks([line for line in lines if not line.rotated], figures, body_size), *credits]


def _column_blocks(lines: list[TextLine], figures: list[Block], body_size: float) -> list[Block]:
    items: list[TextLine | Block] = [*lines, *figures]
    blocks: list[Block] = []
    group: list[TextLine] = []
    for item in order_items(items):
        if isinstance(item, TextLine) and (not group or _continues(group, item)):
            group.append(item)
            continue
        if group:
            blocks.append(_text_block(group, body_size))
            group = []
        if isinstance(item, TextLine):
            group = [item]
        else:
            blocks.append(item)
    if group:
        blocks.append(_text_block(group, body_size))
    return _join_across_columns(blocks)


def _join_across_columns(blocks: list[Block]) -> list[Block]:
    """Rejoin a sentence that a column change split into two paragraphs."""
    joined: list[Block] = []
    for block in blocks:
        previous = joined[-1] if joined else None
        if (
            previous is not None
            and previous.kind == block.kind == "text"
            and block.box.left > previous.box.left + 0.5 * previous.box.width
            and re.match(r"[a-zà-ÿ]", block.text)
            and (previous.hyphenated or not re.search(r"[.!?:;”\"]$", previous.text))
        ):
            previous.text = f"{previous.text}{'' if previous.hyphenated else ' '}{block.text}"
            previous.links = list(dict.fromkeys([*previous.links, *block.links]))
            previous.hyphenated = block.hyphenated
            continue
        joined.append(block)
    return joined


def _continues(group: list[TextLine], line: TextLine) -> bool:
    previous = group[-1]
    if max(previous.size, line.size) > 1.2 * min(previous.size, line.size):
        return False
    gap = previous.box.bottom - line.box.top
    if not -0.9 * line.size <= gap <= 0.35 * line.size:
        return False
    overlap = min(previous.box.right, line.box.right) - max(previous.box.left, line.box.left)
    if overlap <= 0:
        return False
    column_left = min(item.box.left for item in group)
    indented = line.box.left - column_left > 0.6 * line.size
    return not (indented and re.search(r"[.!?:”\"]$", previous.text))


def _text_block(group: list[TextLine], body_size: float) -> Block:
    box = group[0].box
    text = ""
    for index, line in enumerate(group):
        box = box.union(line.box)
        joined = index > 0 and (group[index - 1].hyphenated or _soft_break(text, line.text))
        if index > 0 and not group[index - 1].hyphenated and joined:
            text = text[:-1]
        text = f"{text}{'' if joined or not text else ' '}{line.text}"
    links = list(dict.fromkeys(url for line in group for url in line.links))
    size = statistics.median(line.size for line in group)
    is_heading = size >= 1.22 * body_size and len(text) <= 160 and any(char.isalpha() for char in text)
    level = 0
    if is_heading:
        level = 1 if size >= 2.6 * body_size else 2
    return Block(
        kind="heading" if is_heading else "text",
        box=box,
        text=text,
        level=level,
        links=links,
        hyphenated=group[-1].hyphenated,
    )


def _soft_break(text: str, following: str) -> bool:
    return bool(re.search(r"[a-zà-ÿ]-$", text) and re.match(r"[a-zà-ÿ]", following))
