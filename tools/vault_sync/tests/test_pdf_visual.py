from __future__ import annotations

import ctypes
import datetime
import tempfile
import unittest
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image, ImageDraw
from pypdf import PdfReader, PdfWriter
from pypdf.annotations import Link
from tools.vault_sync.config import DocumentImportConfig, VaultConfig
from tools.vault_sync.document_converter import ConversionOptions
from tools.vault_sync.document_import import import_documents
from tools.vault_sync.ocr import CachedOcr, OcrLine, parse_tesseract_tsv
from tools.vault_sync.pdf_visual import (
    Box,
    TextLine,
    _drop_cap_separator,
    _is_highlighted_prose,
    extract_pdf,
    latest_quote,
    order_items,
    render_pdf_markdown,
)

ARTICLE_URL = "https://example.com/2023/01/cidade-inaugura-ponte-nova"
POST_URL = "https://twitter.com/ASachsida/status/1608883391612727296"
RED, BLUE = (200, 30, 30), (30, 30, 200)
Matrix = tuple[float, float, float, float, float, float]


@dataclass
class Item:
    name: str
    box: Box


class FakeOcr:
    """Answer by the picture's color, so tests know which crop reached the engine."""

    name = "fake"

    def __init__(self) -> None:
        self.calls = 0

    def recognize(self, image: Image.Image) -> list[OcrLine]:
        self.calls += 1
        red, _, blue = image.resize((1, 1)).tobytes()
        if red > blue:
            return [
                OcrLine("Cidade inaugura ponte nova", 1.0, 0.0, 0.1, 0.9, 0.1),
                OcrLine("Obra custou mais do que o previsto no edital", 0.9, 0.0, 0.4, 0.7, 0.06),
            ]
        return [
            OcrLine("Adolfo Sachsida @ASachsida · 30 de dez de 2022", 1.0, 0.0, 0.1, 0.9, 0.06),
            OcrLine("Texto do post", 1.0, 0.0, 0.3, 0.3, 0.06),
        ]


class FlatPageOcr:
    """A 600 x 800 page with two columns, one framed post, and one linked article."""

    name = "flat"
    page = (
        ("Resto da frase com palavras inteiras aqui.", 60, 60, 220),
        ("O jornal contou a historia da ponte e disse que os inte", 60, 74, 220),
        ("ressados estavam satisfeitos. Fim. Segunda coluna segue", 60, 88, 500),
        ("Outra linha da segunda coluna com interessados nela.", 340, 60, 220),
        ("Mais texto desta mesma coluna.", 340, 74, 220),
        ("12 : : Economia", 60, 775, 80),
        ("•", 300, 700, 5),
    )

    def recognize(self, image: Image.Image) -> list[OcrLine]:
        width, height = image.size
        if (width, height) == (2400, 3200):
            return [
                OcrLine(text, 0.9, left / 600, top / 800, line_width / 600, 12 / 800)
                for text, left, top, line_width in self.page
            ]
        if height < 100:
            text = "ressados estavam satisfeitos. Fim." if width > 1000 else "Segunda coluna segue"
            return [OcrLine(text, 0.9, 0.02, 0.2, 0.9, 0.6)]
        red, _, blue = image.resize((1, 1)).tobytes()
        text = "Fulano de Tal @fulano diz que choveu" if blue > red else "Cidade inaugura ponte nova"
        return [OcrLine(text, 1.0, 0.0, 0.1, 0.9, 0.1)]


def build_flat_pdf(path: Path) -> None:
    """Everything, prose included, is a single bitmap. One picture lost its link."""
    bitmap = Image.new("RGB", (1200, 1600), "white")
    draw = ImageDraw.Draw(bitmap)
    draw.rectangle((120, 400, 560, 700), fill=(170, 170, 255), outline=(225, 40, 40), width=3)
    draw.rectangle((680, 400, 1120, 700), fill=(255, 170, 170), outline=(225, 40, 40), width=3)
    document = pdfium.PdfDocument.new()
    page = document.new_page(600, 800)
    picture = pdfium.PdfImage.new(document)
    picture.set_bitmap(pdfium.PdfBitmap.from_pil(bitmap))
    picture.set_matrix(pdfium.PdfMatrix().scale(600, 800))
    page.insert_obj(picture)
    page.gen_content()
    plain = path.with_suffix(".plain.pdf")
    document.save(plain)
    document.close()
    writer = PdfWriter(clone_from=PdfReader(plain))
    writer.add_annotation(0, Link(rect=(340, 450, 560, 600), url=ARTICLE_URL))
    writer.write(path)


def add_text(document: pdfium.PdfDocument, page: pdfium.PdfPage, text: str, size: float, matrix: Matrix) -> None:
    item = pdfium_c.FPDFPageObj_NewTextObj(document.raw, b"Helvetica", size)
    buffer = ctypes.create_string_buffer((text + "\0").encode("utf-16-le"))
    pdfium_c.FPDFText_SetText(item, ctypes.cast(buffer, pdfium_c.FPDF_WIDESTRING))
    pdfium_c.FPDFPageObj_Transform(item, *matrix)
    pdfium_c.FPDFPage_InsertObject(page.raw, item)


def build_pdf(path: Path, background_tiles: int = 0) -> None:
    """``background_tiles`` splits the background into overlapping strips, as some exporters do."""
    document = pdfium.PdfDocument.new()
    page = document.new_page(600, 800)
    for index in range(background_tiles):
        height = 800 / background_tiles
        tile = pdfium.PdfImage.new(document)
        tile.set_bitmap(pdfium.PdfBitmap.from_pil(Image.new("RGB", (600, 100), (235, 238, 230))))
        tile.set_matrix(pdfium.PdfMatrix().scale(602, height + 10).translate(-1, index * height - 5))
        page.insert_obj(tile)
    texts = [
        ("Capitulo Um", 60, 740, 30),
        ("Primeiro comentario da coluna esquerda.", 60, 690, 10),
        ("Comentario final da esquerda.", 60, 300, 10),
        ("Comentario da coluna direita.", 320, 690, 10),
        ("Leia o documento completo aqui.", 320, 300, 10),
    ]
    for text, x, y, size in texts:
        add_text(document, page, text, size, (1, 0, 0, 1, x, y))
    for color, x in ((RED, 60), (BLUE, 320)):
        picture = pdfium.PdfImage.new(document)
        picture.set_bitmap(pdfium.PdfBitmap.from_pil(Image.new("RGB", (230, 120), color)))
        picture.set_matrix(pdfium.PdfMatrix().scale(230, 120).translate(x, 500))
        page.insert_obj(picture)
    page.gen_content()
    plain = path.with_suffix(".plain.pdf")
    document.save(plain)
    document.close()

    writer = PdfWriter(clone_from=PdfReader(plain))
    for url, rectangle in (
        (ARTICLE_URL, (58, 498, 292, 622)),
        (POST_URL, (318, 498, 552, 622)),
        ("https://example.com/doc", (318, 296, 470, 312)),
    ):
        writer.add_annotation(0, Link(rect=rectangle, url=url))
    writer.write(path)


class PdfVisualTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.pdf = self.root / "source" / "report.pdf"
        self.pdf.parent.mkdir()
        build_pdf(self.pdf)

    def test_blocks_follow_the_columns_and_keep_their_sources(self) -> None:
        content = extract_pdf(self.pdf, ocr=FakeOcr(), images_dir=self.root / "images")
        blocks = content.pages[0].blocks

        self.assertEqual(
            [block.kind for block in blocks], ["heading", "text", "figure", "text", "text", "figure", "text"]
        )
        article, post = (block.capture for block in blocks if block.capture)
        self.assertEqual((article.kind, article.source_url), ("news_article", ARTICLE_URL))
        self.assertEqual(article.title, "Cidade inaugura ponte nova")
        self.assertEqual((post.kind, post.handle, post.source_url), ("x_post", "ASachsida", POST_URL))
        self.assertEqual(content.source_links, 3)
        self.assertEqual(len(list((self.root / "images").glob("*.jpg"))), 2)

    def test_link_over_prose_stays_with_the_prose(self) -> None:
        content = extract_pdf(self.pdf, ocr=FakeOcr())
        linked = [block for block in content.pages[0].blocks if block.links]
        self.assertEqual(
            [(block.text, block.links) for block in linked],
            [("Leia o documento completo aqui.", ["https://example.com/doc"])],
        )

    def test_markdown_separates_prose_from_quoted_screenshots(self) -> None:
        markdown = render_pdf_markdown(extract_pdf(self.pdf, ocr=FakeOcr()))
        self.assertIn("\nPrimeiro comentario da coluna esquerda.\n", markdown)
        self.assertIn("> **Screenshot: news article** · example.com · 2023-01", markdown)
        self.assertIn(f"> Source: <{POST_URL}>", markdown)

    def test_background_cut_into_pieces_is_not_taken_for_pictures(self) -> None:
        path = self.root / "tiled.pdf"
        build_pdf(path, background_tiles=8)
        tiled = extract_pdf(path, ocr=FakeOcr()).pages[0].blocks
        whole = extract_pdf(self.pdf, ocr=FakeOcr()).pages[0].blocks
        self.assertEqual([(block.kind, block.text) for block in tiled], [(block.kind, block.text) for block in whole])

    def test_marker_colors_behind_prose_are_not_a_picture(self) -> None:
        lines = [TextLine("Trecho grifado", Box(60, y, 280, y + 12), 12, "") for y in range(300, 405, 15)]
        self.assertTrue(_is_highlighted_prose(Box(55, 295, 285, 410), lines))
        self.assertFalse(_is_highlighted_prose(Box(55, 295, 285, 700), lines))
        self.assertFalse(_is_highlighted_prose(Box(320, 295, 560, 410), lines))

    def test_page_without_text_layer_still_separates_prose_from_pictures(self) -> None:
        path = self.root / "flat.pdf"
        build_flat_pdf(path)
        blocks = extract_pdf(path, ocr=FlatPageOcr()).pages[0].blocks
        captures = [block.capture for block in blocks if block.capture]
        self.assertEqual(
            [(capture.kind, capture.source_url) for capture in captures],
            [("image", None), ("news_article", ARTICLE_URL)],
        )
        prose = " ".join(block.text for block in blocks if block.kind != "figure")
        self.assertIn("disse que os interessados estavam satisfeitos. Fim.", prose)
        self.assertIn("Mais texto desta mesma coluna. Segunda coluna segue", prose)
        self.assertNotIn("•", prose)
        self.assertEqual({block.kind for block in blocks}, {"text", "figure"})

    def test_sideways_text_reads_along_its_own_direction(self) -> None:
        path = self.root / "sideways.pdf"
        document = pdfium.PdfDocument.new()
        page = document.new_page(600, 800)
        add_text(document, page, "Texto normal da pagina com tamanho comum.", 10, (1, 0, 0, 1, 60, 600))
        add_text(document, page, "Subindo a pagina", 10, (0, 1, -1, 0, 30, 100))
        add_text(document, page, "Descendo a pagina", 10, (0, -1, 1, 0, 570, 700))
        page.gen_content()
        document.save(path)
        document.close()

        texts = [block.text for block in extract_pdf(path, ocr=None).pages[0].blocks]
        self.assertEqual(texts[0], "Texto normal da pagina com tamanho comum.")
        self.assertEqual(set(texts[1:]), {"Subindo a pagina", "Descendo a pagina"})

    def test_without_ocr_only_prose_is_returned(self) -> None:
        content = extract_pdf(self.pdf, ocr=None)
        self.assertNotIn("figure", {block.kind for block in content.pages[0].blocks})

    def test_importer_reconverts_when_visual_mode_changes(self) -> None:
        config = DocumentImportConfig(
            name="docs",
            enabled=True,
            source=self.pdf.parent,
            destination=Path("docs"),
            manifest=self.root / "manifest.json",
            include_extensions={".pdf"},
            exclude_dirs=set(),
            preserve_raw=False,
            raw_destination=None,
            delete_removed=True,
            tags=["docs"],
            max_file_bytes=10_000_000,
        )
        (self.pdf.parent / "report.plain.pdf").unlink()
        vault = VaultConfig(self.root / "vault", self.root / "state")
        self.assertEqual(import_documents(vault, config).imported, 1)
        self.assertEqual(import_documents(vault, config).skipped, 1)
        config.conversion = ConversionOptions(pdf_visuals=True, ocr_cache_dir=self.root / "cache")
        with mock.patch("tools.vault_sync.document_converter.select_ocr_engine", return_value=FakeOcr()):
            self.assertEqual(import_documents(vault, config).updated, 1)
            self.assertEqual(import_documents(vault, config).skipped, 1)
        note = (vault.root / "docs/report.pdf.md").read_text(encoding="utf-8")
        self.assertIn('memento_converter: "pdf-visual+fake"', note)
        self.assertIn(ARTICLE_URL, note)


class LayoutTests(unittest.TestCase):
    def test_wide_items_split_columns_into_bands(self) -> None:
        items = [
            Item("right-2", Box(320, 100, 550, 180)),
            Item("wide", Box(60, 390, 550, 420)),
            Item("left-1", Box(60, 500, 290, 700)),
            Item("right-1", Box(320, 450, 550, 700)),
            Item("left-2", Box(60, 100, 290, 380)),
        ]
        self.assertEqual([item.name for item in order_items(items)], ["left-1", "right-1", "wide", "left-2", "right-2"])

    def test_three_columns(self) -> None:
        items = [
            Item(f"{column}{row}", Box(60 + 170 * column, 600 - 200 * row, 210 + 170 * column, 780 - 200 * row))
            for row in range(3)
            for column in range(3)
        ]
        names = [item.name for item in order_items(items)]
        self.assertEqual(names, ["00", "01", "02", "10", "11", "12", "20", "21", "22"])

    def test_single_column_reads_top_down(self) -> None:
        items = [Item("b", Box(60, 300, 500, 400)), Item("a", Box(60, 500, 200, 600))]
        self.assertEqual([item.name for item in order_items(items)], ["a", "b"])

    def test_drop_cap_uses_the_document_vocabulary(self) -> None:
        vocabulary = Counter({"quando": 4, "uando": 1, "início": 6, "assim": 5, "ssim": 1})
        self.assertEqual(_drop_cap_separator("Q", "uando as nossas", vocabulary), "")
        self.assertEqual(_drop_cap_separator("O", "início do governo", vocabulary), " ")
        self.assertEqual(_drop_cap_separator("A", "ssim como", vocabulary), "")


class LatestQuoteTests(unittest.TestCase):
    SAVED = datetime.date(2026, 5, 16)

    @staticmethod
    def posts(last: datetime.date, count: int) -> list[str]:
        noon = datetime.datetime.combine(last, datetime.time(12), tzinfo=datetime.UTC)
        moments = [noon - datetime.timedelta(days=index % 28) for index in range(count)]
        ids = [(int(moment.timestamp() * 1000) - 1288834974657) << 22 for moment in moments]
        return [f"https://x.com/fulano/status/{number}" for number in ids]

    def test_nothing_is_quoted_long_after_the_last_linked_post(self) -> None:
        links = self.posts(datetime.date(2026, 3, 31), 40)
        self.assertEqual(latest_quote(links, self.SAVED), datetime.date(2026, 4, 1))
        self.assertEqual(latest_quote(links, None), datetime.date(2026, 4, 1))
        article = "https://jornal.com.br/politica/2026/04/03/materia.html"
        self.assertEqual(latest_quote([*links, article], self.SAVED), datetime.date(2026, 4, 4))

    def test_few_or_isolated_links_do_not_limit_the_dates(self) -> None:
        few = self.posts(datetime.date(2026, 3, 31), 5)
        self.assertEqual(latest_quote(few, self.SAVED), self.SAVED)
        self.assertIsNone(latest_quote([], None))
        many = self.posts(datetime.date(2018, 10, 28), 40)
        recent = [f"https://jornal.com.br/2026/05/{day:02d}/materia.html" for day in (2, 9)]
        self.assertEqual(latest_quote([*many, *recent], self.SAVED), self.SAVED)

    def test_the_document_date_still_limits_misread_links(self) -> None:
        links = self.posts(datetime.date(2026, 5, 15), 40) + self.posts(datetime.date(2031, 1, 1), 40)
        self.assertEqual(latest_quote(links, self.SAVED), self.SAVED)


class OcrTests(unittest.TestCase):
    def test_cache_avoids_repeating_the_engine(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            engine = FakeOcr()
            cached = CachedOcr(engine, Path(tempdir))
            image = Image.new("RGB", (40, 20), RED)
            self.assertEqual(cached.recognize(image), cached.recognize(image))
            cached.recognize(Image.new("RGB", (40, 20), BLUE))
            self.assertEqual((engine.calls, cached.hits, cached.misses), (2, 1, 2))

    def test_tesseract_words_become_positioned_lines(self) -> None:
        header = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"
        rows = ["5\t1\t1\t1\t1\t1\t10\t20\t30\t10\t90\tOlá", "5\t1\t1\t1\t1\t2\t50\t20\t40\t12\t80\tmundo"]
        lines = parse_tesseract_tsv("\n".join([header, *rows]), 100, 200)
        self.assertEqual(lines, [OcrLine("Olá mundo", 0.85, 0.1, 0.1, 0.8, 0.06)])


if __name__ == "__main__":
    unittest.main()
