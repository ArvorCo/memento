from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tools.vault_sync.document_converter import _clean_pdf_pages, convert_document


class DocumentConverterTests(unittest.TestCase):
    def test_csv_conversion_preserves_rows_as_markdown_table(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            path = Path(tempdir) / "people.csv"
            path.write_text('name,role\nAda,"engineer|researcher"\n', encoding="utf-8")

            result = convert_document(path)

            self.assertEqual(result.converter, "python-csv")
            self.assertIn("| name | role |", result.markdown)
            self.assertIn(r"engineer\|researcher", result.markdown)

    def test_pdf_cleanup_removes_repeated_edges_and_dehyphenates_words(self) -> None:
        pages = [
            "Quarterly Report\ninter-\nnational results\n1",
            "Quarterly Report\nsecond page\n2",
            "Quarterly Report\nthird page\n3",
        ]

        cleaned = _clean_pdf_pages(pages)

        self.assertNotIn("Quarterly Report", "\n".join(cleaned))
        self.assertIn("international results", cleaned[0])

    def test_docx_conversion_uses_native_python_reader(self) -> None:
        from docx import Document

        with tempfile.TemporaryDirectory() as tempdir:
            path = Path(tempdir) / "plan.docx"
            document = Document()
            document.add_heading("Windows plan", level=1)
            document.add_paragraph("Named pipes keep the runtime local.")
            document.add_table(rows=1, cols=1).cell(0, 0).text = "Budget: 500"
            document.add_heading("Next project", level=2)
            document.save(path)

            result = convert_document(path)

            self.assertEqual(result.converter, "python-docx")
            self.assertIn("Windows plan", result.markdown)
            self.assertIn("Named pipes", result.markdown)
            self.assertLess(result.markdown.index("Budget: 500"), result.markdown.index("Next project"))

    def test_pptx_conversion_preserves_slide_text(self) -> None:
        from pptx import Presentation

        with tempfile.TemporaryDirectory() as tempdir:
            path = Path(tempdir) / "briefing.pptx"
            presentation = Presentation()
            slide = presentation.slides.add_slide(presentation.slide_layouts[1])
            slide.shapes.title.text = "Memento"
            slide.placeholders[1].text = "Local Windows memory"
            presentation.save(path)

            result = convert_document(path)

            self.assertEqual(result.converter, "python-pptx")
            self.assertIn("Local Windows memory", result.markdown)

    def test_xlsx_conversion_preserves_sheets_and_cells(self) -> None:
        from openpyxl import Workbook

        with tempfile.TemporaryDirectory() as tempdir:
            path = Path(tempdir) / "facts.xlsx"
            workbook = Workbook()
            worksheet = workbook.active
            worksheet.title = "Decisions"
            worksheet.append(["topic", "decision"])
            worksheet.append(["transport", "named pipe"])
            workbook.save(path)

            result = convert_document(path)

            self.assertEqual(result.converter, "openpyxl")
            self.assertIn("## Sheet: Decisions", result.markdown)
            self.assertIn("Sheet summary:", result.markdown)
            self.assertIn("| transport | named pipe |", result.markdown)

    def test_xlsx_detects_banner_title_and_computes_numeric_summary(self) -> None:
        from openpyxl import Workbook

        with tempfile.TemporaryDirectory() as tempdir:
            path = Path(tempdir) / "revenue.xlsx"
            workbook = Workbook()
            worksheet = workbook.active
            worksheet.title = "Q4"
            worksheet.append(["Arvor Revenue Report"])
            worksheet.append(["Month", "MRR", "Churn"])
            worksheet.append(["Oct", 10000, 2])
            worksheet.append(["Nov", 15000, 1])
            workbook.save(path)

            result = convert_document(path)

            self.assertIn("**Arvor Revenue Report**", result.markdown)
            self.assertIn("| Month | MRR | Churn |", result.markdown)
            self.assertIn("MRR: sum=25000", result.markdown)

    def test_eml_ics_and_srt_conversions_produce_structured_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            eml = Path(tempdir) / "notice.eml"
            eml.write_text(
                "Subject: Contract Addendum\n"
                "From: counsel@example.com\n"
                "To: leo@example.com\n"
                "Date: Wed, 23 Dec 2026 10:00:00 -0300\n\n"
                "Approved clause 4.2.\n",
                encoding="utf-8",
            )
            eml_res = convert_document(eml)
            self.assertEqual(eml_res.converter, "python-email")
            self.assertIn("# Contract Addendum", eml_res.markdown)
            self.assertIn("**From:** counsel@example.com", eml_res.markdown)
            self.assertIn("Approved clause 4.2.", eml_res.markdown)

            ics = Path(tempdir) / "meeting.ics"
            ics.write_text(
                "BEGIN:VCALENDAR\nBEGIN:VEVENT\nDTSTART:20261223T140000Z\n"
                "SUMMARY:Board Review\nLOCATION:Zoom\nEND:VEVENT\nEND:VCALENDAR\n",
                encoding="utf-8",
            )
            ics_res = convert_document(ics)
            self.assertEqual(ics_res.converter, "python-ics")
            self.assertIn("Board Review", ics_res.markdown)

            srt = Path(tempdir) / "call.srt"
            srt.write_text(
                "1\n00:00:05,000 --> 00:00:09,000\nWe decided to ship local search first.\n",
                encoding="utf-8",
            )
            srt_res = convert_document(srt)
            self.assertEqual(srt_res.converter, "python-subtitles")
            self.assertIn("[00:00:05] We decided to ship local search first.", srt_res.markdown)
