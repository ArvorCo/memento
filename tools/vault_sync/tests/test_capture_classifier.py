from __future__ import annotations

import datetime
import unittest

from tools.vault_sync.capture_classifier import (
    FACEBOOK_POST,
    IMAGE,
    NEWS_ARTICLE,
    OFFICIAL_SOURCE,
    VIDEO,
    X_POST,
    classify_capture,
    kind_from_host,
    press_name,
    source_host,
    x_status,
)
from tools.vault_sync.ocr import OcrLine


def layout(*rows: tuple[str, float]) -> list[OcrLine]:
    """Stack lines top to bottom; the number is the type size as advance per character."""
    lines = []
    top = 0.02
    for text, advance in rows:
        lines.append(OcrLine(text, 1.0, 0.03, round(top, 4), round(advance * len(text), 4), 0.05))
        top += 0.06
    return lines


class SourceTests(unittest.TestCase):
    def test_host_is_normalized(self) -> None:
        self.assertEqual(source_host("https://www1.folha.uol.com.br/poder/x.shtml"), "folha.uol.com.br")
        self.assertIsNone(source_host(None))

    def test_kind_follows_the_domain(self) -> None:
        self.assertEqual(kind_from_host("twitter.com"), X_POST)
        self.assertEqual(kind_from_host("x.com"), X_POST)
        self.assertEqual(kind_from_host("youtu.be"), VIDEO)
        self.assertEqual(kind_from_host("facebook.com"), FACEBOOK_POST)
        self.assertEqual(kind_from_host("in.gov.br"), OFFICIAL_SOURCE)
        self.assertEqual(kind_from_host("stf.jus.br"), OFFICIAL_SOURCE)
        self.assertEqual(kind_from_host("oglobo.globo.com"), NEWS_ARTICLE)

    def test_host_containing_x_is_not_x(self) -> None:
        self.assertEqual(kind_from_host("netflix.com"), NEWS_ARTICLE)

    def test_status_id_encodes_the_exact_time(self) -> None:
        handle, published = x_status("https://twitter.com/ASachsida/status/1608883391612727296?s=20")
        self.assertEqual(handle, "ASachsida")
        assert published is not None
        self.assertEqual(
            published.replace(microsecond=0), datetime.datetime(2022, 12, 30, 17, 51, 6, tzinfo=datetime.UTC)
        )

    def test_profile_and_reserved_paths(self) -> None:
        self.assertEqual(x_status("https://x.com/someone"), ("someone", None))
        self.assertEqual(x_status("https://x.com/i/status/1608883391612727296")[0], None)
        self.assertEqual(x_status("https://oglobo.globo.com/a/status/1"), (None, None))


class ClassificationTests(unittest.TestCase):
    def test_post_reads_author_handle_and_drops_metrics(self) -> None:
        capture = classify_capture(
            layout(
                ("Adolfo Sachsida • @ASachsida · 30 de dez de 2022", 0.015),
                ("Em resposta a @felipeneto", 0.015),
                ("Você está ERRADO.", 0.015),
                ("2,8 mi", 0.015),
                ("8.579 76,4 mil", 0.015),
            ),
            "https://twitter.com/ASachsida/status/1608883391612727296",
        )
        self.assertEqual((capture.kind, capture.basis), (X_POST, "link+ocr"))
        self.assertEqual((capture.handle, capture.author), ("ASachsida", "Adolfo Sachsida"))
        self.assertEqual(capture.date_basis, "x_status_id")
        self.assertIn("Você está ERRADO.", capture.body)
        self.assertNotIn("8.579", capture.body)

    def test_post_without_link_is_recognized_by_the_picture(self) -> None:
        capture = classify_capture(
            layout(
                ("Kim D. Paim", 0.015),
                ("@kimpaim", 0.015),
                ("Texto do post", 0.015),
                ("2:32 PM · 2 de jan de 2023", 0.015),
            ),
            None,
        )
        self.assertEqual((capture.kind, capture.basis), (X_POST, "ocr"))
        self.assertEqual((capture.handle, capture.published_at), ("kimpaim", "2023-01-02T14:32"))

    def test_post_picture_wins_over_a_news_link(self) -> None:
        capture = classify_capture(
            layout(("Fulano @fulano · 3 h", 0.015), ("Olhem isso", 0.015), ("Mostrar esta sequência", 0.015)),
            "https://veja.abril.com.br/politica/uma-noticia-qualquer-aqui/",
        )
        self.assertEqual((capture.kind, capture.link_kind), (X_POST, NEWS_ARTICLE))

    def test_article_headline_matches_the_url_words(self) -> None:
        capture = classify_capture(
            layout(
                ("METRÓPOLES", 0.037),
                ("DF: gasolina sobe e chega a R$", 0.030),
                ("6,30 no primeiro dia do ano", 0.031),
                ("Preço da gasolina pode variar mais de R$ 1", 0.016),
                ("01/01/2023 15:23, atualizado 01/01/2023 15:30", 0.015),
            ),
            "https://www.metropoles.com/df/df-gasolina-sobe-e-chega-a-r-630-no-primeiro-dia-do-ano",
        )
        self.assertEqual((capture.kind, capture.outlet), (NEWS_ARTICLE, "Metrópoles"))
        self.assertEqual(capture.title, "DF: gasolina sobe e chega a R$ 6,30 no primeiro dia do ano")
        self.assertEqual((capture.published_at, capture.date_basis), ("2023-01-01T15:23", "ocr"))
        self.assertNotIn("METRÓPOLES", capture.body)

    def test_headline_continues_past_the_words_kept_in_the_url(self) -> None:
        capture = classify_capture(
            layout(
                ("**** Cassação de Deltan: especialistas avaliam que decisão do TSE está de", 0.030),
                ("acordo com a Lei da Ficha Limpa", 0.030),
                ("advogados ouvidos pelo jornal não veem mudança", 0.016),
                ("17/05/2023 | 01h29", 0.015),
            ),
            "https://www.estadao.com.br/politica/cassacao-deltan-especialistas-decisao-tse/",
        )
        self.assertEqual(
            capture.title,
            "Cassação de Deltan: especialistas avaliam que decisão do TSE está de acordo com a Lei da Ficha Limpa",
        )
        self.assertTrue(capture.body.startswith("advogados ouvidos"))

    def test_article_without_link_needs_press_evidence(self) -> None:
        rows = (
            ("Filho de Zé Dirceu será o líder do PT", 0.024),
            ("Bancada petista se reuniu nesta quinta em formato híbrido", 0.014),
        )
        self.assertEqual(classify_capture(layout(*rows), None).kind, IMAGE)
        capture = classify_capture(layout(("veja", 0.03), *rows), None)
        self.assertEqual((capture.kind, capture.basis, capture.outlet), (NEWS_ARTICLE, "ocr", "Veja"))

    def test_misread_masthead_is_still_recognized(self) -> None:
        self.assertEqual(press_name(layout(("IlETRÓPOLES", 0.03))), "Metrópoles")
        self.assertIsNone(press_name(layout(("Petrópolis vai receber obras", 0.03))))

    def test_date_falls_back_to_the_url_and_rejects_the_future(self) -> None:
        url = "https://oglobo.globo.com/politica/noticia/2023/01/uma-noticia-com-titulo-longo.ghtml"
        capture = classify_capture(layout(("Uma notícia com título longo", 0.03), ("06/01/2943 04h00", 0.015)), url)
        self.assertEqual((capture.published_at, capture.date_basis), ("2023-01", "url"))
        future = classify_capture(layout(("Uma notícia com título longo", 0.03), ("06/01/2093 04h00", 0.015)), url)
        self.assertEqual(future.published_at, "2023-01")

    def test_empty_ocr_keeps_the_citation(self) -> None:
        capture = classify_capture([], "https://www.youtube.com/watch?v=abc")
        self.assertEqual((capture.kind, capture.source_host, capture.body), (VIDEO, "youtube.com", ""))

    def test_post_link_that_lost_digits_does_not_date_the_post(self) -> None:
        url = "https://x.com/saritacoelho/status/1851410123450667"
        lines = [("Sarita Coelho", 0.05), ("@saritacoelho", 0.05), ("Texto do post", 0.05)]
        undated = classify_capture(layout(*lines), url)
        self.assertEqual((undated.kind, undated.published_at, undated.date_basis), ("x_post", None, None))
        dated = classify_capture(layout(*lines, ("9:46 PM · 29 de out de 2024", 0.05)), url)
        self.assertEqual((dated.published_at, dated.date_basis), ("2024-10-29T21:46", "ocr"))

    def test_encyclopedia_dates_are_not_publication_dates(self) -> None:
        lines = layout(("Eugênio Gudin", 0.1), ("Rio de Janeiro, 24 de outubro de 1986", 0.05))
        capture = classify_capture(lines, "https://pt.wikipedia.org/wiki/Eug%C3%AAnio_Gudin")
        self.assertIsNone(capture.published_at)


if __name__ == "__main__":
    unittest.main()
