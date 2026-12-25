from __future__ import annotations

import datetime
import unittest
from dataclasses import replace

from tools.vault_sync.capture_dates import (
    CONFIRMED,
    DISPUTED,
    SINGLE_READING,
    UPDATED_ONLY,
    Publication,
    publication,
    settled,
    vote,
)

LATEST = datetime.date(2023, 4, 26)


def read(*texts: str, url: str | None = None) -> Publication:
    return publication(texts, url, LATEST)


class PrintedDateTests(unittest.TestCase):
    def test_datelines_of_real_outlets(self) -> None:
        cases = {
            "01/01/2023 16h37 - Atualizado há um mes": "2023-01-01T16:37",
            "01/01/2023 15:23, atualizado 01/01/2023 15:30": "2023-01-01T15:23",
            "01/01/2023 às 16:39 | Atualizado 01/01/2023 as 18:59": "2023-01-01T16:39",
            "18 de janeiro de 2023 | 21h42": "2023-01-18T21:42",
            "1° jan. 2023 as 20h32": "2023-01-01T20:32",
            "16.jan 2023 (segunda-feira) - 11h09": "2023-01-16T11:09",
            "01.01.23 18:30": "2023-01-01T18:30",
            "09/01/23 - 15h04 - Atualizado em 09/01/23 - 15h44": "2023-01-09T15:04",
            "10/01/2023 - 16H18": "2023-01-10T16:18",
            "SETEMBRO 20, 2022 - 13:28": "2022-09-20T13:28",
            "2:32 PM · 2 de jan de 2023": "2023-01-02T14:32",
            "12:06 AM - 6 de jan de 2023": "2023-01-06T00:06",
            "13/01/2023": "2023-01-13",
        }
        for text, expected in cases.items():
            with self.subTest(text):
                self.assertEqual(read(text).published_at, expected)

    def test_common_ocr_slips(self) -> None:
        cases = {
            "Por Gustavo Maia 27 lan 2023, 10h19": "2023-01-27T10:19",
            "8 jan 2023, 18001": "2023-01-08T18:01",
            "02/01/2023 13 16. atualizado 02/01/2023 16:33": "2023-01-02T13:16",
            "0б.01.23 19:38": "2023-01-06T19:38",
            "06/01/2023 | O6h00": "2023-01-06T06:00",
            "21 de janeiro de 2023103h00": "2023-01-21T03:00",
            "15.01.2316:39": "2023-01-15T16:39",
            "13 de saneiro de 2023": "2023-01-13",
            "U3/01/2023": "2023-01-03",
        }
        for text, expected in cases.items():
            with self.subTest(text):
                self.assertEqual(read(text).published_at, expected)

    def test_may_is_often_misread(self) -> None:
        for text in ("2 Malo 2022, 20h50", "2.mal.2022 (segunda-feira) - 20h50", "Publicado em 2 Mnio 2022, 20h50"):
            with self.subTest(text):
                self.assertEqual(read(text).published_at, "2022-05-02T20:50")
        self.assertIsNone(read("14 Maro 2022, 18h04").published_at)

    def test_publication_wins_over_update(self) -> None:
        result = read("Por Robson Bonin Atualizado em 29 dez 2022. 20h26 - Publicado em 31 dez 2022: 12h01")
        self.assertEqual((result.published_at, result.updated_at), ("2022-12-31T12:01", "2022-12-29T20:26"))

    def test_dateline_wins_over_days_mentioned_in_the_story(self) -> None:
        result = read(
            "Bolsa neste mês até 4ª feira (18.jan.2023), último dado disponível, segundo a B3",
            "20.Jan.2023 (sexta-feira) - 19h57",
        )
        self.assertEqual((result.published_at, result.confidence), ("2023-01-20T19:57", CONFIRMED))

    def test_weekday_exposes_a_misread_day(self) -> None:
        self.assertIsNone(read("19.jan.2023 (segunda-feira) - 10h00").published_at)

    def test_old_newspapers_abbreviate_the_year(self) -> None:
        cases = {
            "Jornal do Brasil, quinta-feira, 19-10-67": "1967-10-19",
            "Jornal do Brasil, quinta-felra, 29-8-68": "1968-08-29",
            "JORNAL DO BRASIL [] Domingo, 14, e 2.º.feira, 15/11/71": "1971-11-15",
            "1° caderno • terça-feira, 21/9/82": "1982-09-21",
            "quarta-feira, 4/1/23": "2023-01-04",
        }
        for text, expected in cases.items():
            with self.subTest(text):
                self.assertEqual((read(text).published_at, read(text).confidence), (expected, CONFIRMED))
        self.assertIsNone(read("Telefone 17-2-68").published_at)

    def test_weekday_before_the_date_exposes_a_misread_year(self) -> None:
        self.assertEqual(read("Correio da Manhã, Domingo, 14 de julho de 1968").published_at, "1968-07-14")
        self.assertIsNone(read("Correio da Manhã, Domingo, 14 de julho de 1988").published_at)
        self.assertEqual(read("Sabbado, 21 de Maio de 1932").published_at, "1932-05-21")

    def test_wrapped_dates_are_joined(self) -> None:
        self.assertEqual(read("WBO Press release 10 de janeiro de", "2023").published_at, "2023-01-10")
        self.assertEqual(read("02 JAN 2023", "17.05", "Redação Oeste").published_at, "2023-01-02T17:05")

    def test_values_that_are_not_times(self) -> None:
        self.assertEqual(read("11/06/2022 - 195220").published_at, "2022-06-11")
        self.assertIsNone(read("Gasolina chega a R$ 8,40", "rombo de 20 bi em 2023").published_at)

    def test_dates_after_the_document_are_impossible(self) -> None:
        self.assertIsNone(read("08/01/2043 04h00").published_at)


class UrlEvidenceTests(unittest.TestCase):
    def test_url_corrects_one_misread_digit(self) -> None:
        result = read("18/01/2023 09h30", url="https://example.com/2023/01/10/noticia")
        self.assertEqual((result.published_at, result.basis), ("2023-01-10T09:30", "url+ocr"))

    def test_url_overrules_an_unrelated_date(self) -> None:
        result = read("23/11/2021 09h30", url="https://example.com/2023/01/10/noticia")
        self.assertEqual((result.published_at, result.basis), ("2023-01-10", "url"))

    def test_url_month_corrects_the_year(self) -> None:
        result = read("Publicado em 31/012021", url="https://example.com/noticia/2023-01/caged")
        self.assertEqual(result.published_at, "2023-01-31")

    def test_only_an_update_is_labeled_as_such(self) -> None:
        self.assertEqual(read("Atualizado em 6 jan 2023, 10h09").basis, UPDATED_ONLY)


class VoteTests(unittest.TestCase):
    def test_agreement_confirms(self) -> None:
        readings = [read("27 jan 2023, 10h49"), read("27 lan 2023, 10h49"), read("27 jan 2023")]
        result = vote(readings)
        self.assertEqual((result.published_at, result.confidence), ("2023-01-27T10:49", CONFIRMED))
        self.assertEqual(result.alternatives, ())
        self.assertTrue(settled(readings))

    def test_majority_decides_but_keeps_the_doubt_visible(self) -> None:
        readings = [read(f"27 jan 2023, {time}") for time in ("10h49", "10h19", "10h19")]
        result = vote(readings)
        self.assertEqual((result.published_at, result.confidence), ("2023-01-27T10:19", DISPUTED))
        self.assertEqual(result.alternatives, ("2023-01-27T10:49",))
        self.assertFalse(settled(readings))

    def test_the_page_decides_a_tie(self) -> None:
        updated = Publication("2022-04-18T22:05", "ocr", "2023-04-18T22:46", SINGLE_READING)
        self.assertEqual(
            vote([updated, replace(updated, published_at="2023-04-18T22:05")]).published_at, "2023-04-18T22:05"
        )
        old, recent = read("18/04/2020 22h05"), read("18/04/2023 22h05")
        self.assertEqual(vote([old, recent], LATEST).published_at, "2023-04-18T22:05")
        self.assertEqual(vote([old, old, old, recent], LATEST).published_at, "2020-04-18T22:05")
        self.assertEqual(vote([old, recent], LATEST).confidence, DISPUTED)

    def test_time_survives_a_misread_year(self) -> None:
        readings = [read("18/04/2023"), read("18/04/2020 21h32"), read("18/04/2020 21h32")]
        result = vote(readings, LATEST)
        self.assertEqual((result.published_at, result.confidence), ("2023-04-18T21:32", DISPUTED))
        self.assertEqual(result.alternatives, ("2020-04-18T21:32",))

    def test_day_and_time_are_decided_separately(self) -> None:
        readings = [read("06/01/2023 04h30"), read("05/01/2023 04h30"), read("06/01/2023")]
        self.assertEqual(vote(readings).published_at, "2023-01-06T04:30")

    def test_one_reading_is_labeled(self) -> None:
        result = vote([read("27 jan 2023, 10h49"), read("ilegível")])
        self.assertEqual((result.published_at, result.confidence), ("2023-01-27T10:49", SINGLE_READING))

    def test_an_update_never_outvotes_a_publication(self) -> None:
        update = read("Atualizado em 6 jan 2023, 10h09")
        self.assertEqual(vote([update, update, read("5 jan 2023, 06h00")]).published_at, "2023-01-05T06:00")

    def test_nothing_readable(self) -> None:
        self.assertIsNone(vote([read("sem data")]).published_at)


if __name__ == "__main__":
    unittest.main()
