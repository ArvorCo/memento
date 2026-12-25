from __future__ import annotations

import datetime
import unittest

from tools.vault_sync.capture_dates import CONFIRMED, DISPUTED, EXACT
from tools.vault_sync.post_dates import date_post, link_settles_date

EXACT_UTC = datetime.datetime(2023, 3, 20, 22, 2, 15, tzinfo=datetime.UTC)
LATEST = datetime.date(2023, 5, 15)
URL = "https://twitter.com/fulano/status/1637937579541790720"


class PostDateTests(unittest.TestCase):
    def test_link_dates_the_post_when_nothing_contradicts_it(self) -> None:
        for texts in (["Texto do post"], ["Texto", "7:02 PM · 20 de mar de 2023"], ["Texto", "5:02 PM · Mar 20, 2023"]):
            result = date_post(EXACT_UTC, [texts], URL, LATEST)
            self.assertEqual((result.publication.confidence, result.linked_at), (EXACT, None), texts)
            self.assertEqual(result.publication.published_at, EXACT_UTC.isoformat())

    def test_printed_clock_wins_when_the_link_leads_to_another_post(self) -> None:
        texts = ["Texto do post", "9:52 PM · 20 de mar de 2023 · 4.627 Visualizações"]
        result = date_post(EXACT_UTC, [texts, texts, texts], URL, LATEST)
        self.assertEqual(result.publication.published_at, "2023-03-20T21:52")
        self.assertEqual(result.publication.confidence, CONFIRMED)
        self.assertEqual(result.linked_at, EXACT_UTC.isoformat())
        self.assertFalse(link_settles_date(EXACT_UTC, texts, LATEST))

    def test_mobile_clock_with_a_two_digit_year(self) -> None:
        clocks = {
            "21:52 • 20 mar. 23 • 139K Visualizações": "2023-03-20T21:52",
            "10:48 - 26 mar 20 - Twitter for iPhone": "2020-03-26T10:48",
            "6:28 - 07 abr 20 - Twitter Web Client": "2020-04-07T06:28",
            "11:38 • 11 jan. 23 31,3K Visualizações": "2023-01-11T11:38",
            "1:10 \u2013 16 Feb 22 · 63 Views": "2022-02-16T01:10",
        }
        for clock, expected in clocks.items():
            result = date_post(None, [["Texto", clock]] * 2, None, LATEST).publication
            self.assertEqual((result.published_at, result.confidence), (expected, CONFIRMED), clock)
        other = date_post(EXACT_UTC, [["Texto", "10:48 • 26 mar. 20"]] * 2, URL, LATEST)
        self.assertEqual(other.publication.published_at, "2020-03-26T10:48")
        self.assertEqual(other.linked_at, EXACT_UTC.isoformat())
        same = date_post(EXACT_UTC, [["Texto", "19:02 • 20 mar. 23 • 12,4K Visualizações"]], URL, LATEST)
        self.assertEqual(same.publication.confidence, EXACT)

    def test_phone_clock_of_a_screenshot_inside_the_post_does_not_disown_the_link(self) -> None:
        inner = ["Post antigo", "10:48 • 26 mar. 20 • 15 Visualizações"]
        for outer in ("Fulano @fulano", "Beltrano @beltrano • 20 de mar de 2023"):
            result = date_post(EXACT_UTC, [[outer, *inner]] * 2, URL, LATEST)
            self.assertEqual((result.publication.confidence, result.linked_at), (EXACT, None), outer)
        other = date_post(EXACT_UTC, [["Beltrano @beltrano", *inner]] * 2, URL, LATEST)
        self.assertEqual(other.publication.published_at, "2020-03-26T10:48")

    def test_two_digits_that_are_not_the_year_of_a_clock(self) -> None:
        for text in (
            "Às 21:52 - 20 mar 99 pessoas",
            "21:52 • 20 pessoas 23",
            "Edição de 20 mar 23",
            "10:06 - 14 mar 20 23",
        ):
            result = date_post(None, [[text]], None, LATEST).publication
            self.assertIsNone(result.published_at, text)

    def test_march_read_as_may_does_not_disown_the_link(self) -> None:
        latest = datetime.date(2023, 6, 15)
        result = date_post(EXACT_UTC, [["Texto", "19:02 · 20 de mai de 2023"]] * 2, URL, latest)
        self.assertEqual((result.publication.confidence, result.linked_at), (EXACT, None))
        other = date_post(EXACT_UTC, [["Texto", "19:22 · 20 de mai de 2023"]] * 2, URL, latest)
        self.assertEqual(other.publication.published_at, "2023-05-20T19:22")

    def test_one_reading_that_matches_the_link_is_enough(self) -> None:
        readings = [["7:92 PM · 20 de mar de 2023"], ["7:52 PM · 20 de mar de 2023"], ["7:02 PM · 20 de mar de 2023"]]
        self.assertEqual(date_post(EXACT_UTC, readings, URL, LATEST).publication.confidence, EXACT)

    def test_any_clock_of_a_montage_can_match(self) -> None:
        texts = ["2:31 PM · 20 de jul de 2022", "7:02 PM · 20 de mar de 2023"]
        self.assertEqual(date_post(EXACT_UTC, [texts], URL, LATEST).publication.confidence, EXACT)

    def test_ids_with_missing_or_extra_digits_are_ignored(self) -> None:
        texts = ["Texto", "10:06 PM · 14 de mar de 2023"]
        for year in (2010, 2134):
            result = date_post(EXACT_UTC.replace(year=year), [texts], URL, LATEST)
            self.assertEqual((result.publication.published_at, result.linked_at), ("2023-03-14T22:06", None))
        self.assertIsNone(date_post(EXACT_UTC.replace(year=2134), [["Texto"]], URL, LATEST).publication.published_at)

    def test_clock_of_the_post_beats_the_date_of_an_article_inside_it(self) -> None:
        article = "Publicado em 19 de março de 2023 | 14:13"
        result = date_post(None, [[article, "9:19 AM · 20 de mar de 2023"]], None, LATEST)
        self.assertEqual(result.publication.published_at, "2023-03-20T09:19")

    def test_disagreeing_readings_stay_visible(self) -> None:
        readings = [[f"{clock} PM · 20 de mar de 2023"] for clock in ("9:52", "9:52", "9:32")]
        result = date_post(None, readings, None, LATEST).publication
        self.assertEqual((result.published_at, result.confidence), ("2023-03-20T21:52", DISPUTED))


if __name__ == "__main__":
    unittest.main()
