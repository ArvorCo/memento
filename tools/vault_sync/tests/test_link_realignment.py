from __future__ import annotations

import unittest

from tools.vault_sync.link_realignment import MISPLACED, PRINTED, REALIGNED, link_agreement, realign_links
from tools.vault_sync.ocr import OcrLine

BYLINE = "Por Maria Silva 02/01/2023 13h16"


def picture(*texts: str) -> list[OcrLine]:
    return [
        OcrLine(text, 1.0, 0.03, 0.05 + 0.1 * index, 0.03 * len(text) if index == 0 else 0.014 * len(text), 0.05)
        for index, text in enumerate(texts)
    ]


BRIDGE = picture("Cidade inaugura ponte nova sobre o rio", BYLINE)
SCHOOL = picture("Escola estadual reabre depois da reforma", BYLINE)
MARKET = picture("Mercado central amplia horário de funcionamento", BYLINE)
BRIDGE_URL = "https://example.com/cidade-inaugura-ponte-nova-sobre-rio"
SCHOOL_URL = "https://example.com/escola-estadual-reabre-depois-da-reforma"
MARKET_URL = "https://example.com/mercado-central-amplia-horario-de-funcionamento"


class AgreementTests(unittest.TestCase):
    def test_article_words(self) -> None:
        self.assertEqual(link_agreement(BRIDGE, BRIDGE_URL), 1.0)
        self.assertEqual(link_agreement(BRIDGE, SCHOOL_URL), 0.0)

    def test_uninformative_links_are_not_judged(self) -> None:
        self.assertIsNone(link_agreement(BRIDGE, None))
        self.assertIsNone(link_agreement(BRIDGE, "https://youtu.be/abc123"))

    def test_post_needs_the_handle_and_the_day(self) -> None:
        url = "https://twitter.com/ASachsida/status/1608883391612727296"
        self.assertEqual(link_agreement(picture("Adolfo @ASachsida · 30 de dez de 2022"), url), 1.0)
        self.assertEqual(link_agreement(picture("Adolfo @ASachslda"), url), 1.0)
        self.assertEqual(link_agreement(picture("Adolfo @ASachsida · 14 de nov de 2022"), url), 0.3)
        self.assertEqual(link_agreement(picture("Outra pessoa @outra"), url), 0.0)


class RealignmentTests(unittest.TestCase):
    def test_correct_links_stay(self) -> None:
        links = realign_links([(BRIDGE, BRIDGE_URL), (SCHOOL, SCHOOL_URL)])
        self.assertEqual([(link.url, link.status) for link in links], [(BRIDGE_URL, PRINTED), (SCHOOL_URL, PRINTED)])

    def test_shifted_run_moves_back(self) -> None:
        links = realign_links([(BRIDGE, None), (SCHOOL, BRIDGE_URL), (MARKET, SCHOOL_URL)])
        self.assertEqual([link.url for link in links], [BRIDGE_URL, SCHOOL_URL, None])
        self.assertEqual([link.status for link in links], [REALIGNED, REALIGNED, MISPLACED])
        self.assertEqual([link.printed_url for link in links], [None, BRIDGE_URL, SCHOOL_URL])

    def test_neighbours_on_the_same_story_do_not_hide_a_shifted_link(self) -> None:
        reopening = picture("Prefeito denuncia escola por reforma sem licença estadual", BYLINE)
        reopening_url = "https://example.net/prefeito-denuncia-escola-por-reforma-sem-licenca"
        links = realign_links([(SCHOOL, SCHOOL_URL), (reopening, SCHOOL_URL), (MARKET, reopening_url)])
        self.assertEqual([link.url for link in links], [SCHOOL_URL, reopening_url, None])
        self.assertEqual([link.status for link in links], [PRINTED, REALIGNED, MISPLACED])

    def test_rewritten_headline_keeps_its_link(self) -> None:
        links = realign_links([(BRIDGE, BRIDGE_URL), (MARKET, "https://example.com/feira-popular-ganha-duas-horas")])
        self.assertEqual(links[1].status, PRINTED)

    def test_body_crop_shares_the_link_with_its_headline(self) -> None:
        body = picture("continuação do texto corrido sem data nem assinatura")
        links = realign_links([(BRIDGE, None), (body, BRIDGE_URL)])
        self.assertEqual([link.url for link in links], [BRIDGE_URL, BRIDGE_URL])

    def test_distant_match_is_ignored(self) -> None:
        filler = [(picture("sem relação alguma"), None)] * 20
        links = realign_links([(BRIDGE, None), *filler, (SCHOOL, BRIDGE_URL)])
        self.assertEqual((links[0].url, links[-1].status), (None, PRINTED))


if __name__ == "__main__":
    unittest.main()
