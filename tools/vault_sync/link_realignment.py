"""Repair hyperlinks that a layout tool attached to the wrong screenshot.

Long documents pick up runs where every link sits one picture away from the article
it belongs to. Citing those as printed would credit the wrong source. A link moves
only on evidence from both sides: it contradicts the picture it covers, and it
matches a nearby picture that has no trustworthy link of its own, or whose own link
fits it much worse, as happens when neighbours cover the same story.
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

from tools.vault_sync.capture_classifier import (
    X_POST,
    kind_from_host,
    looks_like_article,
    slug_tokens,
    source_host,
    text_tokens,
    x_signal_score,
    x_status,
)
from tools.vault_sync.capture_dates import find_stamps
from tools.vault_sync.ocr import OcrLine

PRINTED = "printed"
REALIGNED = "realigned"
MISPLACED = "misplaced"

MAX_DISTANCE = 12
MIN_SLUG_WORDS = 4
CONTRADICTS = 0.5
MATCHES = 0.6
MUCH_BETTER = 0.3


@dataclass(frozen=True)
class SourceLink:
    url: str | None
    status: str | None
    printed_url: str | None = None


def realign_links(pictures: Sequence[tuple[list[OcrLine], str | None]]) -> list[SourceLink]:
    """Resolve the source of each picture, given in reading order."""
    links = [SourceLink(url, PRINTED if url else None) for _, url in pictures]
    own = [link_agreement(lines, url) for lines, url in pictures]
    doubtful = [score is not None and score < CONTRADICTS for score in own]
    candidates = []
    for donor, (_, url) in enumerate(pictures):
        if url is None or not doubtful[donor]:
            continue
        for receiver in range(max(0, donor - MAX_DISTANCE), min(len(pictures), donor + MAX_DISTANCE + 1)):
            if receiver == donor:
                continue
            current = own[receiver]
            if current is None and pictures[receiver][1] is not None:
                continue
            score = link_agreement(pictures[receiver][0], url)
            if score is None or score < MATCHES:
                continue
            if current is None or doubtful[receiver] or score >= current + MUCH_BETTER:
                candidates.append((-score, abs(receiver - donor), donor, receiver))

    moved: set[int] = set()
    received: set[int] = set()
    for _, _, donor, receiver in sorted(candidates):
        if donor in moved or receiver in received:
            continue
        moved.add(donor)
        received.add(receiver)
        links[receiver] = SourceLink(pictures[donor][1], REALIGNED, pictures[receiver][1])
    for donor in moved - received:
        lines, url = pictures[donor]
        # A crop of the article's body shares its link with the headline crop and keeps it.
        if looks_like_article(lines) or x_signal_score(lines) >= 2:
            links[donor] = SourceLink(None, MISPLACED, url)
    return links


def link_agreement(lines: list[OcrLine], url: str | None) -> float | None:
    """How well the text in a picture fits a URL, or None when the URL says too little.

    Article URLs carry the headline's words. Post URLs carry the author's handle and,
    in the status id, the time of the post.
    """
    if url is None:
        return None
    if kind_from_host(source_host(url)) == X_POST:
        return _post_agreement(lines, url)
    words = {word for word in slug_tokens(url) if len(word) > 3 and word.isalpha()}
    if len(words) < MIN_SLUG_WORDS:
        return None
    return len(words & {token for line in lines for token in text_tokens(line.text)}) / len(words)


def _post_agreement(lines: list[OcrLine], url: str) -> float | None:
    handle, published = x_status(url)
    if handle is None:
        return None
    wanted = handle.lower()
    seen = re.findall(r"@\W?(\w{2,16})", "\n".join(line.text for line in lines).lower())
    if not any(SequenceMatcher(None, wanted, candidate).ratio() >= 0.75 for candidate in seen):
        return 0.0
    dates = [stamp.date for stamp in find_stamps([line.text for line in lines])]
    if published is None or not dates:
        return 1.0
    day = datetime.timedelta(days=1)
    return 1.0 if any(abs(date - published.date()) <= day for date in dates) else 0.3
