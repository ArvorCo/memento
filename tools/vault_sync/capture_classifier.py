"""Classify screenshots embedded in documents and recover who published them, and when.

Two independent signals are combined: the hyperlink that covers the picture and
the recognized text inside it. The picture decides what the reader sees (a post
or an article); the link decides what is being cited.
"""

from __future__ import annotations

import datetime
import re
import statistics
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from urllib.parse import unquote, urlparse

from tools.vault_sync.capture_dates import MONTH_PATTERN, Publication, find_stamps, publication, vote
from tools.vault_sync.ocr import OcrLine
from tools.vault_sync.post_dates import POST_CLOCK, PostDate, date_post

X_POST = "x_post"
NEWS_ARTICLE = "news_article"
VIDEO = "video"
INSTAGRAM_POST = "instagram_post"
FACEBOOK_POST = "facebook_post"
TIKTOK_POST = "tiktok_post"
TELEGRAM_POST = "telegram_post"
OFFICIAL_SOURCE = "official_source"
IMAGE = "image"

_SOCIAL_HOSTS = {
    "twitter.com": X_POST,
    "x.com": X_POST,
    "t.co": X_POST,
    "nitter.net": X_POST,
    "youtube.com": VIDEO,
    "youtu.be": VIDEO,
    "rumble.com": VIDEO,
    "vimeo.com": VIDEO,
    "instagram.com": INSTAGRAM_POST,
    "facebook.com": FACEBOOK_POST,
    "fb.watch": FACEBOOK_POST,
    "tiktok.com": TIKTOK_POST,
    "t.me": TELEGRAM_POST,
    "telegram.me": TELEGRAM_POST,
}
# Pages that keep changing: the dates they show belong to their subject.
_UNDATED_HOSTS = r"(^|\.)(wikipedia\.org|google\.com(\.[a-z]{2})?)$"
_OFFICIAL_HOST = re.compile(r"(^|\.)(gov|gob|gouv|jus|leg|mil|mp)(\.[a-z]{2})?$")

_PRESS_NAMES = {
    "antagonista": "O Antagonista",
    "bbc": "BBC",
    "bloomberg": "Bloomberg",
    "brasil 247": "Brasil 247",
    "carta capital": "CartaCapital",
    "cnn": "CNN",
    "correio braziliense": "Correio Braziliense",
    "estadao": "Estadão",
    "exame": "Exame",
    "financial times": "Financial Times",
    "folha de s": "Folha de S.Paulo",
    "g1": "g1",
    "gazeta do povo": "Gazeta do Povo",
    "guardian": "The Guardian",
    "infomoney": "InfoMoney",
    "intercept": "The Intercept",
    "istoe": "IstoÉ",
    "jovem pan": "Jovem Pan",
    "metropoles": "Metrópoles",
    "new york times": "The New York Times",
    "o globo": "O Globo",
    "poder360": "Poder360",
    "reuters": "Reuters",
    "revista oeste": "Revista Oeste",
    "the independent": "The Independent",
    "uol": "UOL",
    "valor economico": "Valor Econômico",
    "veja": "Veja",
    "wall street journal": "The Wall Street Journal",
    "washington post": "The Washington Post",
}
_BYLINE = re.compile(r"^(?:por|by|da redação|redação|publicado|atualizado|published|updated)\b", re.IGNORECASE)

_X_EPOCH_MS = 1_288_834_974_657
_X_STATUS = re.compile(r"^/(?P<handle>[^/]+)/status(?:es)?/(?P<id>\d+)")
_X_RESERVED = {"i", "home", "search", "hashtag", "intent"}

_HANDLE = re.compile(r"(?<![\w.])@(\w{2,15})\b")
_X_DATE = re.compile(
    rf"[·•\-:]\s*(?:\d{{1,2}}\s*(?:de\s+)?{MONTH_PATTERN}|{MONTH_PATTERN}\s+\d{{1,2}}|\d{{1,2}}\s?(?:h|min|m|s)\b)",
    re.IGNORECASE,
)
_X_WORDS = re.compile(
    r"\b(?:em resposta a|replying to|retweets?|reposts?|retweetou|repostou|tweets? com comentário|posts? citados?"
    r"|traduzir (?:tweet|post)|curtidas|visualizações|mostrar esta sequência)\b",
    re.IGNORECASE,
)
_METRIC = r"\d{1,3}(?:[.,]\d{1,3})*\s*(?:mil|mi|bi|k|m|b)?"
_METRIC_LINE = re.compile(rf"^(?:\W|[a-z]{{1,3}}\]?\s|[Qo0]\s)*{_METRIC}(?:\W+(?:[a-zA-Z]{{1,3}}\s+)?{_METRIC})*\W*$")
_HEADER_HANDLE = re.compile(r"^(?:[^@]{0,40}\s)?@\w{2,15}\W*$")
_ICON_LINE = re.compile(r"^[\W_]*$|^(?:all|ıl|il|ihl|alt|t\]|tl|ti)$", re.IGNORECASE)

_LEADING_MARKS = re.compile(r"^[^\w\"'“”‘’«(\[$#@]+")

MAX_HEADLINE_LENGTH = 240
MAX_TYPE_RATIO = 1.32


@dataclass(frozen=True)
class Capture:
    """What a screenshot is, where it came from, and its cleaned text."""

    kind: str
    basis: str
    link_kind: str | None
    source_url: str | None
    source_host: str | None
    outlet: str | None
    handle: str | None
    author: str | None
    published_at: str | None
    date_basis: str | None
    date_confidence: str | None
    updated_at: str | None
    title: str | None
    body: str
    date_alternatives: tuple[str, ...] = ()
    linked_post_at: str | None = None
    link_status: str | None = None
    printed_url: str | None = None


def classify_capture(
    lines: list[OcrLine],
    source_url: str | None,
    *,
    rereads: Sequence[Sequence[str]] = (),
    latest: datetime.date | None = None,
) -> Capture:
    """Classify one picture.

    ``rereads`` are further OCR passes over its date lines, used to vote on the date.
    ``latest`` is a day the content cannot postdate, such as the document's own date.
    """
    ordered = reading_order(lines)
    host = source_host(source_url)
    link_kind = kind_from_host(host)
    score = x_signal_score(ordered)
    if score >= 2:
        kind, basis = X_POST, "link+ocr" if link_kind == X_POST else "ocr"
    elif score == 0 and link_kind in {None, X_POST} and looks_like_article(ordered):
        kind, basis = NEWS_ARTICLE, "ocr"
    elif link_kind is not None:
        kind, basis = link_kind, "link"
    else:
        kind, basis = IMAGE, "none"

    texts = [[line.text for line in ordered], *rereads]
    if kind == X_POST:
        post_date = date_post(x_status(source_url)[1], texts, source_url, latest)
        return _x_capture(ordered, source_url, host, link_kind, basis, post_date)
    dates = vote([publication(reading, source_url, latest) for reading in texts], latest)
    if host is not None and re.search(_UNDATED_HOSTS, host):
        dates = Publication(None, None, None)
    title_lines, rest = split_headline(ordered, source_url) if kind == NEWS_ARTICLE else ([], ordered)
    return Capture(
        kind=kind,
        basis=basis,
        link_kind=link_kind,
        source_url=source_url,
        source_host=host,
        outlet=press_name(ordered) if kind == NEWS_ARTICLE else None,
        handle=None,
        author=None,
        published_at=dates.published_at,
        date_basis=dates.basis,
        date_confidence=dates.confidence,
        updated_at=dates.updated_at,
        title=_LEADING_MARKS.sub("", join_lines(title_lines)) or None,
        body=paragraphs([line for line in rest if press_name([line]) is None]),
        date_alternatives=dates.alternatives,
    )


def source_host(url: str | None) -> str | None:
    if not url:
        return None
    host = (urlparse(url if "//" in url else f"//{url}").hostname or "").lower()
    for prefix in ("www.", "www1.", "m.", "mobile.", "amp."):
        host = host.removeprefix(prefix)
    return host or None


def kind_from_host(host: str | None) -> str | None:
    if host is None:
        return None
    for known, kind in _SOCIAL_HOSTS.items():
        if host == known or host.endswith(f".{known}"):
            return kind
    return OFFICIAL_SOURCE if _OFFICIAL_HOST.search(host) else NEWS_ARTICLE


def x_status(url: str | None) -> tuple[str | None, datetime.datetime | None]:
    """Return the handle and exact UTC timestamp encoded in an X status URL."""
    if not url or kind_from_host(source_host(url)) != X_POST:
        return None, None
    match = _X_STATUS.match(urlparse(url).path)
    if match is None:
        candidate = urlparse(url).path.strip("/").split("/")[0]
        valid = re.fullmatch(r"\w{1,15}", candidate) and candidate.lower() not in _X_RESERVED
        return (candidate if valid else None), None
    handle = match["handle"] if match["handle"].lower() not in _X_RESERVED else None
    milliseconds = (int(match["id"]) >> 22) + _X_EPOCH_MS
    if int(match["id"]) >> 22 == 0:
        return handle, None
    return handle, datetime.datetime.fromtimestamp(milliseconds / 1000, tz=datetime.UTC)


def x_signal_score(lines: list[OcrLine]) -> int:
    text = "\n".join(line.text for line in lines)
    score = 0
    if _HANDLE.search(text):
        score += 1
        if any(_HANDLE.search(line.text) and _X_DATE.search(line.text) for line in lines):
            score += 1
    if POST_CLOCK.search(text):
        score += 1
    if _X_WORDS.search(text):
        score += 1
    if any(_HEADER_HANDLE.match(line.text) for line in lines[:4]):
        score += 1
    return score


def looks_like_article(lines: list[OcrLine]) -> bool:
    """Require press evidence, so memos, charts, and search results stay plain images."""
    title, rest = split_headline(lines, None)
    if not title or not rest or sum(char.isalpha() for line in lines for char in line.text) < 40:
        return False
    stamps = find_stamps([line.text for line in lines])
    return (
        press_name(lines) is not None
        or any(stamp.time is not None for stamp in stamps)
        or bool(stamps and any(_BYLINE.match(line.text) for line in lines))
    )


def press_name(lines: list[OcrLine]) -> str | None:
    """Recognize an outlet printed as a masthead: a short line that is mostly its name."""
    for line in lines:
        words = " ".join(text_tokens(line.text))
        for key, name in _PRESS_NAMES.items():
            if re.search(rf"\b{re.escape(key)}", words) and len(words) <= len(key) + 12:
                return name
            # Stylized mastheads lose a letter or two: "IlETRÓPOLES" for "METRÓPOLES".
            if len(key) >= 8 and SequenceMatcher(None, key, words).ratio() >= 0.85:
                return name
    return None


def split_headline(lines: list[OcrLine], source_url: str | None) -> tuple[list[OcrLine], list[OcrLine]]:
    """Separate the headline from the rest.

    The words in the article URL identify it best. Without a usable URL, take the
    largest type. Average character advance measures type size more reliably than
    line height, which varies with ascenders and descenders.
    """
    runs = _type_runs(lines)
    slug = slug_tokens(source_url)
    best: tuple[float, int, int] | None = None
    if len(slug) >= 3:
        for start, end in runs:
            for first in range(start, end):
                for last in range(first + 1, end + 1):
                    score = _overlap(slug, [token for line in lines[first:last] for token in text_tokens(line.text)])
                    if best is None or score > best[0] + 1e-9:
                        best = (score, first, last)
    if best is None or best[0] < 0.45:
        sized = [
            (statistics.median(_type_size(line) for line in lines[start:end]), -start, end)
            for start, end in runs
            if sum(len(line.text.split()) for line in lines[start:end]) >= 3
            and sum(char.isalpha() for line in lines[start:end] for char in line.text) >= 12
            and sum(len(line.text) for line in lines[start:end]) <= MAX_HEADLINE_LENGTH
        ]
        if not sized:
            return [], lines
        _, negative_start, last = max(sized)
        best = (0.0, -negative_start, last)
    _, first, last = best
    last = _end_of_sentence(lines, first, last)
    return lines[first:last], lines[:first] + lines[last:]


def _end_of_sentence(lines: list[OcrLine], first: int, last: int) -> int:
    """URLs drop the end of long headlines, so follow the sentence into the next lines."""
    size = statistics.median(_type_size(line) for line in lines[first:last])
    while last < len(lines):
        previous, line = lines[last - 1], lines[last]
        sizes = sorted((size, _type_size(line)))
        if (
            not line.text[:1].islower()
            or previous.text.rstrip().endswith((".", "!", "?"))
            or press_name([line]) is not None
            or sizes[1] > MAX_TYPE_RATIO * sizes[0]
            or line.top - (previous.top + previous.height) > 1.2 * max(previous.height, line.height)
        ):
            break
        last += 1
    return last


def _type_size(line: OcrLine) -> float:
    letters = [char for char in line.text if char.isalpha()]
    capitals = sum(char.isupper() for char in letters) > 0.7 * len(letters) if letters else False
    return line.width / max(1, len(line.text)) * (0.78 if capitals else 1.0)


def _type_runs(lines: list[OcrLine]) -> list[tuple[int, int]]:
    """Consecutive lines set in about the same size, as (start, end) indexes."""
    runs: list[tuple[int, int]] = []
    start = 0
    for index in range(1, len(lines) + 1):
        previous = lines[index - 1]
        if index < len(lines) and press_name([previous]) is None and press_name([lines[index]]) is None:
            line = lines[index]
            sizes = sorted((_type_size(previous), _type_size(line)))
            gap = line.top - (previous.top + previous.height)
            if sizes[1] <= MAX_TYPE_RATIO * sizes[0] and gap <= 1.2 * max(previous.height, line.height):
                continue
        runs.append((start, index))
        start = index
    return runs if lines else []


def text_tokens(text: str) -> list[str]:
    plain = unicodedata.normalize("NFKD", text.lower())
    return re.findall(r"[a-z0-9]+", "".join(char for char in plain if not unicodedata.combining(char)))


def slug_tokens(url: str | None) -> list[str]:
    if not url:
        return []
    segments = [unquote(segment) for segment in urlparse(url).path.split("/")]
    slug = max(segments, key=lambda segment: segment.count("-"), default="")
    return text_tokens(re.sub(r"\.\w{2,6}$", "", slug))


def _overlap(expected: list[str], found: list[str]) -> float:
    if not expected or not found:
        return 0.0
    shared = len(set(expected) & set(found))
    precision, recall = shared / len(set(found)), shared / len(set(expected))
    return 2 * precision * recall / (precision + recall) if shared else 0.0


def reading_order(lines: list[OcrLine]) -> list[OcrLine]:
    """Sort top to bottom, keeping pieces of the same visual row left to right."""
    rows: list[list[OcrLine]] = []
    for line in sorted(lines, key=lambda item: item.top + item.height / 2):
        center = line.top + line.height / 2
        if rows:
            anchor = rows[-1][0]
            tolerance = 0.5 * min(anchor.height, line.height)
            if abs(center - (anchor.top + anchor.height / 2)) <= tolerance:
                rows[-1].append(line)
                continue
        rows.append([line])
    return [line for row in rows for line in sorted(row, key=lambda item: item.left)]


def join_lines(lines: list[OcrLine]) -> str:
    text = ""
    for line in lines:
        piece = line.text.strip()
        if re.search(r"[a-zà-ÿ]-$", text) and re.match(r"[a-zà-ÿ]", piece):
            text = text[:-1] + piece
        else:
            text = f"{text} {piece}".strip()
    return text


def paragraphs(lines: list[OcrLine]) -> str:
    """Join wrapped lines, breaking when the vertical gap or the type size changes."""
    groups: list[list[OcrLine]] = []
    for line in lines:
        if groups:
            previous = groups[-1][-1]
            gap = line.top - (previous.top + previous.height)
            smaller = min(previous.height, line.height)
            same_size = max(previous.height, line.height) <= 1.45 * smaller
            wraps = previous.left + previous.width >= 0.62
            if gap <= 0.9 * smaller and same_size and wraps and line.left <= previous.left + 0.08:
                groups[-1].append(line)
                continue
        groups.append([line])
    return "\n".join(join_lines(group) for group in groups)


def _x_capture(
    lines: list[OcrLine], url: str | None, host: str | None, link_kind: str | None, basis: str, post_date: PostDate
) -> Capture:
    handle, _ = x_status(url)
    dates = post_date.publication
    author = None
    first_handle = None
    for index, line in enumerate(lines[:6]):
        match = _HANDLE.search(line.text)
        if match is None or _X_WORDS.search(line.text):
            continue
        first_handle = match[1]
        before = line.text[: match.start()]
        candidate = _clean_author(before) or (_clean_author(lines[index - 1].text) if index else "")
        author = candidate or None
        break
    if handle and first_handle and handle.lower() != first_handle.lower():
        author = _author_for_handle(lines, handle)
    kept = [line for line in lines if not _METRIC_LINE.match(line.text) and not _ICON_LINE.match(line.text)]
    return Capture(
        kind=X_POST,
        basis=basis,
        link_kind=link_kind,
        source_url=url,
        source_host=host,
        outlet=None,
        handle=handle or first_handle,
        author=author,
        published_at=dates.published_at,
        date_basis=dates.basis,
        date_confidence=dates.confidence,
        updated_at=None,
        title=None,
        body=paragraphs(kept),
        date_alternatives=dates.alternatives,
        linked_post_at=post_date.linked_at,
    )


def _author_for_handle(lines: list[OcrLine], handle: str) -> str | None:
    for line in lines:
        match = re.search(rf"@{re.escape(handle)}\b", line.text, re.IGNORECASE)
        if match and not _X_WORDS.search(line.text):
            return _clean_author(line.text[: match.start()]) or None
    return None


def _clean_author(value: str) -> str:
    cleaned = re.sub(r"[^\w\s.'’&-]", " ", value)
    words = cleaned.split()
    while words and (len(words[-1]) == 1 or words[-1] in {"DR", "BR"} and len(words) > 2):
        words.pop()
    name = " ".join(words).strip(" .-")
    return name if 2 <= len(name) <= 60 and any(char.isalpha() for char in name) else ""
