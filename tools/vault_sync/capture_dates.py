"""Publication date and time as printed on a screenshot.

A page shows several dates: publication, last update, days mentioned in the story.
OCR also bends them ("10h24" becomes "10124", "jan" becomes "lan"). Every readable
date is collected with its time and role, then ranked. Independent evidence, such as
the weekday beside a date or the date inside the URL, decides which one to trust, and
separate OCR readings of the same line vote on the digits.
"""

from __future__ import annotations

import datetime
import re
import unicodedata
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from urllib.parse import unquote, urlparse

PUBLISHED = "published"
UPDATED = "updated"

OCR = "ocr"
URL = "url"
URL_AND_OCR = "url+ocr"
UPDATED_ONLY = "ocr_updated"
POST_ID = "x_status_id"

EXACT = "exact"
CONFIRMED = "confirmed"
DISPUTED = "disputed"
SINGLE_READING = "single_reading"

UPDATE_WINDOW = 7
RECENT_WINDOW = 62
MONTH_PATTERN = r"(?:jan|fev|feb|mar|abr|apr|mai|may|jun|jul|ago|aug|set|sep|out|oct|nov|dez|dec)[a-zç]*\.?"
_MONTHS = {
    1: ("janeiro", "january", "enero", "jan", "ene"),
    2: ("fevereiro", "february", "febrero", "fev", "feb"),
    3: ("marco", "march", "marzo", "mar"),
    4: ("abril", "april", "abr", "apr"),
    5: ("maio", "may", "mayo", "mai"),
    6: ("junho", "june", "junio", "jun"),
    7: ("julho", "july", "julio", "jul"),
    8: ("agosto", "august", "ago", "aug"),
    9: ("setembro", "september", "septiembre", "set", "sep", "sept"),
    10: ("outubro", "october", "octubre", "out", "oct"),
    11: ("novembro", "november", "noviembre", "nov"),
    12: ("dezembro", "december", "diciembre", "dez", "dec", "dic"),
}
_MONTH_BY_NAME = {name: number for number, names in _MONTHS.items() for name in names}
# "mai" and "maio" are too short for a similarity test. "maro" is left out: it may be "março".
_MISREAD_MAY = {"mal", "malo", "mall", "mao", "mais", "main", "mio", "mnio"}
_LONG_MONTHS = [name for name in _MONTH_BY_NAME if len(name) >= 5]
_WEEKDAYS = {"seg": 0, "ter": 1, "qua": 2, "qui": 3, "sex": 4, "sab": 5, "dom": 6}

_HOMOGLYPHS = str.maketrans({"б": "6", "о": "0", "О": "0", "з": "3", "З": "3", "Ø": "0", "ø": "0"})
_LETTER_ZERO = re.compile(r"(?<=\d)[oOQ](?=\d|\b)|(?<![^\W\d_])[oOUQ](?=\d[/.hH:])")
_LETTER_ONE = re.compile(r"(?<![^\W_])[|lI](?=\d\s?[hH:]\d{2})|(?<=\d)[lI](?=[/.])")
_LETTER_EIGHT = re.compile(r"(?<!\w)B(?=[. ]{1,2}(?:de )?[a-z]{3})")
_MISREAD_H = re.compile(r"(?<=\d)[nN](?=\d{2}\b)")

# OCR drops the space or bar after a year: "2023 | 03h00" becomes "202303h00" or "2023103h00".
_YEAR_END = r"(?:(?!\d)|(?=1?[0-2]\d[h:][0-5]\d))"
_YEAR = r"(?P<year>(?:19|20)\d{2})" + _YEAR_END
_WORD = r"(?P<month>[a-z]{3,10}|ja)"
_DATE_PATTERNS = (
    re.compile(r"(?<![\d/.])(?P<day>\d{1,2})\s?[/.-]\s?(?P<month>\d{1,2})\s?[/. -]?\s?" + _YEAR),
    re.compile(r"(?<![\d/.,])(?P<day>\d{2})(?:[/.](?P<month>\d{2})[/.-])(?P<year>\d{2})(?![/.,]\d)" + _YEAR_END),
    re.compile(r"(?<!\d)(?P<day>\d{1,2})\s?[ºo°]?\s?[.,]?\s?(?:de\s+)?" + _WORD + r"\s?[.,]?\s?(?:de\s+)?" + _YEAR),
    re.compile(r"\b" + _WORD + r"\.?\s+(?P<day>\d{1,2})\s?(?:st|nd|rd|th)?,?\s?" + _YEAR),
)
_TIME = re.compile(
    r"(?<![\w/:.,])(?P<hour>[01]?\d|2[0-3])\s?(?:h|:|\.)\W?(?P<minute>[0-5]\d)(?![\d/%])(?::\d{2})?\s*(?P<half>[ap]\.?m\b)?"
)
# "10h24" read as "10124" and "13:16" read as "13 16". Only trusted right beside a date.
_BENT_TIME = re.compile(r"^\W{0,5}(?:as\s+)?(?P<hour>[01]\d|2[0-3])[\d ](?P<minute>[0-5]\d)(?!\d)")
_WEEKDAY = re.compile(r"^\s*\(\s*(seg|ter|qua|qui|sex|sab|dom)")
_WEEKDAY_BEFORE = re.compile(
    r"(?<![^\W_])(?:(?P<name>seg|ter|qua|qui|sex|sab|dom)(?:unda|ca|rta|nta|ta|ado|bado|ingo)?(?:\W{0,3}[ft][a-z]{3,5})?"
    r"|(?P<ordinal>[2-6])\W{0,3}(?:[ao]\W{0,3})?feira)\W{0,4}$"
)
# Old newspapers print "quinta-feira, 19-10-67". The weekday tells the century.
_SHORT_DATE = re.compile(r"(?<![\d/.,-])(?P<day>\d{1,2})[-/.](?P<month>\d{1,2})[-/.](?P<year>\d{2})(?![/.,-]?\d)")
_UPDATE_LABEL = re.compile(r"(?:atual|updated|modificad|alualiz|alualz)[a-z]*\W*(?:cado\s)?(?:em|on|as)?\W*$")
_PUBLISH_LABEL = re.compile(r"(?:publi|pudlic|published|posted|criado)[a-z]*\W*(?:em|on)?\W*$")
_CITATION = re.compile(r"\b(?:ate|desde|dia|entre|neste|nesta|em|since|until)\s*(?:\d\w*\s*(?:feira)?\s*)?\(?\s*$")
_URL_DATE = re.compile(r"/((?:19|20)\d{2})[/-](\d{1,2})(?:[/-](\d{1,2}))?(?=[/-]|$)")


@dataclass(frozen=True)
class Stamp:
    """One date found on the picture. ``time`` is the local time as printed."""

    date: datetime.date
    time: datetime.time | None
    role: str | None
    row: int
    residue: int
    confirmed: bool = False

    @property
    def iso(self) -> str:
        if self.time is None:
            return self.date.isoformat()
        return f"{self.date.isoformat()}T{self.time:%H:%M}"


@dataclass(frozen=True)
class Publication:
    """``basis`` says where the date came from; ``confidence`` how well it was checked."""

    published_at: str | None
    basis: str | None
    updated_at: str | None
    confidence: str | None = None
    alternatives: tuple[str, ...] = ()


def settled(readings: Sequence[Publication]) -> bool:
    """Whether further readings are pointless: two full ones agree and none dissents."""
    full = {item.published_at for item in readings if _is_complete(item)}
    return len(full) == 1 and sum(_is_complete(item) for item in readings) >= 2


def vote(readings: Sequence[Publication], latest: datetime.date | None = None) -> Publication:
    """Combine readings of one picture. Day and time are decided separately by majority.

    Readings of the same blurry digit tend to fail together, so a majority picks the
    value but does not erase the doubt: any full reading that differs is reported.
    ``latest`` is the date of the document, which settles close calls.
    """
    dated = [item for item in readings if item.published_at and item.basis != UPDATED_ONLY]
    dated = dated or [item for item in readings if item.published_at]
    full = [item for item in dated if len(item.published_at or "") >= 10] or dated
    if not full:
        return readings[0]
    updates = Counter(item.updated_at for item in readings if item.updated_at)
    updated_at = updates.most_common(1)[0][0] if updates else None
    days = Counter((item.published_at or "")[:10] for item in full)
    day = max(days, key=lambda value: days[value] + _context(value, updated_at, latest))
    day_votes = days[day]
    same_day = [item for item in full if (item.published_at or "").startswith(day)]
    times = _times(same_day) or _times([item for item in full if _misreads(item.published_at or "", day)])
    time, time_votes = times.most_common(1)[0] if times else ("", 0)
    chosen = f"{day}T{time}" if time else day
    others = sorted({value for item in full if _differs(value := item.published_at or "", chosen)})
    day_checked = day_votes >= 2 or any(item.confidence == CONFIRMED for item in same_day)
    if others:
        confidence = DISPUTED
    elif day_checked and (not time or time_votes >= 2):
        confidence = CONFIRMED
    else:
        confidence = SINGLE_READING
    return Publication(
        published_at=chosen,
        basis=same_day[0].basis,
        updated_at=updated_at,
        confidence=confidence,
        alternatives=tuple(others),
    )


def _times(readings: Sequence[Publication]) -> Counter[str]:
    return Counter(value[11:] for item in readings if "T" in (value := item.published_at or ""))


def _misreads(value: str, day: str) -> bool:
    """The same date with one wrong digit, whose time is still good."""
    return len(day) == 10 and sum(a != b for a, b in zip(value[:10], day, strict=False)) == 1


def _context(day: str, updated_at: str | None, latest: datetime.date | None) -> float:
    """What the rest of the page says about a day. It decides close calls, never a clear majority."""
    if len(day) < 10:
        return 0
    date = datetime.date.fromisoformat(day)
    score = 0.0
    if updated_at and 0 <= (datetime.date.fromisoformat(updated_at[:10]) - date).days <= UPDATE_WINDOW:
        score += 1.5
    if latest and 0 <= (latest - date).days <= RECENT_WINDOW:
        score += 1
    return score


def _is_complete(item: Publication) -> bool:
    return item.basis != UPDATED_ONLY and "T" in (item.published_at or "")


def _differs(value: str, chosen: str) -> bool:
    """A reading without a time does not contradict one that has it."""
    return not (chosen.startswith(value) or value.startswith(chosen))


def publication(texts: Sequence[str], url: str | None, latest: datetime.date | None = None) -> Publication:
    """Choose the publication stamp among printed dates, checked against the URL."""
    stamps = find_stamps(texts, latest)
    year_month, url_day = url_date(url, latest)
    updated = next((stamp for stamp in stamps if stamp.role == UPDATED), None)
    candidates = [stamp for stamp in stamps if stamp.role != UPDATED]
    best = max(candidates, key=lambda stamp: _trust(stamp, url_day), default=None)
    updated_at = updated.iso if updated else None

    if best is not None and url_day is not None and not _near(best.date, url_day):
        if best.time is None or not _one_digit_apart(best.date, url_day):
            return Publication(url_day.isoformat(), URL, updated_at, CONFIRMED)
        return Publication(replace(best, date=url_day).iso, URL_AND_OCR, updated_at, CONFIRMED)
    if best is not None and url_day is None and year_month is not None:
        fixed = _with_year_of(best, year_month)
        if fixed is not None:
            return Publication(fixed.iso, URL_AND_OCR, updated_at, CONFIRMED)
    if best is not None and _trust(best, url_day) > 0:
        checked = best.confirmed or (url_day is not None and _near(best.date, url_day))
        return Publication(best.iso, OCR, updated_at, CONFIRMED if checked else SINGLE_READING)
    if url_day is not None:
        return Publication(url_day.isoformat(), URL, updated_at, CONFIRMED)
    if updated is not None:
        return Publication(updated.iso, UPDATED_ONLY, updated.iso, SINGLE_READING)
    if year_month is not None:
        return Publication(year_month, URL, None, CONFIRMED)
    return Publication(best.iso, OCR, None, SINGLE_READING) if best else Publication(None, None, None)


def _near(first: datetime.date, second: datetime.date) -> bool:
    return abs(first - second) <= datetime.timedelta(days=1)


def _with_year_of(stamp: Stamp, year_month: str) -> Stamp | None:
    """Correct a year that contradicts the URL while the month matches it."""
    year, month = (int(part) for part in year_month.split("-"))
    if stamp.date.month != month or stamp.date.year == year:
        return None
    return replace(stamp, date=stamp.date.replace(year=year)) if stamp.date.day <= 28 or month != 2 else None


def find_stamps(texts: Sequence[str], latest: datetime.date | None = None) -> list[Stamp]:
    """All plausible dates in reading order, joining a date wrapped onto the next line."""
    limit = (latest or datetime.date.today()) + datetime.timedelta(days=1)
    lines = [_repair(text) for text in texts]
    stamps: list[Stamp] = []
    skip = -1
    for row, line in enumerate(lines):
        if row <= skip:
            continue
        found = list(_line_stamps(line, row, limit))
        following = lines[row + 1] if row + 1 < len(lines) else ""
        if not found and following and not any(True for _ in _line_stamps(following, row, limit)):
            found = list(_line_stamps(f"{line} {following}", row, limit))
            skip = row + 1 if found else skip
        if found and found[-1].time is None:
            alone = _TIME.fullmatch(following.strip(" -|.•·"))
            if alone:
                found[-1] = replace(found[-1], time=_time(alone))
        stamps.extend(found)
    return stamps


def url_date(url: str | None, latest: datetime.date | None = None) -> tuple[str | None, datetime.date | None]:
    """The (year-month, full date) an address carries, such as ``/2023/01/12/``."""
    match = _URL_DATE.search(unquote(urlparse(url).path)) if url else None
    if match is None or not 1 <= int(match[2]) <= 12:
        return None, None
    limit = (latest or datetime.date.today()) + datetime.timedelta(days=1)
    day = _date(int(match[1]), int(match[2]), int(match[3]), limit) if match[3] else None
    return f"{match[1]}-{int(match[2]):02d}", day


def _line_stamps(line: str, row: int, limit: datetime.date) -> Iterator[Stamp]:
    matches = _date_matches(line, limit)
    letters = sum(char.isalpha() for char in line)
    for index, (start, end, date) in enumerate(matches):
        previous_end = matches[index - 1][1] if index else 0
        next_start = matches[index + 1][0] if index + 1 < len(matches) else len(line)
        before, after = line[previous_end:start], line[end:next_start]
        weekday = _printed_weekday(before, after)
        if weekday is not None and weekday != date.weekday():
            continue
        role = None
        if _UPDATE_LABEL.search(before):
            role = UPDATED
        elif _PUBLISH_LABEL.search(before):
            role = PUBLISHED
        cited = role is None and _CITATION.search(before) is not None
        time = _nearby_time(before if index == 0 else "", after)
        yield Stamp(
            date=date,
            time=time,
            role=role,
            row=row,
            residue=letters + (200 if cited and time is None else 0),
            confirmed=weekday is not None,
        )


def _date_matches(line: str, limit: datetime.date) -> list[tuple[int, int, datetime.date]]:
    found: list[tuple[int, int, datetime.date]] = []
    for pattern in _DATE_PATTERNS:
        for match in pattern.finditer(line):
            if any(match.start() < end and start < match.end() for start, end, _ in found):
                continue
            month = int(match["month"]) if match["month"].isdigit() else _month_number(match["month"])
            year = int(match["year"]) + (2000 if len(match["year"]) == 2 else 0)
            date = _date(year, month, int(match["day"]), limit) if month else None
            if date:
                found.append((match.start(), match.end(), date))
    for match in _SHORT_DATE.finditer(line):
        weekday = _printed_weekday(line[: match.start()], "")
        if weekday is None or any(match.start() < end and start < match.end() for start, end, _ in found):
            continue
        for century in (2000, 1900):
            date = _date(century + int(match["year"]), int(match["month"]), int(match["day"]), limit)
            if date and date.weekday() == weekday:
                found.append((match.start(), match.end(), date))
                break
    return sorted(found)


def _printed_weekday(before: str, after: str) -> int | None:
    """The day of the week beside a date, which exposes misread digits."""
    following = _WEEKDAY.match(after)
    if following:
        return _WEEKDAYS[following[1]]
    preceding = _WEEKDAY_BEFORE.search(before)
    if preceding is None:
        return None
    return _WEEKDAYS[preceding["name"]] if preceding["name"] else int(preceding["ordinal"]) - 2


def _nearby_time(before: str, after: str) -> datetime.time | None:
    """The time printed right after a date, or right before it as on X ("2:32 PM · 2 de jan")."""
    after = re.sub(r"^1(?=[0-2]\d[h:][0-5]\d)", "", after).lstrip(" .,")
    bent = _BENT_TIME.match(after)
    match = _TIME.search(after[:45])
    if match and (bent is None or match.start() <= bent.start("hour")):
        return _time(match)
    if bent:
        return _time(bent)
    earlier = list(_TIME.finditer(before[-22:]))
    return _time(earlier[-1]) if earlier else None


def _time(match: re.Match[str]) -> datetime.time:
    hour = int(match["hour"])
    half = match.groupdict().get("half")
    if half and 1 <= hour <= 12:
        hour = hour % 12 + (12 if half.startswith("p") else 0)
    return datetime.time(hour, int(match["minute"]))


def _trust(stamp: Stamp, url_day: datetime.date | None) -> float:
    """Rank a stamp: datelines carry a time and little else; mentions sit inside sentences."""
    score = 1.0
    score += 3 if stamp.role == PUBLISHED else 0
    score += 3 if stamp.time is not None else 0
    score += 2 if stamp.confirmed else 0
    score += 4 if url_day is not None and abs(stamp.date - url_day) <= datetime.timedelta(days=1) else 0
    score -= min(4.0, max(0, stamp.residue - 25) / 12)
    return score - 0.01 * stamp.row


def _month_number(word: str) -> int | None:
    exact = 1 if word == "ja" else _MONTH_BY_NAME.get(word)
    if exact:
        return exact
    if word in _MISREAD_MAY:
        return 5
    if len(word) == 3:
        # The first or last letter is the usual casualty: "lan" and "ian" for "jan", "mal" for "mai".
        near = {
            number
            for name, number in _MONTH_BY_NAME.items()
            if len(name) == 3 and (name[1:] == word[1:] or name[:2] == word[:2]) and word[0] in f"{name[0]}li"
        }
        return near.pop() if len(near) == 1 else None
    if len(word) < 5:
        return None
    best = max(_LONG_MONTHS, key=lambda name: SequenceMatcher(None, name, word).ratio())
    return _MONTH_BY_NAME[best] if SequenceMatcher(None, best, word).ratio() >= 0.8 else None


def _date(year: int, month: int, day: int, limit: datetime.date) -> datetime.date | None:
    """A real date that is not in the future: nothing is quoted before it is published."""
    try:
        value = datetime.date(year, month, day)
    except ValueError:
        return None
    return value if value <= limit else None


def _one_digit_apart(first: datetime.date, second: datetime.date) -> bool:
    return sum(a != b for a, b in zip(first.isoformat(), second.isoformat(), strict=True)) == 1


def _repair(text: str) -> str:
    value = _LETTER_ZERO.sub("0", text.translate(_HOMOGLYPHS))
    value = _MISREAD_H.sub("h", _LETTER_EIGHT.sub("8", _LETTER_ONE.sub("1", value)))
    plain = unicodedata.normalize("NFKD", value.replace("º", "o").replace("°", "o").lower())
    return "".join(char for char in plain if not unicodedata.combining(char))
