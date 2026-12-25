"""When a post shown in a screenshot was published.

A status id encodes the exact second, so the link is the best witness, as long as it
belongs to the post in the picture. The clock printed under a post ("9:52 PM · Mar 20,
2023") tells whether it does: documents often link to a reply or a repost instead.

Phones print a shorter clock ("21:05 • 29 set. 26"). It is weaker evidence, because recent
posts often carry a phone screenshot of an older one: it counts against the link only
when nothing in the picture belongs to the linked post.
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from difflib import SequenceMatcher

from tools.vault_sync.capture_dates import (
    EXACT,
    MONTH_PATTERN,
    OCR,
    POST_ID,
    SINGLE_READING,
    Publication,
    Stamp,
    find_stamps,
    publication,
    vote,
)

LAST_YEAR_OF_SHORT_IDS = 2012
_UTC_OFFSETS = range(-12, 15)
# Abbreviated months that OCR takes for one another: "mar" and "mai", "jun" and "jul".
_MISTAKEN_MONTHS = {3: 5, 5: 3, 6: 7, 7: 6}
_STATUS_AUTHOR = re.compile(r"(?:x|twitter)\.com/(\w+)/status/", re.IGNORECASE)
_HANDLE = re.compile(r"@\W?(\w{2,16})")
POST_CLOCK = re.compile(
    rf"\d{{1,2}}:\d{{2}}\s*(?:[AP]M)?\s*[·•:\-]\s*(?:\d{{1,2}}\D{{0,5}}{MONTH_PATTERN}|{MONTH_PATTERN})", re.IGNORECASE
)

_PHONE_CLOCK = re.compile(
    rf"(?<!\d)(\d{{1,2}}:\d{{2}}\s?(?:[AP]M)?)\s?[·•.\-\u2013\u2014]\s?(\d{{1,2}}\s?(?:de\s)?{MONTH_PATTERN})\s?(?:de\s)?"
    r"(?!20\s\d{2}(?![\d.,]))(0[6-9]|[1-9]\d)(?!\d)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PostDate:
    """``linked_at`` is set when the link leads to a post other than the one pictured."""

    publication: Publication
    linked_at: str | None = None


def date_post(
    exact: datetime.datetime | None,
    readings: Sequence[Sequence[str]],
    url: str | None,
    latest: datetime.date | None = None,
) -> PostDate:
    """Weigh the moment encoded in the link against the clock printed in the picture."""
    trusted = exact if exact is not None and _is_plausible(exact, readings, latest) else None
    if trusted is not None and any(link_settles_date(trusted, reading, latest, url) for reading in readings):
        return PostDate(Publication(trusted.isoformat(), POST_ID, None, EXACT))
    clocks = [
        clocks[-1]
        for reading in readings
        if (clocks := printed_clocks(reading, latest) or phone_clocks(reading, latest))
    ]
    if clocks:
        printed = vote([Publication(clock.iso, OCR, None, SINGLE_READING) for clock in clocks], latest)
        return PostDate(printed, trusted.isoformat() if trusted else None)
    return PostDate(vote([publication(reading, url, latest) for reading in readings], latest))


def link_settles_date(
    exact: datetime.datetime, texts: Sequence[str], latest: datetime.date | None = None, url: str | None = None
) -> bool:
    """Nothing printed contradicts the link."""
    clocks = printed_clocks(texts, latest)
    if clocks:
        return any(_same_moment(exact, clock) for clock in clocks)
    clocks = phone_clocks(texts, latest)
    return (
        not clocks
        or any(_same_moment(exact, clock) for clock in clocks)
        or _shows_linked_post(exact, texts, latest, url)
    )


def printed_clocks(texts: Sequence[str], latest: datetime.date | None = None) -> list[Stamp]:
    """Full clocks, which only the main post of a screenshot shows."""
    found = [stamp for text in texts if POST_CLOCK.search(text) for stamp in find_stamps([text], latest)]
    return [stamp for stamp in found if stamp.time is not None]


def phone_clocks(texts: Sequence[str], latest: datetime.date | None = None) -> list[Stamp]:
    """Clocks of the phone app, whose year has two digits."""
    return printed_clocks([_PHONE_CLOCK.sub(r"\1 · \2 20\3", text) for text in texts], latest)


def _shows_linked_post(
    exact: datetime.datetime, texts: Sequence[str], latest: datetime.date | None, url: str | None
) -> bool:
    """The author of the linked post, or its day, is printed in the picture."""
    author = _STATUS_AUTHOR.search(url or "")
    handles = _HANDLE.findall("\n".join(texts).lower())
    if author and any(SequenceMatcher(None, author[1].lower(), handle).ratio() >= 0.75 for handle in handles):
        return True
    day = datetime.timedelta(days=1)
    return any(abs(stamp.date - exact.date()) <= day for stamp in find_stamps(texts, latest))


def _same_moment(exact: datetime.datetime, clock: Stamp) -> bool:
    """The printed clock is local, so any whole-hour offset from UTC will do."""
    if clock.time is None:
        return False
    days = [clock.date]
    if clock.date.month in _MISTAKEN_MONTHS:
        with suppress(ValueError):
            days.append(clock.date.replace(month=_MISTAKEN_MONTHS[clock.date.month]))
    for day in days:
        printed = datetime.datetime.combine(day, clock.time, tzinfo=datetime.UTC)
        minutes = (printed - exact).total_seconds() / 60
        hours = round(minutes / 60)
        if hours in _UTC_OFFSETS and abs(minutes - 60 * hours) <= 1.5:
            return True
    return False


def _is_plausible(exact: datetime.datetime, readings: Sequence[Sequence[str]], latest: datetime.date | None) -> bool:
    """Links lose or gain digits when copied: the id then points to 2010-2012 or to the future."""
    limit = (latest or datetime.datetime.now(tz=datetime.UTC).date()) + datetime.timedelta(days=1)
    if exact.date() > limit:
        return False
    if exact.year > LAST_YEAR_OF_SHORT_IDS:
        return True
    return any(stamp.date.year == exact.year for reading in readings for stamp in find_stamps(reading, latest))
