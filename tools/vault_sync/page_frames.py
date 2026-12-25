"""Find the thin colored frames that a flattened page draws around its pictures.

Some exports merge a whole page into one bitmap, so neither text nor pictures can be
told apart by PDF objects. Designers usually frame quoted material, and a frame is
easy to recognize: four straight lines of one color that meet at the corners.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, NamedTuple

from PIL.Image import Transpose

if TYPE_CHECKING:
    from PIL.Image import Image

type Color = tuple[int, int, int]

MIN_INK = 40
MIN_COSINE = 0.96
MIN_INK_SHARE = 0.25
MIN_WIDTH_SHARE = 0.15
MIN_HEIGHT_SHARE = 0.012
MAX_GAP = 5
CORNER_SLACK = 3
MIN_SATURATION = 40
MAX_LINE_THICKNESS = 6
OUTSIDE = 5
MAX_PAPER_INK = 110


class Frame(NamedTuple):
    """Pixel rectangle, origin at the top-left."""

    left: int
    top: int
    right: int
    bottom: int


class _Run(NamedTuple):
    row: int
    start: int
    end: int
    color: Color


def find_frames(image: Image) -> list[Frame]:
    """Outermost colored rectangles, top to bottom.

    A frame is usually found from its top and bottom lines. When a masthead of another
    color touches one of them, the two sides and the remaining line still give it away.
    """
    rgb = image.convert("RGB")
    upright = _rectangles(rgb, MIN_WIDTH_SHARE, MIN_HEIGHT_SHARE, required_edges=2)
    sideways = _rectangles(rgb.transpose(Transpose.TRANSPOSE), 2 * MIN_HEIGHT_SHARE, MIN_WIDTH_SHARE, required_edges=1)
    found = [*upright, *(Frame(frame.top, frame.left, frame.bottom, frame.right) for frame in sideways)]
    outermost: list[Frame] = []
    for frame in sorted(found, key=_area, reverse=True):
        if not any(_inside(frame, other) for other in outermost):
            outermost.append(frame)
    return sorted(outermost, key=lambda frame: (frame.top, frame.left))


def _rectangles(rgb: Image, min_run_share: float, min_distance_share: float, required_edges: int) -> list[Frame]:
    width, height = rgb.size
    pixels = rgb.tobytes()
    runs = _strongest(_horizontal_runs(pixels, width, height, int(min_run_share * width)))
    frames: list[Frame] = []
    for index, top in enumerate(runs):
        for bottom in runs[index + 1 :]:
            if bottom.row - top.row < min_distance_share * height or not _aligned(top, bottom):
                continue
            left, right = min(top.start, bottom.start), max(top.end, bottom.end) - 1
            frame = Frame(left, top.row, right, bottom.row)
            if not _on_paper(pixels, width, height, frame):
                continue
            if sum(_is_edge(pixels, width, x, top, bottom) for x in (left, right)) >= required_edges:
                frames.append(frame)
                break
    return frames


def _horizontal_runs(pixels: bytes, width: int, height: int, minimum: int) -> Iterator[_Run]:
    probes = range(0, width, max(1, minimum // 2))
    for row in range(height):
        offset = row * width * 3
        covered = -1
        for probe in probes:
            if probe <= covered:
                continue
            color = _at(pixels, offset, probe)
            if max(color) - min(color) < MIN_SATURATION:
                continue
            start = probe
            while start > 0 and _similar(_at(pixels, offset, start - 1), color):
                start -= 1
            end = probe + 1
            while end < width and _similar(_at(pixels, offset, end), color):
                end += 1
            covered = end
            if end - start >= minimum:
                yield _Run(row, start, end, color)


def _strongest(runs: Iterator[_Run]) -> list[_Run]:
    """Keep one row per line; thicker areas are fills, not frames."""
    groups: list[list[_Run]] = []
    for run in runs:
        for group in groups:
            if _extends(group[-1], run):
                group.append(run)
                break
        else:
            groups.append([run])
    return [max(group, key=lambda run: _ink(run.color)) for group in groups if len(group) <= MAX_LINE_THICKNESS]


def _extends(last: _Run, run: _Run) -> bool:
    same_place = abs(run.start - last.start) <= CORNER_SLACK and abs(run.end - last.end) <= CORNER_SLACK
    return run.row - last.row == 1 and same_place and _similar(run.color, last.color)


def _on_paper(pixels: bytes, width: int, height: int, frame: Frame) -> bool:
    """Frames sit on light paper. Shapes inside a photo or a dark background do not."""
    across = range(frame.left, frame.right + 1, max(1, (frame.right - frame.left) // 40))
    down = range(frame.top, frame.bottom + 1, max(1, (frame.bottom - frame.top) // 40))
    sides = (
        [(x, frame.top - OUTSIDE) for x in across],
        [(x, frame.bottom + OUTSIDE) for x in across],
        [(frame.left - OUTSIDE, y) for y in down],
        [(frame.right + OUTSIDE, y) for y in down],
    )
    light = 0
    for points in sides:
        visible = [_ink(_at(pixels, y * width * 3, x)) for x, y in points if 0 <= x < width and 0 <= y < height]
        light += len(visible) > 0 and sum(ink <= MAX_PAPER_INK**2 for ink in visible) >= 0.8 * len(visible)
    return light >= 3


def _aligned(top: _Run, bottom: _Run) -> bool:
    return (
        abs(top.start - bottom.start) <= CORNER_SLACK
        and abs(top.end - bottom.end) <= CORNER_SLACK
        and _similar(top.color, bottom.color)
    )


def _is_edge(pixels: bytes, width: int, x: int, top: _Run, bottom: _Run) -> bool:
    """A continuous line: a gap means two separate frames, one above the other."""
    columns = range(max(0, x - CORNER_SLACK), min(width, x + CORNER_SLACK + 1))
    gap = 0
    for row in range(top.row, bottom.row + 1):
        offset = row * width * 3
        gap = 0 if any(_similar(_at(pixels, offset, column), top.color) for column in columns) else gap + 1
        if gap > MAX_GAP:
            return False
    return True


def _area(frame: Frame) -> int:
    return (frame.right - frame.left) * (frame.bottom - frame.top)


def _inside(frame: Frame, other: Frame) -> bool:
    return (
        other.left <= frame.left + CORNER_SLACK
        and other.top <= frame.top + CORNER_SLACK
        and other.right >= frame.right - CORNER_SLACK
        and other.bottom >= frame.bottom - CORNER_SLACK
    )


def _at(pixels: bytes, offset: int, x: int) -> Color:
    position = offset + 3 * x
    return pixels[position], pixels[position + 1], pixels[position + 2]


def _similar(color: Color, reference: Color) -> bool:
    """Same ink, however much antialiasing or JPEG blended it with the white paper.

    Mixing with white shortens the vector from white to the color without turning it. A
    much paler color is tinted paper, which may lean toward the color of the line.
    """
    red, green, blue = 255 - color[0], 255 - color[1], 255 - color[2]
    other_red, other_green, other_blue = 255 - reference[0], 255 - reference[1], 255 - reference[2]
    ink = red * red + green * green + blue * blue
    if ink < MIN_INK * MIN_INK:
        return False
    dot = red * other_red + green * other_green + blue * other_blue
    other_ink = other_red * other_red + other_green * other_green + other_blue * other_blue
    if ink < MIN_INK_SHARE * MIN_INK_SHARE * other_ink:
        return False
    return dot > 0 and dot * dot >= MIN_COSINE * MIN_COSINE * ink * other_ink


def _ink(color: Color) -> int:
    return sum((255 - channel) ** 2 for channel in color)
