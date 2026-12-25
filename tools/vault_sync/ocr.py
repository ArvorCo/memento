"""Local OCR engines with a content-addressed cache.

Nothing here leaves the machine: Apple Vision runs on-device and Tesseract is a
local binary. Engines receive a rendered image and return positioned lines, so
callers can reason about layout (headline size, reading order) and not only text.
"""

from __future__ import annotations

import csv
import hashlib
import importlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from tools.vault_sync.io_utils import atomic_write_text

if TYPE_CHECKING:
    from PIL.Image import Image

DEFAULT_OCR_LANGUAGES = ("pt-BR", "en-US")
TESSERACT_LANGUAGES = {
    "de": "deu",
    "en": "eng",
    "es": "spa",
    "fr": "fra",
    "it": "ita",
    "pt": "por",
}


@dataclass(frozen=True)
class OcrLine:
    """One recognized line. Geometry is normalized to 0..1 with a top-left origin."""

    text: str
    confidence: float
    left: float
    top: float
    width: float
    height: float


class OcrEngine(Protocol):
    @property
    def name(self) -> str: ...

    def recognize(self, image: Image) -> list[OcrLine]: ...


class AppleVisionOcr:
    """On-device text recognition through the macOS Vision framework."""

    def __init__(self, languages: tuple[str, ...] = DEFAULT_OCR_LANGUAGES) -> None:
        self.languages = languages

    @property
    def name(self) -> str:
        return f"apple-vision:{'+'.join(self.languages)}"

    @staticmethod
    def available() -> bool:
        return sys.platform == "darwin" and importlib.util.find_spec("Vision") is not None

    def recognize(self, image: Image) -> list[OcrLine]:
        # pyobjc builds these modules at runtime, so there is nothing to import statically.
        objc, vision, foundation = (importlib.import_module(name) for name in ("objc", "Vision", "Foundation"))
        payload = _encoded(image, "BMP")
        with objc.autorelease_pool():
            data = foundation.NSData.dataWithBytes_length_(payload, len(payload))
            handler = vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
            request = vision.VNRecognizeTextRequest.alloc().init()
            request.setRecognitionLevel_(vision.VNRequestTextRecognitionLevelAccurate)
            request.setUsesLanguageCorrection_(True)
            request.setRecognitionLanguages_(list(self.languages))
            succeeded, error = handler.performRequests_error_([request], None)
            if not succeeded:
                raise RuntimeError(f"Apple Vision OCR failed: {error}")
            lines = []
            for observation in request.results() or []:
                candidates = observation.topCandidates_(1)
                if not candidates:
                    continue
                box = observation.boundingBox()
                lines.append(
                    OcrLine(
                        text=str(candidates[0].string()).strip(),
                        confidence=round(float(candidates[0].confidence()), 3),
                        left=round(float(box.origin.x), 4),
                        top=round(1.0 - float(box.origin.y) - float(box.size.height), 4),
                        width=round(float(box.size.width), 4),
                        height=round(float(box.size.height), 4),
                    )
                )
        return [line for line in lines if line.text]


class TesseractOcr:
    """Cross-platform fallback that uses the Tesseract binary."""

    def __init__(self, languages: tuple[str, ...] = DEFAULT_OCR_LANGUAGES) -> None:
        self.languages = languages

    @property
    def name(self) -> str:
        return f"tesseract:{'+'.join(self.languages)}"

    @staticmethod
    def available() -> bool:
        return shutil.which("tesseract") is not None

    def recognize(self, image: Image) -> list[OcrLine]:
        codes = [TESSERACT_LANGUAGES.get(value.split("-")[0].lower(), "eng") for value in self.languages]
        completed = subprocess.run(
            ["tesseract", "stdin", "stdout", "--psm", "3", "-l", "+".join(dict.fromkeys(codes)), "tsv"],
            input=_encoded(image, "PNG"),
            capture_output=True,
            check=False,
            timeout=300,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"Tesseract OCR failed: {completed.stderr.decode('utf-8', 'replace').strip()}")
        return parse_tesseract_tsv(completed.stdout.decode("utf-8", "replace"), image.width, image.height)


def parse_tesseract_tsv(payload: str, width: int, height: int) -> list[OcrLine]:
    words: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in csv.DictReader(io.StringIO(payload), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row.get("level") == "5" and (row.get("text") or "").strip():
            words.setdefault((row["block_num"], row["par_num"], row["line_num"]), []).append(row)
    lines = []
    for group in words.values():
        left = min(int(word["left"]) for word in group)
        top = min(int(word["top"]) for word in group)
        right = max(int(word["left"]) + int(word["width"]) for word in group)
        bottom = max(int(word["top"]) + int(word["height"]) for word in group)
        lines.append(
            OcrLine(
                text=" ".join(word["text"].strip() for word in group),
                confidence=round(sum(float(word["conf"]) for word in group) / len(group) / 100, 3),
                left=round(left / width, 4),
                top=round(top / height, 4),
                width=round((right - left) / width, 4),
                height=round((bottom - top) / height, 4),
            )
        )
    return lines


class CachedOcr:
    """Memoize an engine by engine identity and exact pixels, so reruns are resumable."""

    def __init__(self, engine: OcrEngine, directory: Path) -> None:
        self.engine = engine
        self.directory = directory
        self.hits = 0
        self.misses = 0

    @property
    def name(self) -> str:
        return self.engine.name

    def recognize(self, image: Image) -> list[OcrLine]:
        digest = hashlib.sha256()
        digest.update(f"{self.engine.name}|{image.mode}|{image.width}x{image.height}|".encode())
        digest.update(image.tobytes())
        key = digest.hexdigest()
        path = self.directory / key[:2] / f"{key}.json"
        cached = _read_cache(path)
        if cached is not None:
            self.hits += 1
            return cached
        self.misses += 1
        lines = self.engine.recognize(image)
        atomic_write_text(path, json.dumps([asdict(line) for line in lines], ensure_ascii=False))
        return lines


def _read_cache(path: Path) -> list[OcrLine] | None:
    try:
        return [OcrLine(**entry) for entry in json.loads(path.read_text(encoding="utf-8"))]
    except (OSError, ValueError, TypeError):
        return None


def select_ocr_engine(
    languages: tuple[str, ...] = DEFAULT_OCR_LANGUAGES,
    *,
    preferred: str = "auto",
    cache_dir: Path | None = None,
) -> OcrEngine | None:
    """Pick the best local engine, or None when the machine has no OCR at all."""
    engine: OcrEngine | None = None
    if preferred in {"auto", "apple-vision"} and AppleVisionOcr.available():
        engine = AppleVisionOcr(languages)
    elif preferred in {"auto", "tesseract"} and TesseractOcr.available():
        engine = TesseractOcr(languages)
    if engine is not None and cache_dir is not None:
        return CachedOcr(engine, cache_dir)
    return engine


def _encoded(image: Image, image_format: str) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()
