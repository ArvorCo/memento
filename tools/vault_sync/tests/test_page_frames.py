from __future__ import annotations

import io
import unittest

from PIL import Image, ImageDraw
from tools.vault_sync.page_frames import Frame, find_frames

RED = (225, 40, 40)


def page(background: tuple[int, int, int] = (255, 255, 255)) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (600, 800), background)
    return image, ImageDraw.Draw(image)


def as_jpeg(image: Image.Image) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=70)
    return Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")


class PageFramesTests(unittest.TestCase):
    def assert_frames(self, found: list[Frame], expected: list[tuple[int, int, int, int]]) -> None:
        self.assertEqual(len(found), len(expected), found)
        for frame, box in zip(found, expected, strict=True):
            for actual, wanted in zip(frame, box, strict=True):
                self.assertAlmostEqual(actual, wanted, delta=3)

    def test_finds_frames_after_jpeg_compression(self) -> None:
        image, draw = page()
        boxes = [(40, 100, 280, 300), (320, 150, 560, 420)]
        for box in boxes:
            draw.rectangle(box, outline=RED, width=2)
        self.assert_frames(find_frames(as_jpeg(image)), boxes)

    def test_stacked_frames_stay_separate(self) -> None:
        image, draw = page()
        boxes = [(40, 100, 280, 200), (40, 212, 280, 330)]
        for box in boxes:
            draw.rectangle(box, outline=RED, width=2)
        self.assert_frames(find_frames(image), boxes)

    def test_masthead_touching_the_top_line_does_not_hide_the_frame(self) -> None:
        image, draw = page()
        box = (40, 100, 280, 300)
        draw.rectangle((40, 98, 280, 130), fill=(20, 60, 160))
        draw.line((40, 98, 40, 300), fill=RED, width=2)
        draw.line((280, 98, 280, 300), fill=RED, width=2)
        draw.line((40, 300, 280, 300), fill=RED, width=2)
        self.assert_frames(find_frames(image), [box])

    def test_tinted_paper_beside_the_line_does_not_stretch_it(self) -> None:
        image, draw = page()
        box = (40, 100, 280, 300)
        draw.rectangle((281, 280, 330, 320), fill=(215, 221, 239))
        draw.rectangle((30, 301, 60, 340), fill=(215, 221, 239))
        draw.rectangle(box, outline=(30, 60, 160), width=2)
        self.assert_frames(find_frames(image), [box])

    def test_only_the_outer_frame_counts(self) -> None:
        image, draw = page()
        draw.rectangle((40, 100, 280, 400), outline=RED, width=2)
        draw.rectangle((60, 200, 260, 300), outline=RED, width=2)
        self.assert_frames(find_frames(image), [(40, 100, 280, 400)])

    def test_shapes_in_a_dark_background_and_solid_fills_are_not_frames(self) -> None:
        dark, draw = page((20, 20, 30))
        draw.rectangle((40, 100, 280, 300), outline=RED, width=2)
        self.assertEqual(find_frames(dark), [])
        light, draw = page()
        draw.rectangle((40, 100, 280, 300), fill=RED)
        self.assertEqual(find_frames(light), [])


if __name__ == "__main__":
    unittest.main()
