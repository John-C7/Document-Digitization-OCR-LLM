import io

import cv2
import numpy as np
import pytest

from docdigitize.errors import InputError
from docdigitize.imaging import PreprocessOptions, crop_quad, decode, estimate_skew, preprocess, rotate


def text_page(angle=0.0):
    img = np.full((600, 900, 3), 250, np.uint8)
    for i, y in enumerate(range(80, 560, 60)):
        cv2.putText(img, f"handwritten line number {i} of the page", (40, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (30, 30, 30), 2, cv2.LINE_AA)
    return rotate(img, angle) if angle else img


@pytest.mark.parametrize("angle", [-6.0, -2.5, 0.0, 3.0, 7.5])
def test_SC_001_10_projection_profile_deskew_finds_the_angle(angle):
    found = estimate_skew(cv2.cvtColor(text_page(angle), cv2.COLOR_BGR2GRAY))
    assert abs(found + angle) <= 0.6  # rotating by the found angle undoes the skew


def test_SC_001_10_preprocess_keeps_every_stage():
    prep = preprocess(text_page(4.0), PreprocessOptions())
    assert set(prep.stages) == {"original", "deskewed", "normalized", "enhanced", "binary"}
    assert set(np.unique(prep.binary)) <= {0, 255}
    assert abs(prep.skew_deg + 4.0) <= 0.6


def test_SC_004_05_decode_reads_png_and_pdf_and_rejects_junk():
    ok, png = cv2.imencode(".png", text_page())
    assert decode(png.tobytes(), "x.png", max_pages=3, max_side=4000)[0].shape == (600, 900, 3)
    from reportlab.pdfgen import canvas
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    for _ in range(4):
        c.drawString(72, 720, "page")
        c.showPage()
    c.save()
    pages = decode(buf.getvalue(), "x.pdf", max_pages=3, max_side=4000)
    assert len(pages) == 3
    with pytest.raises(InputError):
        decode(b"not an image", "x.png", max_pages=1, max_side=100)


def test_SC_004_05_huge_images_are_scaled_down():
    ok, png = cv2.imencode(".png", np.full((100, 8000, 3), 255, np.uint8))
    assert max(decode(png.tobytes(), "w.png", max_pages=1, max_side=3600)[0].shape[:2]) == 3600


def test_crop_quad_returns_an_upright_strip():
    img = text_page()
    strip = crop_quad(img, np.array([[40, 50], [700, 50], [700, 95], [40, 95]], np.float32), pad=4)
    assert strip.shape[0] < strip.shape[1] and strip.shape[0] >= 45
