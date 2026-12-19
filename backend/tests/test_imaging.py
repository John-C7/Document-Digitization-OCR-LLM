import io

import cv2
import numpy as np
import pytest

from PIL import Image

from docdigitize.errors import InputError
from docdigitize.imaging import (
    PreprocessOptions,
    crop_quad,
    decode,
    estimate_skew,
    normalize_illumination,
    preprocess,
    rotate,
)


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


@pytest.mark.parametrize("mode", ["RGBA", "LA", "P"])
def test_decode_composites_transparency_onto_white(mode):
    rgba = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
    for x in range(15, 25):
        for y in range(10, 30):
            rgba.putpixel((x, y), (0, 0, 0, 255))
    buf = io.BytesIO()
    if mode == "RGBA":
        rgba.save(buf, format="PNG")
    elif mode == "LA":
        rgba.convert("LA").save(buf, format="PNG")
    else:
        pal = Image.new("P", (40, 40), 0)
        pal.putpalette([0, 0, 0, 0, 0, 0] + [255] * (254 * 3))
        for x in range(15, 25):
            for y in range(10, 30):
                pal.putpixel((x, y), 1)
        pal.save(buf, format="PNG", transparency=0)
    out = decode(buf.getvalue(), f"alpha_{mode}.png", max_pages=1, max_side=200)[0]
    assert out.shape == (40, 40, 3)
    assert (out[0, 0] == 255).all()
    assert (out[20, 20] == 0).all()


def test_estimate_skew_guards_single_line_and_ambiguous_inputs():
    line = np.full((128, 800), 250, np.uint8)
    cv2.putText(line, "Single flat line 123", (20, 88), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 30, 3, cv2.LINE_AA)
    assert estimate_skew(line) == 0.0

    # Even in a taller canvas, random unstructured ink has no strong projection peak.
    rng = np.random.default_rng(7)
    dots = np.full((400, 600), 250, np.uint8)
    for _ in range(100):
        cv2.circle(dots, (int(rng.integers(30, 570)), int(rng.integers(30, 370))), 4, 30, -1)
    assert estimate_skew(dots) == 0.0


def test_illumination_and_clahe_gate_clean_scans_and_scale_kernel_for_lines():
    clean = np.full((128, 700), 245, np.uint8)
    cv2.putText(clean, "BOLD TEXT 123", (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 2.3, 30, 10, cv2.LINE_AA)
    assert np.array_equal(normalize_illumination(clean), clean)

    clean_prep = preprocess(cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR), PreprocessOptions())
    assert np.array_equal(clean_prep.normalized, clean)
    assert np.array_equal(clean_prep.enhanced, clean)

    # Low-contrast text still triggers CLAHE.
    faint = np.full((200, 600, 3), 230, np.uint8)
    cv2.putText(faint, "faint text", (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (150, 150, 150), 3, cv2.LINE_AA)
    faint_prep = preprocess(faint, PreprocessOptions())
    assert not np.array_equal(faint_prep.enhanced, faint_prep.normalized)

    # Strong gradient on h=128 bold line crop is flattened without creating depressed-bg halos.
    grad = np.linspace(130, 240, 700)[None, :].repeat(128, axis=0).astype(np.uint8)
    shadowed = grad.copy()
    cv2.putText(shadowed, "BOLD TEXT 123", (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 2.3, 30, 10, cv2.LINE_AA)
    normed = normalize_illumination(shadowed)
    paper_left = normed[:, 5:15].mean()
    paper_right = normed[:, -15:-5].mean()
    assert abs(paper_left - paper_right) < 15.0
    # Dark ink strokes remain clearly darker than paper.
    assert normed[shadowed == 30].mean() < 120.0


def test_sauvola_preserves_thin_punctuation_without_median_blur():
    page = np.full((120, 200, 3), 250, np.uint8)
    page[60, 100] = (20, 20, 20)  # single-pixel period
    page[40, 50:150] = (20, 20, 20)  # 1px horizontal hairline
    prep = preprocess(page, PreprocessOptions(deskew=False, normalize_illumination=False, binarization="sauvola"))
    assert prep.binary[60, 100] == 0
    assert (prep.binary[40, 50:150] == 0).all()


def test_crop_quad_keeps_narrow_glyph_upright_and_fills_with_paper_median():
    img = np.full((240, 240, 3), (220, 230, 240), np.uint8)
    cv2.rectangle(img, (108, 60), (118, 160), (20, 20, 20), -1)
    narrow = crop_quad(img, np.array([[100, 50], [125, 50], [125, 170], [100, 170]], np.float32), pad=4)
    assert narrow.shape[0] > narrow.shape[1]

    # Slightly slanted quad touching the edge: warped corners use the paper median, not black.
    slanted_img = np.full((160, 240, 3), (210, 225, 235), np.uint8)
    cv2.line(slanted_img, (20, 30), (220, 55), (20, 20, 20), 6)
    quad = np.array([[0, 10], [239, 40], [239, 80], [0, 50]], np.float32)
    cropped = crop_quad(slanted_img, quad, pad=12)
    assert np.allclose(cropped[0, 0], [210, 225, 235], atol=2)
    assert np.allclose(cropped[-1, -1], [210, 225, 235], atol=2)
