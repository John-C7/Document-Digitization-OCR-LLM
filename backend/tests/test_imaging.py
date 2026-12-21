import io

import cv2
import numpy as np
import pytest
from PIL import Image

from docdigitize.errors import InputError
from docdigitize.imaging import (
    PreprocessOptions,
    analyze_image_quality,
    correct_perspective,
    crop_quad,
    decode,
    denoise_conservative,
    detect_page_quad,
    estimate_skew,
    generate_views,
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


def _skewed_page_on_dark_bg():
    img = np.full((600, 800, 3), 25, np.uint8)
    quad = np.array([[130, 80], [670, 55], [720, 520], [80, 540]], dtype=np.int32)
    cv2.fillConvexPoly(img, quad, (245, 245, 245))
    cv2.putText(img, "Sample Page", (200, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (30, 30, 30), 3, cv2.LINE_AA)
    return img, quad.astype(np.float32)


def test_analyze_image_quality_clean_and_degraded_cases():
    clean = text_page()
    q_clean = analyze_image_quality(clean)
    assert q_clean.width == 900 and q_clean.height == 600
    assert not q_clean.low_resolution
    assert not q_clean.is_blurry
    assert not q_clean.is_noisy
    assert not q_clean.uneven_illumination
    assert not q_clean.is_skewed
    assert q_clean.exposure_issue == "none"

    # Grayscale input works too.
    q_gray = analyze_image_quality(cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY))
    assert q_gray.width == 900 and q_gray.height == 600
    assert q_gray.exposure_issue == "none"

    # Empty image handled safely.
    q_empty = analyze_image_quality(np.empty((0, 0, 3), np.uint8))
    assert q_empty.width == 0 and q_empty.low_resolution and q_empty.is_blurry

    # Blurred image.
    blurred = cv2.GaussianBlur(clean, (21, 21), 6.0)
    q_blur = analyze_image_quality(blurred)
    assert q_blur.is_blurry
    assert q_blur.laplacian_var < q_clean.laplacian_var

    # Noisy image (250 white clips positive noise; grayscale conversion averages 3 channels).
    rng = np.random.default_rng(42)
    noisy = np.clip(clean.astype(np.float32) + rng.normal(0, 22, clean.shape), 0, 255).astype(np.uint8)
    q_noisy = analyze_image_quality(noisy)
    assert q_noisy.is_noisy
    assert q_noisy.noise_sigma > 8.0

    # Underexposed dark image.
    dark = np.full((500, 700, 3), 65, np.uint8)
    cv2.putText(dark, "dark scan", (60, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (10, 10, 10), 2, cv2.LINE_AA)
    q_dark = analyze_image_quality(dark)
    assert q_dark.exposure_issue == "underexposed"

    # Low-contrast image (bright background, faint text).
    faint = np.full((500, 700, 3), 240, np.uint8)
    cv2.putText(faint, "faint text", (60, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (210, 210, 210), 3, cv2.LINE_AA)
    q_faint = analyze_image_quality(faint)
    assert q_faint.low_contrast

    # Uneven illumination / shadow gradient.
    grad = np.linspace(110, 245, 700)[None, :].repeat(500, axis=0).astype(np.uint8)
    shadow_bgr = cv2.cvtColor(grad, cv2.COLOR_GRAY2BGR)
    cv2.putText(shadow_bgr, "shadow text", (60, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (25, 25, 25), 3, cv2.LINE_AA)
    q_shadow = analyze_image_quality(shadow_bgr)
    assert q_shadow.uneven_illumination


def test_denoise_conservative_reduces_noise_and_preserves_strokes():
    base = np.full((200, 300), 240, np.uint8)
    cv2.putText(base, "Hi.", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 20, 4, cv2.LINE_AA)
    rng = np.random.default_rng(123)
    noisy = np.clip(base.astype(np.float32) + rng.normal(0, 18, base.shape), 0, 255).astype(np.uint8)
    denoised = denoise_conservative(noisy)
    assert denoised.shape == noisy.shape and denoised.dtype == noisy.dtype
    flat_mask = base == 240
    assert float(denoised[flat_mask].std()) < float(noisy[flat_mask].std())
    assert float(denoised[base == 20].mean()) < 80.0


def test_detect_page_quad_and_correct_perspective():
    scene, _ = _skewed_page_on_dark_bg()
    quad = detect_page_quad(scene)
    assert quad is not None and quad.shape == (4, 2)
    warped = correct_perspective(scene, quad)
    assert warped.ndim == 3 and warped.shape[0] > 300 and warped.shape[1] > 400
    # Corners of the warped page should now be bright paper, not dark background.
    assert float(warped[15, 15].mean()) > 200.0
    assert float(warped[-15, -15].mean()) > 200.0

    # Plain white page with text should not falsely detect a page quad.
    assert detect_page_quad(text_page()) is None

    # Steep trapezoid quad must produce 4 distinct ordered corners (no duplicate vertices).
    from docdigitize.imaging import _order_quad_corners
    trap = np.array([[10, 10], [90, 0], [80, 100], [0, 20]], dtype=np.float32)
    ordered = _order_quad_corners(trap)
    assert len({(float(x), float(y)) for x, y in ordered}) == 4

    # Sparse clean white scan (bg=255, <5% ink) is not falsely overexposed or low-contrast.
    sparse = np.full((600, 900, 3), 255, np.uint8)
    cv2.putText(sparse, "Hi", (80, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2, cv2.LINE_AA)
    q_sparse = analyze_image_quality(sparse)
    assert q_sparse.exposure_issue == "none"
    assert not q_sparse.low_contrast


def test_preprocess_applied_stages_and_options():
    clean = np.full((200, 700, 3), 245, np.uint8)
    cv2.putText(clean, "BOLD TEXT 123", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 2.3, (30, 30, 30), 10, cv2.LINE_AA)
    clean_prep = preprocess(clean, PreprocessOptions())
    assert clean_prep.quality is not None
    assert "deskew" not in clean_prep.applied_stages
    assert "normalize_illumination" not in clean_prep.applied_stages
    assert "clahe" not in clean_prep.applied_stages
    assert "denoise" not in clean_prep.applied_stages
    assert "binarize:sauvola" in clean_prep.applied_stages
    assert clean_prep.views == {}

    # clahe=False skips CLAHE even on low-contrast input.
    faint = np.full((200, 600, 3), 230, np.uint8)
    cv2.putText(faint, "faint text", (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (150, 150, 150), 3, cv2.LINE_AA)
    no_clahe = preprocess(faint, PreprocessOptions(clahe=False))
    assert "clahe" not in no_clahe.applied_stages
    assert np.array_equal(no_clahe.enhanced, no_clahe.normalized)

    # denoise=True and multi_view=True are recorded and populate views.
    opts = PreprocessOptions(denoise=True, multi_view=True, binarization="otsu")
    prep = preprocess(clean, opts)
    assert "denoise" in prep.applied_stages
    assert "binarize:otsu" in prep.applied_stages
    assert "multi_view" in prep.applied_stages
    assert set(prep.views) == {"original", "normalized", "enhanced", "binary"}
    assert set(generate_views(prep)) == {"original", "normalized", "enhanced", "binary"}

    # perspective_correct=True rectifies a clearly skewed page quad.
    scene, _ = _skewed_page_on_dark_bg()
    p_prep = preprocess(scene, PreprocessOptions(perspective_correct=True, deskew=False))
    assert "perspective_correct" in p_prep.applied_stages
    assert p_prep.quality is not None and p_prep.quality.has_perspective_distortion
