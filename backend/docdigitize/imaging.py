"""Decoding uploads and the preprocessing stages.

Each stage is kept as an image so the studio can show what every step did. Engines read the stage
that suits them (see engines/*.py): PP-OCRv6 was trained on natural photos and reads the
illumination-normalised greyscale best; Tesseract wants the binarised page; the CRNN reads the
contrast-enhanced greyscale.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import security
from .errors import InputError

IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp", "image/tiff", "image/bmp"}


def _to_rgb(im: Image.Image) -> Image.Image:
    """Convert a PIL image to RGB, compositing any alpha or transparency onto white."""
    if im.mode in ("RGBA", "LA", "PA", "RGBa", "La") or (
        im.mode in ("P", "L", "RGB") and "transparency" in im.info
    ):
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return im.convert("RGB")


def decode(
    data: bytes,
    filename: str,
    *,
    max_pages: int,
    max_side: int,
    strict_page_limit: bool = False,
    max_pixels: int = 40_000_000,
    max_dimension: int = 16_000,
) -> list[np.ndarray]:
    """Bytes of an image or a PDF -> one BGR array per page, upright, longest side <= max_side."""
    limits = security.UploadLimits(
        max_upload_bytes=max(len(data), 1),
        max_pdf_pages=max_pages,
        max_image_pixels=max_pixels,
        max_image_dimension=max_dimension,
    )
    safe_name, kind = security.validate_upload(data, filename, limits=limits)
    if kind == "pdf":
        pages = _decode_pdf(
            data,
            max_pages,
            strict_page_limit=strict_page_limit,
            max_pixels=max_pixels,
            max_dimension=max_dimension,
        )
    else:
        try:
            with Image.open(io.BytesIO(data)) as raw_im:
                transparency = raw_im.info.get("transparency")
                im = ImageOps.exif_transpose(raw_im)  # phone photos store rotation in EXIF, not in the pixels
                if transparency is not None and "transparency" not in im.info:
                    im.info["transparency"] = transparency
                im = _to_rgb(im)
        except Exception as ex:  # PIL raises many types for corrupt or unsupported files
            raise InputError(f"Couldn't read {safe_name!r} as an image or PDF ({type(ex).__name__}).") from ex
        pages = [cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)]
    return [_limit(p, max_side) for p in pages]


def _decode_pdf(
    data: bytes,
    max_pages: int,
    *,
    strict_page_limit: bool = False,
    max_pixels: int = 40_000_000,
    max_dimension: int = 16_000,
) -> list[np.ndarray]:
    import pypdfium2 as pdfium

    render_scale = 200 / 72  # 200 dpi: enough for handwriting, small enough for CPU
    try:
        pdf = pdfium.PdfDocument(data)
    except Exception as ex:
        raise InputError("Couldn't open the PDF. Is it password-protected or damaged?") from ex
    try:
        page_count = len(pdf)
        if page_count == 0:
            raise InputError("The PDF has no pages.")
        if strict_page_limit and page_count > max_pages:
            raise InputError(f"The PDF has {page_count} pages, exceeding the limit of {max_pages}.")
        out = []
        for i in range(min(page_count, max_pages)):
            page = None
            bitmap = None
            try:
                page = pdf[i]
                width_pt, height_pt = page.get_size()
                security.validate_pdf_dimensions(
                    width_pt,
                    height_pt,
                    render_scale,
                    max_pixels=max_pixels,
                    max_dim=max_dimension,
                )
                bitmap = page.render(scale=render_scale)
                out.append(cv2.cvtColor(np.asarray(_to_rgb(bitmap.to_pil())), cv2.COLOR_RGB2BGR))
            except InputError:
                raise
            except Exception as ex:
                raise InputError(f"Couldn't render PDF page {i + 1} ({type(ex).__name__}).") from ex
            finally:
                if bitmap is not None and hasattr(bitmap, "close"):
                    bitmap.close()
                if page is not None and hasattr(page, "close"):
                    page.close()
        return out
    finally:
        if hasattr(pdf, "close"):
            pdf.close()


def _limit(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    if max(h, w) <= max_side:
        return img
    f = max_side / max(h, w)
    return cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------------------------
# Preprocessing & Quality Analysis
# ---------------------------------------------------------------------------------------------

_IMMERKAER_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)


@dataclass
class ImageQualityReport:
    width: int
    height: int
    low_resolution: bool
    laplacian_var: float
    is_blurry: bool
    contrast_score: float
    low_contrast: bool
    noise_sigma: float
    is_noisy: bool
    bg_std: float
    bg_range: float
    bg_median: float
    uneven_illumination: bool
    skew_deg: float
    is_skewed: bool
    overexposed_pct: float
    underexposed_pct: float
    exposure_issue: str  # none | overexposed | underexposed | both
    perspective_score: float
    has_perspective_distortion: bool


@dataclass
class PreprocessOptions:
    deskew: bool = True
    normalize_illumination: bool = True
    binarization: str = "sauvola"  # sauvola | otsu
    adaptive: bool = True
    clahe: bool = True
    denoise: bool = False
    perspective_correct: bool = False
    multi_view: bool = False


@dataclass
class Prepared:
    """The page after each stage. `color` is the deskewed colour page, which PP-OCRv6 reads."""
    original: np.ndarray
    color: np.ndarray
    gray: np.ndarray
    normalized: np.ndarray
    enhanced: np.ndarray
    binary: np.ndarray
    skew_deg: float = 0.0
    stages: dict[str, np.ndarray] = field(default_factory=dict)
    applied_stages: list[str] = field(default_factory=list)
    quality: ImageQualityReport | None = None
    views: dict[str, np.ndarray] = field(default_factory=dict)


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.size == 0 or img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[2] == 1:
        return img[:, :, 0]
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _estimate_noise_sigma(gray: np.ndarray) -> float:
    """Fast noise sigma estimator using Immerkaer's kernel and MAD (robust to sharp text edges)."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    resp = cv2.filter2D(gray.astype(np.float64), cv2.CV_64F, _IMMERKAER_KERNEL)
    inner = resp[1:-1, 1:-1]
    if inner.size == 0:
        return 0.0
    # For N(0, sigma^2), kernel response has std = 6 * sigma; MAD / 0.67449 estimates std robustly.
    mad = float(np.median(np.abs(inner)))
    return mad / (6.0 * 0.67448975)


def _order_quad_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 distinct points as [tl, tr, br, bl] float32 (top-2/bottom-2 by y, then by x)."""
    p = pts.reshape(4, 2).astype(np.float32)
    by_y = p[np.argsort(p[:, 1], kind="mergesort")]
    top = by_y[:2][np.argsort(by_y[:2, 0], kind="mergesort")]
    bottom = by_y[2:][np.argsort(by_y[2:, 0], kind="mergesort")]
    return np.array([top[0], top[1], bottom[1], bottom[0]], dtype=np.float32)


def detect_page_quad(bgr: np.ndarray) -> np.ndarray | None:
    """Conservative page-boundary detector returning [tl, tr, br, bl] in original coords, or None."""
    if bgr.size == 0:
        return None
    h, w = bgr.shape[:2]
    if min(h, w) < 64:
        return None
    small = _limit(bgr, 1000)
    sh, sw = small.shape[:2]
    gray = _to_gray(small)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    img_area = float(sw * sh)
    sx, sy = w / sw, h / sh
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
        area = cv2.contourArea(c)
        ratio = area / img_area
        if ratio < 0.25 or ratio > 0.96:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            pts = approx.reshape(4, 2).astype(np.float32)
            pts[:, 0] *= sx
            pts[:, 1] *= sy
            return _order_quad_corners(pts)
    return None


def _quad_perspective_score(quad: np.ndarray, w: int, h: int) -> float:
    """Measure deviation of a quad from an axis-aligned rectangle (0 = rectangular, 1 = severe)."""
    if w <= 0 or h <= 0:
        return 0.0
    tl, tr, br, bl = _order_quad_corners(quad)
    top = float(np.linalg.norm(tr - tl))
    bottom = float(np.linalg.norm(br - bl))
    left = float(np.linalg.norm(bl - tl))
    right = float(np.linalg.norm(br - tr))
    h_ratio = abs(top - bottom) / max(top, bottom, 1.0)
    v_ratio = abs(left - right) / max(left, right, 1.0)
    pts = [tl, tr, br, bl]
    max_angle_dev = 0.0
    for i in range(4):
        v1 = pts[(i - 1) % 4] - pts[i]
        v2 = pts[(i + 1) % 4] - pts[i]
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom > 1e-6:
            cos_theta = float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
            max_angle_dev = max(max_angle_dev, abs(cos_theta))
    return float(np.clip(max(h_ratio, v_ratio, max_angle_dev), 0.0, 1.0))


def correct_perspective(bgr: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Four-point perspective warp to an upright rectangle."""
    if bgr.size == 0:
        return bgr.copy()
    ordered = _order_quad_corners(quad)
    if not np.all(np.isfinite(ordered)) or abs(float(cv2.contourArea(ordered))) < 1.0:
        return bgr.copy()
    tl, tr, br, bl = ordered
    out_w = max(1, int(round(max(float(np.linalg.norm(tr - tl)), float(np.linalg.norm(br - bl))))))
    out_h = max(1, int(round(max(float(np.linalg.norm(bl - tl)), float(np.linalg.norm(br - tr))))))
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(ordered, dst)
    return cv2.warpPerspective(bgr, m, (out_w, out_h), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


def denoise_conservative(gray: np.ndarray) -> np.ndarray:
    """Light bilateral filter that suppresses sensor noise while preserving edges and thin strokes."""
    if gray.size == 0:
        return gray.copy()
    return cv2.bilateralFilter(gray, d=5, sigmaColor=25, sigmaSpace=25)


def generate_views(prep: Prepared) -> dict[str, np.ndarray]:
    """Return the four canonical preprocessing views for multi-view inspection or OCR fallback."""
    return {
        "original": prep.original,
        "normalized": prep.normalized,
        "enhanced": prep.enhanced,
        "binary": prep.binary,
    }


def _analyze_image_quality(
    bgr: np.ndarray,
    *,
    gray: np.ndarray | None = None,
    quad: np.ndarray | None = None,
    detect_quad: bool = True,
    skew_deg: float | None = None,
    small: np.ndarray | None = None,
    bg_stats: tuple[float, float, float] | None = None,
) -> ImageQualityReport:
    if bgr.size == 0:
        return ImageQualityReport(
            width=0, height=0, low_resolution=True,
            laplacian_var=0.0, is_blurry=True,
            contrast_score=0.0, low_contrast=True,
            noise_sigma=0.0, is_noisy=False,
            bg_std=0.0, bg_range=0.0, bg_median=0.0, uneven_illumination=False,
            skew_deg=0.0, is_skewed=False,
            overexposed_pct=0.0, underexposed_pct=0.0, exposure_issue="underexposed",
            perspective_score=0.0, has_perspective_distortion=False,
        )
    h, w = bgr.shape[:2]
    gray_full = gray if gray is not None else _to_gray(bgr)
    small = _limit(gray_full, 1000) if small is None else small

    low_res = min(w, h) < 400 or max(w, h) < 600
    lap_var = float(cv2.Laplacian(small, cv2.CV_64F).var()) if small.size else 0.0
    p1, p5, p95, p99 = (float(v) for v in np.percentile(small, [1, 5, 95, 99])) if small.size else (0.0, 0.0, 0.0, 0.0)
    contrast_score = max(0.0, p95 - p5)
    noise_sigma = _estimate_noise_sigma(small)
    bg_std, bg_range, bg_median = _background_stats(small) if bg_stats is None else bg_stats
    uneven_illum = bg_std >= 8.0 or bg_range >= 25.0

    # Sparse clean scans (<5% ink on white paper) have p5 == p95 == 255; check p1/p99 and ink pixels.
    ink = small[small < bg_median - 40.0] if small.size else np.empty(0)
    if contrast_score < 80.0 and ink.size >= max(1, int(0.0005 * small.size)):
        contrast_score = max(contrast_score, bg_median - float(np.median(ink)), p99 - p1)
    elif contrast_score < 80.0 and (p99 - p1) > contrast_score:
        contrast_score = max(contrast_score, p99 - p1)

    skew = estimate_skew(small) if skew_deg is None else float(skew_deg)

    over_pct = float(np.mean(small >= 250) * 100.0) if small.size else 0.0
    under_pct = float(np.mean(small <= 10) * 100.0) if small.size else 0.0
    is_over = bg_median >= 250.0 and contrast_score < 80.0
    is_under = bg_median < 120.0 or under_pct > 25.0
    if is_over and is_under:
        exposure_issue = "both"
    elif is_over:
        exposure_issue = "overexposed"
    elif is_under:
        exposure_issue = "underexposed"
    else:
        exposure_issue = "none"

    found_quad = detect_page_quad(bgr) if (quad is None and detect_quad) else quad
    persp_score = _quad_perspective_score(found_quad, w, h) if found_quad is not None else 0.0

    return ImageQualityReport(
        width=w,
        height=h,
        low_resolution=low_res,
        laplacian_var=round(lap_var, 2),
        is_blurry=lap_var < 100.0,
        contrast_score=round(contrast_score, 2),
        low_contrast=contrast_score < 120.0,
        noise_sigma=round(noise_sigma, 2),
        is_noisy=noise_sigma > 8.0,
        bg_std=round(bg_std, 2),
        bg_range=round(bg_range, 2),
        bg_median=round(bg_median, 2),
        uneven_illumination=uneven_illum,
        skew_deg=skew,
        is_skewed=abs(skew) >= 1.0,
        overexposed_pct=round(over_pct, 2),
        underexposed_pct=round(under_pct, 2),
        exposure_issue=exposure_issue,
        perspective_score=round(persp_score, 3),
        has_perspective_distortion=persp_score >= 0.08,
    )


def analyze_image_quality(bgr: np.ndarray) -> ImageQualityReport:
    """Analyze resolution, blur, contrast, noise, illumination, skew, exposure, and perspective."""
    return _analyze_image_quality(bgr)


def estimate_skew(gray: np.ndarray, max_deg: float = 28.0) -> float:
    """Wide-angle 3-stage projection-profile skew estimator (coarse 2° -> medium 0.5° -> fine 0.1°).

    Uses backward-mapped ``cv2.warpAffine`` + ``cv2.reduce`` on a compact ``{0, 1}`` ink mask
    (360 px coarse -> 700 px medium -> 1000 px fine) to avoid rational-slope lattice aliasing
    on dark-bordered photos while staying fast and preserving strict peak-ratio rejection on
    upright, blank, single-line, and unstructured pages.
    """
    small = _limit(gray, 1000)
    h, w = small.shape[:2]
    # Guard against single-line or low-height strip crops where projection profiles are noisy.
    if h < 160 or (h < 300 and w / max(h, 1) >= 4.0):
        return 0.0
    ink = cv2.threshold(small, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    if float(ink.mean()) < (0.5 / 255.0):  # blank page
        return 0.0

    def _make_scorer(mask: np.ndarray):
        mh, mw = mask.shape[:2]
        centre = (mw / 2.0, mh / 2.0)
        warped_buf = np.empty((mh, mw), dtype=np.uint8)

        def _score(deg: float) -> float:
            if deg == 0.0:
                src = mask
            else:
                m = cv2.getRotationMatrix2D(centre, deg, 1.0)
                cv2.warpAffine(mask, m, (mw, mh), dst=warped_buf, flags=cv2.INTER_NEAREST)
                src = warped_buf
            rows = cv2.reduce(src, 1, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel()
            diff = np.diff(rows).astype(np.float64)
            return float(np.dot(diff, diff))

        return _score

    # Stage 1: coarse 2.0° sweep on a 360 px mask (at most 29 small warps for ±28°).
    coarse_mask = _limit(ink, 360)
    score_coarse = _make_scorer(coarse_mask)
    coarse_angles = np.arange(-max_deg, max_deg + 0.01, 2.0)
    coarse_scores = [score_coarse(float(a)) for a in coarse_angles]
    coarse_median = float(np.median(coarse_scores))
    coarse_zero = score_coarse(0.0)
    if coarse_zero <= 0.0 or coarse_median <= 0.0:
        return 0.0

    ranked_indices = np.argsort(coarse_scores)[::-1]
    top_candidates: list[float] = []
    for idx in ranked_indices:
        ang = float(coarse_angles[int(idx)])
        if all(abs(ang - prev) >= 4.0 for prev in top_candidates):
            top_candidates.append(ang)
            if len(top_candidates) == 2:
                break

    # Stage 2: medium 0.5° refinement at 700 px around the top 2 separated coarse peaks.
    med_mask = _limit(ink, 700)
    score_med = _make_scorer(med_mask)
    zero_score = score_med(0.0)
    if zero_score <= 0.0:
        return 0.0

    med_angles_set: set[float] = set()
    for peak in top_candidates:
        lo = max(-max_deg, peak - 2.0)
        hi = min(max_deg, peak + 2.0)
        for a in np.arange(lo, hi + 0.01, 0.5):
            med_angles_set.add(round(float(a), 2))
    med_angles = sorted(med_angles_set)
    med_scores = [score_med(a) for a in med_angles]
    best_med_idx = int(np.argmax(med_scores))
    best_med = float(med_angles[best_med_idx])
    best_score = float(med_scores[best_med_idx])

    # Baseline median from the coarse full-range sweep scaled to medium 0° prevents false rotations.
    scale_ratio = zero_score / coarse_zero
    med_median_est = coarse_median * scale_ratio
    if best_score / zero_score < 1.5 or best_score / max(med_median_est, 1e-6) < 2.0:
        return 0.0

    # Stage 3: fine 0.1° refinement at 1000 px around the winning medium angle.
    score_fine = _make_scorer(ink)
    fine_lo = max(-max_deg, best_med - 0.5)
    fine_hi = min(max_deg, best_med + 0.5)
    fine = max(np.arange(fine_lo, fine_hi + 0.01, 0.1), key=lambda a: score_fine(float(a)))
    return round(float(fine), 1)


def rotate(img: np.ndarray, deg: float) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _background_stats(gray: np.ndarray) -> tuple[float, float, float]:
    """Coarse per-cell 90th-percentile paper brightness stats: (std, range, median)."""
    h, w = gray.shape[:2]
    rows = min(6, max(1, h // 32))
    cols = min(6, max(1, w // 32))
    if rows * cols < 4:
        med = float(np.percentile(gray, 90)) if gray.size else 255.0
        return 0.0, 0.0, med
    samples: list[float] = []
    for r in range(rows):
        y0, y1 = (r * h) // rows, ((r + 1) * h) // rows
        for c in range(cols):
            x0, x1 = (c * w) // cols, ((c + 1) * w) // cols
            cell = gray[y0:y1, x0:x1]
            if cell.size:
                samples.append(float(np.percentile(cell, 90)))
    if not samples:
        return 0.0, 0.0, 255.0
    return float(np.std(samples)), float(max(samples) - min(samples)), float(np.median(samples))


def _illumination_kernel(h: int, w: int) -> int:
    """Odd morphological closing kernel size scaled to line height / image dimensions."""
    min_dim = min(h, w)
    if h < 250 or w / max(h, 1) > 3.5:
        # Line or strip crops: strokes span most of the height, so scale with h to avoid halos.
        k = max(15, h // 3)
    else:
        k = max(31, min_dim // 15)
    k = min(k, 75, max(3, min_dim)) | 1
    if k > min_dim:
        k = max(3, min_dim - (1 if min_dim % 2 == 0 else 0))
    return k


def normalize_illumination(
    gray: np.ndarray,
    *,
    bg_stats: tuple[float, float, float] | None = None,
) -> np.ndarray:
    """Divide by an estimate of the paper (a large closing removes the ink, a blur smooths it).
    Flattens shadows, gradients from phone flash and yellowed paper while keeping stroke contrast.
    Skips clean, evenly lit pages to avoid degrading crisp scans."""
    h, w = gray.shape[:2]
    if min(h, w) < 16:
        return gray.copy()
    bg_std, bg_range, bg_median = _background_stats(gray) if bg_stats is None else bg_stats
    if bg_std < 8.0 and bg_range < 25.0 and bg_median >= 200.0:
        return gray.copy()
    # Low-frequency paper illumination is accurately captured at 500 px for full pages
    # (line/strip crops keep native height / 1000 px cap to avoid halos).
    work_max = 500 if min(h, w) >= 400 and max(h, w) >= 600 else 1000
    small = _limit(gray, work_max)
    sh, sw = small.shape[:2]
    k = _illumination_kernel(sh, sw)
    background = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    background = cv2.GaussianBlur(background, (0, 0), k / 2)
    if (sh, sw) != (h, w):
        background = cv2.resize(background, (w, h), interpolation=cv2.INTER_LINEAR)
    flat = cv2.divide(gray, np.maximum(background, 1), scale=255)
    return np.clip(flat, 0, 255).astype(np.uint8)


def _needs_clahe(gray: np.ndarray) -> bool:
    """Apply CLAHE only for low-contrast or dim images; skip blank pages and crisp scans."""
    if gray.size == 0 or float(gray.std()) < 2.0:
        return False
    bg = float(np.percentile(gray, 90))
    ink = gray[gray < bg - 40]
    if ink.size < max(1, int(0.0005 * gray.size)):
        return True
    contrast = bg - float(np.median(ink))
    return contrast < 140.0 or bg < 210.0


def sauvola(gray: np.ndarray, window: int = 31, k: float = 0.2) -> np.ndarray:
    """Sauvola thresholding (T = m * (1 + k (s/R - 1))), computed with float32 box filters.
    Handles uneven ink density better than one global Otsu threshold while halving memory bandwidth."""
    g = gray.astype(np.float32)
    mean = cv2.boxFilter(g, cv2.CV_32F, (window, window))
    sq = cv2.boxFilter(g * g, cv2.CV_32F, (window, window))
    std = np.sqrt(np.maximum(sq - mean * mean, np.float32(0.0)))
    t = mean * (np.float32(1.0) + np.float32(k) * (std * np.float32(1.0 / 128.0) - np.float32(1.0)))
    return np.where(g > t, np.uint8(255), np.uint8(0))


def preprocess(bgr: np.ndarray, opts: PreprocessOptions) -> Prepared:
    gray0 = _to_gray(bgr)
    small0 = _limit(gray0, 1000) if gray0.size else gray0
    bg_stats0 = _background_stats(small0) if small0.size else (0.0, 0.0, 255.0)
    quad = detect_page_quad(bgr)
    skew_est = estimate_skew(small0) if opts.deskew else 0.0
    quality = _analyze_image_quality(
        bgr,
        gray=gray0,
        quad=quad,
        detect_quad=False,
        skew_deg=skew_est if opts.deskew else None,
        small=small0,
        bg_stats=bg_stats0,
    )
    applied_stages: list[str] = []

    working = bgr
    if opts.perspective_correct and quad is not None and quality.perspective_score >= 0.08:
        working = correct_perspective(working, quad)
        applied_stages.append("perspective_correct")
        if opts.deskew:
            skew_est = estimate_skew(_to_gray(working))

    skew = skew_est if opts.deskew else 0.0
    # Under 1° the recognisers don't care, and resampling would only soften the strokes.
    if abs(skew) >= 1.0:
        color = rotate(working, skew)
        applied_stages.append("deskew")
    else:
        color = working

    gray_d = gray0 if color is bgr else _to_gray(color)
    reuse_bg_stats: tuple[float, float, float] | None = bg_stats0 if gray_d is gray0 else None
    if opts.denoise or (opts.adaptive and quality.noise_sigma > 15.0):
        denoised = denoise_conservative(gray_d)
        applied_stages.append("denoise")
        reuse_bg_stats = None
    else:
        denoised = gray_d

    if opts.normalize_illumination:
        normalized = normalize_illumination(denoised, bg_stats=reuse_bg_stats)
        if not np.array_equal(normalized, denoised):
            applied_stages.append("normalize_illumination")
    else:
        normalized = denoised

    if opts.clahe and (not opts.adaptive or _needs_clahe(normalized)):
        enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(normalized)
        applied_stages.append("clahe")
    else:
        enhanced = normalized

    if opts.binarization == "otsu":
        binary = cv2.threshold(cv2.GaussianBlur(enhanced, (3, 3), 0), 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        applied_stages.append("binarize:otsu")
    else:
        # Skip medianBlur(3) so 1px punctuation and thin strokes aren't eroded.
        binary = sauvola(enhanced)
        applied_stages.append("binarize:sauvola")

    stages = {"original": bgr, "deskewed": color, "normalized": normalized, "enhanced": enhanced,
              "binary": binary}
    prepared = Prepared(
        original=bgr,
        color=color,
        gray=gray_d,
        normalized=normalized,
        enhanced=enhanced,
        binary=binary,
        skew_deg=skew,
        stages=stages,
        applied_stages=applied_stages,
        quality=quality,
    )
    if opts.multi_view:
        prepared.views = generate_views(prepared)
        prepared.applied_stages.append("multi_view")
    return prepared


def _paper_median(img: np.ndarray, roi: np.ndarray | None = None) -> float | tuple[float, ...]:
    """Estimate local paper fill colour from the median of the ROI outer border."""
    src = roi if (roi is not None and roi.size > 0) else img
    if src.size == 0:
        return 255.0 if img.ndim == 2 else tuple(255.0 for _ in range(img.shape[2]))
    if src.shape[0] >= 3 and src.shape[1] >= 3:
        sample = np.concatenate([src[0, :], src[-1, :], src[1:-1, 0], src[1:-1, -1]], axis=0)
    else:
        sample = src.reshape(-1) if src.ndim == 2 else src.reshape(-1, src.shape[2])
    if img.ndim == 2:
        return float(np.median(sample))
    return tuple(float(v) for v in np.median(sample, axis=0))


def crop_quad(
    img: np.ndarray,
    quad: np.ndarray,
    pad: int = 6,
    *,
    pad_x: int | None = None,
    pad_y: int | None = None,
) -> np.ndarray:
    """Crop a (possibly slanted) text region to an upright strip using its minimum-area rectangle."""
    px = max(0, int(pad if pad_x is None else pad_x))
    py = max(0, int(pad if pad_y is None else pad_y))
    quad_f = quad.astype(np.float32)
    rect = cv2.minAreaRect(quad_f)
    (cx, cy), (w, h), angle = rect
    # Keep the nearest upright orientation (|angle| <= 45) instead of forcing w >= h,
    # so narrow upright glyphs/tokens aren't rotated sideways by 90 degrees.
    if angle > 45:
        angle -= 90
        w, h = h, w
    elif angle < -45:
        angle += 90
        w, h = h, w
    if abs(angle) < 0.5:  # axis-aligned: a plain slice is sharper than a warp
        x0, y0 = int(max(0, cx - w / 2 - px)), int(max(0, cy - h / 2 - py))
        x1, y1 = int(min(img.shape[1], cx + w / 2 + px)), int(min(img.shape[0], cy + h / 2 + py))
        return img[y0:y1, x0:x1].copy()
    bx0 = int(max(0, np.floor(quad_f[:, 0].min()) - px))
    by0 = int(max(0, np.floor(quad_f[:, 1].min()) - py))
    bx1 = int(min(img.shape[1], np.ceil(quad_f[:, 0].max()) + px))
    by1 = int(min(img.shape[0], np.ceil(quad_f[:, 1].max()) + py))
    fill = _paper_median(img, img[by0:by1, bx0:bx1])
    out_w = max(1, int(round(w + 2 * px)))
    out_h = max(1, int(round(h + 2 * py)))
    m = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    m[0, 2] += out_w / 2 - cx
    m[1, 2] += out_h / 2 - cy
    return cv2.warpAffine(img, m, (out_w, out_h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=fill)


def encode(img: np.ndarray, ext: str = ".jpg") -> bytes:
    params = [cv2.IMWRITE_JPEG_QUALITY, 88] if ext == ".jpg" else [cv2.IMWRITE_PNG_COMPRESSION, 6]
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise RuntimeError("image encoding failed")
    return buf.tobytes()
