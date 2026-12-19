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


def decode(data: bytes, filename: str, *, max_pages: int, max_side: int) -> list[np.ndarray]:
    """Bytes of an image or a PDF -> one BGR array per page, upright, longest side <= max_side."""
    if data[:5] == b"%PDF-":
        pages = _decode_pdf(data, max_pages)
    else:
        try:
            im = Image.open(io.BytesIO(data))
            transparency = im.info.get("transparency")
            im = ImageOps.exif_transpose(im)  # phone photos store rotation in EXIF, not in the pixels
            if transparency is not None and "transparency" not in im.info:
                im.info["transparency"] = transparency
            im = _to_rgb(im)
        except Exception as ex:  # PIL raises many types for corrupt or unsupported files
            raise InputError(f"Couldn't read {filename!r} as an image or PDF ({type(ex).__name__}).") from ex
        pages = [cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)]
    return [_limit(p, max_side) for p in pages]


def _decode_pdf(data: bytes, max_pages: int) -> list[np.ndarray]:
    import pypdfium2 as pdfium

    try:
        pdf = pdfium.PdfDocument(data)
    except Exception as ex:
        raise InputError("Couldn't open the PDF. Is it password-protected or damaged?") from ex
    if len(pdf) == 0:
        raise InputError("The PDF has no pages.")
    out = []
    for i in range(min(len(pdf), max_pages)):
        bitmap = pdf[i].render(scale=200 / 72)  # 200 dpi: enough for handwriting, small enough for CPU
        out.append(cv2.cvtColor(np.asarray(_to_rgb(bitmap.to_pil())), cv2.COLOR_RGB2BGR))
    return out


def _limit(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    if max(h, w) <= max_side:
        return img
    f = max_side / max(h, w)
    return cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------------------------

@dataclass
class PreprocessOptions:
    deskew: bool = True
    normalize_illumination: bool = True
    binarization: str = "sauvola"  # sauvola | otsu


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


def estimate_skew(gray: np.ndarray, max_deg: float = 10.0) -> float:
    """Skew angle by projection profiles: rotate the ink mask and keep the angle whose row sums
    are the most peaked (text lines line up with pixel rows). Coarse 0.5° search, then 0.1°.
    Robust where minAreaRect-of-contours is not: it doesn't depend on OpenCV's angle convention
    and isn't thrown off by a single long stroke or a ruled margin."""
    small = _limit(gray, 1000)
    h, w = small.shape[:2]
    # Guard against single-line or low-height strip crops where projection profiles are noisy.
    if h < 160 or (h < 300 and w / max(h, 1) >= 4.0):
        return 0.0
    ink = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    if ink.mean() < 0.5:  # blank page
        return 0.0
    centre = (w / 2, h / 2)

    def score(deg: float) -> float:
        m = cv2.getRotationMatrix2D(centre, deg, 1.0)
        rows = cv2.warpAffine(ink, m, (w, h), flags=cv2.INTER_NEAREST).sum(axis=1, dtype=np.float64)
        return float(np.sum(np.diff(rows) ** 2))

    coarse_angles = np.arange(-max_deg, max_deg + 0.01, 0.5)
    coarse_scores = [score(float(a)) for a in coarse_angles]
    best_idx = int(np.argmax(coarse_scores))
    coarse = float(coarse_angles[best_idx])
    best_score = coarse_scores[best_idx]
    zero_score = score(0.0)
    median_score = float(np.median(coarse_scores))
    # Require a clear peak over both 0° and the median profile before committing to a rotation.
    if zero_score <= 0.0 or median_score <= 0.0:
        return 0.0
    if best_score / zero_score < 1.5 or best_score / median_score < 2.0:
        return 0.0
    fine = max(np.arange(coarse - 0.5, coarse + 0.51, 0.1), key=lambda a: score(float(a)))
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


def normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """Divide by an estimate of the paper (a large closing removes the ink, a blur smooths it).
    Flattens shadows, gradients from phone flash and yellowed paper while keeping stroke contrast.
    Skips clean, evenly lit pages to avoid degrading crisp scans."""
    h, w = gray.shape[:2]
    if min(h, w) < 16:
        return gray.copy()
    bg_std, bg_range, bg_median = _background_stats(gray)
    if bg_std < 8.0 and bg_range < 25.0 and bg_median >= 200.0:
        return gray.copy()
    small = _limit(gray, 1000)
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
    """Sauvola thresholding (T = m * (1 + k (s/R - 1))), computed with box filters. Handles uneven
    ink density better than one global Otsu threshold."""
    g = gray.astype(np.float64)
    mean = cv2.boxFilter(g, -1, (window, window))
    sq = cv2.boxFilter(g * g, -1, (window, window))
    std = np.sqrt(np.maximum(sq - mean * mean, 0))
    t = mean * (1 + k * (std / 128 - 1))
    return np.where(g > t, 255, 0).astype(np.uint8)


def preprocess(bgr: np.ndarray, opts: PreprocessOptions) -> Prepared:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    skew = estimate_skew(gray) if opts.deskew else 0.0
    # Under 1° the recognisers don't care, and resampling would only soften the strokes.
    color = rotate(bgr, skew) if abs(skew) >= 1.0 else bgr
    gray_d = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    normalized = normalize_illumination(gray_d) if opts.normalize_illumination else gray_d
    if _needs_clahe(normalized):
        enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(normalized)
    else:
        enhanced = normalized
    if opts.binarization == "otsu":
        binary = cv2.threshold(cv2.GaussianBlur(enhanced, (3, 3), 0), 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    else:
        # Skip medianBlur(3) so 1px punctuation and thin strokes aren't eroded.
        binary = sauvola(enhanced)
    stages = {"original": bgr, "deskewed": color, "normalized": normalized, "enhanced": enhanced,
              "binary": binary}
    return Prepared(original=bgr, color=color, gray=gray_d, normalized=normalized, enhanced=enhanced,
                    binary=binary, skew_deg=skew, stages=stages)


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


def crop_quad(img: np.ndarray, quad: np.ndarray, pad: int = 6) -> np.ndarray:
    """Crop a (possibly slanted) text region to an upright strip using its minimum-area rectangle."""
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
        x0, y0 = int(max(0, cx - w / 2 - pad)), int(max(0, cy - h / 2 - pad))
        x1, y1 = int(min(img.shape[1], cx + w / 2 + pad)), int(min(img.shape[0], cy + h / 2 + pad))
        return img[y0:y1, x0:x1].copy()
    bx0 = int(max(0, np.floor(quad_f[:, 0].min()) - pad))
    by0 = int(max(0, np.floor(quad_f[:, 1].min()) - pad))
    bx1 = int(min(img.shape[1], np.ceil(quad_f[:, 0].max()) + pad))
    by1 = int(min(img.shape[0], np.ceil(quad_f[:, 1].max()) + pad))
    fill = _paper_median(img, img[by0:by1, bx0:bx1])
    out_w = max(1, int(round(w + 2 * pad)))
    out_h = max(1, int(round(h + 2 * pad)))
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
