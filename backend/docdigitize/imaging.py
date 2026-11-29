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


def decode(data: bytes, filename: str, *, max_pages: int, max_side: int) -> list[np.ndarray]:
    """Bytes of an image or a PDF -> one BGR array per page, upright, longest side <= max_side."""
    if data[:5] == b"%PDF-":
        pages = _decode_pdf(data, max_pages)
    else:
        try:
            im = Image.open(io.BytesIO(data))
            im = ImageOps.exif_transpose(im)  # phone photos store rotation in EXIF, not in the pixels
            im = im.convert("RGB")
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
        out.append(cv2.cvtColor(np.asarray(bitmap.to_pil().convert("RGB")), cv2.COLOR_RGB2BGR))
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
    ink = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    if ink.mean() < 0.5:  # blank page
        return 0.0
    h, w = ink.shape
    centre = (w / 2, h / 2)

    def score(deg: float) -> float:
        m = cv2.getRotationMatrix2D(centre, deg, 1.0)
        rows = cv2.warpAffine(ink, m, (w, h), flags=cv2.INTER_NEAREST).sum(axis=1, dtype=np.float64)
        return float(np.sum(np.diff(rows) ** 2))

    coarse = max(np.arange(-max_deg, max_deg + 0.01, 0.5), key=score)
    fine = max(np.arange(coarse - 0.5, coarse + 0.51, 0.1), key=score)
    return round(float(fine), 1)


def rotate(img: np.ndarray, deg: float) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """Divide by an estimate of the paper (a large closing removes the ink, a blur smooths it).
    Flattens shadows, gradients from phone flash and yellowed paper while keeping stroke contrast."""
    k = max(15, (min(gray.shape) // 40) | 1)
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    background = cv2.GaussianBlur(background, (0, 0), k / 2)
    flat = cv2.divide(gray, np.maximum(background, 1), scale=255)
    return np.clip(flat, 0, 255).astype(np.uint8)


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
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(normalized)
    if opts.binarization == "otsu":
        binary = cv2.threshold(cv2.GaussianBlur(enhanced, (3, 3), 0), 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    else:
        binary = sauvola(cv2.medianBlur(enhanced, 3))
    stages = {"original": bgr, "deskewed": color, "normalized": normalized, "enhanced": enhanced,
              "binary": binary}
    return Prepared(original=bgr, color=color, gray=gray_d, normalized=normalized, enhanced=enhanced,
                    binary=binary, skew_deg=skew, stages=stages)


def crop_quad(img: np.ndarray, quad: np.ndarray, pad: int = 6) -> np.ndarray:
    """Crop a (possibly slanted) text line to an upright strip using its minimum-area rectangle."""
    rect = cv2.minAreaRect(quad.astype(np.float32))
    (cx, cy), (w, h), angle = rect
    if w < h:  # OpenCV may report the rectangle standing up; we want it lying down
        w, h, angle = h, w, angle - 90 if angle > 0 else angle + 90
    if abs(angle) < 0.5:  # axis-aligned: a plain slice is sharper than a warp
        x0, y0 = int(max(0, cx - w / 2 - pad)), int(max(0, cy - h / 2 - pad))
        x1, y1 = int(min(img.shape[1], cx + w / 2 + pad)), int(min(img.shape[0], cy + h / 2 + pad))
        return img[y0:y1, x0:x1].copy()
    m = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    m[0, 2] += (w + 2 * pad) / 2 - cx
    m[1, 2] += (h + 2 * pad) / 2 - cy
    return cv2.warpAffine(img, m, (int(w + 2 * pad), int(h + 2 * pad)), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def encode(img: np.ndarray, ext: str = ".jpg") -> bytes:
    params = [cv2.IMWRITE_JPEG_QUALITY, 88] if ext == ".jpg" else [cv2.IMWRITE_PNG_COMPRESSION, 6]
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise RuntimeError("image encoding failed")
    return buf.tobytes()
