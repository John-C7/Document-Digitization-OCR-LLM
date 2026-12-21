"""Upload security hardening, temp-dir hygiene, secret redaction, and run retention."""
from __future__ import annotations

import io
import math
import os
import re
import shutil
import struct
import tempfile
import time
import warnings
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .errors import InputError

_RUN_ID_RE = re.compile(r"\A[0-9a-f]{12}\Z")
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_BIDI_CHARS_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069]")
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")
_CSV_FORMULA_CHARS = ("=", "+", "-", "@")
_VALID_BMP_DIB_SIZES = frozenset({12, 16, 40, 52, 56, 64, 108, 124})

_GOOGLE_KEY_RE = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")
_OPENAI_KEY_RE = re.compile(r"\bsk-[0-9A-Za-z_\-]{16,}")
_BEARER_RE = re.compile(r"(?i)(Bearer\s+)[^\s,;\"']+")
_GOOG_HEADER_RE = re.compile(r"(?i)(x-goog-api-key\s*[:=]\s*)[^\s,;\"']+")

_MAX_FILENAME_LEN = 120


@dataclass(frozen=True)
class UploadLimits:
    """Bounds enforced on untrusted file uploads before full pixel decoding."""

    max_upload_bytes: int = 25 * 1024 * 1024
    max_pdf_pages: int = 10
    max_image_pixels: int = 40_000_000
    max_image_dimension: int = 16_000


def detect_file_type(data: bytes) -> str | None:
    """Inspect magic bytes/header and return a canonical format name, or None if unsupported."""
    if data.startswith(b"%PDF-"):
        return "pdf"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data.startswith((b"II*\x00", b"MM\x00*")):
        return "tiff"
    if data.startswith(b"BM") and len(data) >= 26:
        # Sanity-check BMP file header: pixel offset and DIB header size.
        pixel_offset = struct.unpack_from("<I", data, 10)[0]
        dib_size = struct.unpack_from("<I", data, 14)[0]
        if pixel_offset >= 14 and dib_size in _VALID_BMP_DIB_SIZES:
            return "bmp"
    return None


def sanitize_filename(filename: str | None, default: str = "document") -> str:
    """Strip path components, drive letters, control/bidi chars, quotes, and bound filename length."""
    if not filename:
        return default
    cleaned = _CONTROL_CHARS_RE.sub("", str(filename))
    cleaned = _BIDI_CHARS_RE.sub("", cleaned)
    cleaned = cleaned.replace('"', "")
    cleaned = _DRIVE_PREFIX_RE.sub("", cleaned)
    # Extract basename across both POSIX and Windows separators.
    base = cleaned.replace("\\", "/").rsplit("/", 1)[-1]
    base = base.strip(" .")
    if not base or base in (".", ".."):
        return default
    if len(base) > _MAX_FILENAME_LEN:
        stem, ext = os.path.splitext(base)
        if ext and 1 < len(ext) <= 16 and len(ext) < _MAX_FILENAME_LEN:
            keep = _MAX_FILENAME_LEN - len(ext)
            trimmed_stem = stem[:keep].rstrip(". ")
            base = f"{trimmed_stem}{ext}" if trimmed_stem else base[:_MAX_FILENAME_LEN].rstrip(". ")
        else:
            base = base[:_MAX_FILENAME_LEN].rstrip(". ")
    return base or default


def neutralize_csv_cell(value: object) -> str:
    """Prefix potential spreadsheet formula payloads with a leading apostrophe."""
    if value is None:
        return ""
    text = str(value)
    if not text:
        return ""
    if text[0] in _CSV_FORMULA_PREFIXES or text.lstrip()[:1] in _CSV_FORMULA_CHARS:
        return "'" + text
    return text


def validate_upload(
    data: bytes,
    filename: str | None,
    *,
    limits: UploadLimits | None = None,
) -> tuple[str, str]:
    """Validate upload size, magic bytes, and image header dimensions without full decode."""
    lim = limits if limits is not None else UploadLimits()
    safe_name = sanitize_filename(filename)
    if not data:
        raise InputError("The uploaded file is empty.")
    if len(data) > lim.max_upload_bytes:
        max_mb = lim.max_upload_bytes / (1024 * 1024)
        raise InputError(f"The file is over {max_mb:g} MB.")
    kind = detect_file_type(data)
    if kind is None:
        raise InputError(f"Couldn't read {safe_name!r} as a supported image or PDF.")
    if kind != "pdf":
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(data)) as im:
                    w, h = im.size
        except Image.DecompressionBombError as ex:
            raise InputError(
                f"Couldn't read {safe_name!r} as a supported image or PDF ({type(ex).__name__})."
            ) from ex
        except Exception as ex:
            raise InputError(
                f"Couldn't read {safe_name!r} as a supported image or PDF ({type(ex).__name__})."
            ) from ex
        if w <= 0 or h <= 0:
            raise InputError(f"Couldn't read {safe_name!r}: invalid image dimensions ({w}x{h}).")
        if w > lim.max_image_dimension or h > lim.max_image_dimension:
            raise InputError(
                f"Couldn't read {safe_name!r}: image dimensions ({w}x{h}) exceed the "
                f"{lim.max_image_dimension}px limit."
            )
        if w * h > lim.max_image_pixels:
            raise InputError(
                f"Couldn't read {safe_name!r}: image size ({w * h:,} pixels) exceeds the "
                f"{lim.max_image_pixels:,} pixel limit."
            )
    return safe_name, kind


def validate_pdf_dimensions(
    width_pt: float,
    height_pt: float,
    scale: float,
    *,
    max_pixels: int = 40_000_000,
    max_dim: int = 16_000,
) -> None:
    """Validate that rendering a PDF page at `scale` stays within safe pixel bounds."""
    for label, val in (("width_pt", width_pt), ("height_pt", height_pt), ("scale", scale)):
        if isinstance(val, bool) or not math.isfinite(val) or val <= 0:
            raise InputError(f"Invalid PDF page {label}: {val!r}.")
    w_px = width_pt * scale
    h_px = height_pt * scale
    if not (math.isfinite(w_px) and math.isfinite(h_px)):
        raise InputError("PDF page dimensions overflow safe rendering bounds.")
    if w_px > max_dim or h_px > max_dim:
        raise InputError(
            f"PDF page renders to {round(w_px)}x{round(h_px)}px, exceeding the {max_dim}px limit."
        )
    if w_px * h_px > max_pixels:
        raise InputError(
            f"PDF page renders to {round(w_px * h_px):,} pixels, exceeding the {max_pixels:,} pixel limit."
        )


@contextmanager
def safe_temp_dir(prefix: str = "docdigitize-") -> Iterator[Path]:
    """Create a restrictive temporary directory and always delete it on exit."""
    raw = tempfile.mkdtemp(prefix=prefix)
    path = Path(raw)
    try:
        try:
            os.chmod(path, 0o700)
        except OSError:
            pass
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Mask API keys, bearer tokens, auth headers, and caller-supplied secrets in text."""
    out = text
    # Longest first so overlapping secrets don't leave partial fragments behind.
    secrets = sorted({s for s in extra_secrets if s and len(s) >= 4}, key=len, reverse=True)
    for secret in secrets:
        out = out.replace(secret, "[REDACTED]")
    out = _GOOG_HEADER_RE.sub(r"\1[REDACTED]", out)
    out = _BEARER_RE.sub(r"\1[REDACTED]", out)
    out = _GOOGLE_KEY_RE.sub("[REDACTED]", out)
    out = _OPENAI_KEY_RE.sub("[REDACTED]", out)
    return out


def purge_expired_runs(
    runs_dir: Path,
    max_age_days: float,
    *,
    now: float | None = None,
) -> list[str]:
    """Delete run directories older than `max_age_days`, ignoring non-run entries and symlinks."""
    if not math.isfinite(max_age_days) or max_age_days <= 0 or not runs_dir.exists():
        return []
    root = runs_dir.resolve()
    cutoff = (time.time() if now is None else now) - max_age_days * 86_400.0
    purged: list[str] = []
    for entry in runs_dir.iterdir():
        if not _RUN_ID_RE.match(entry.name):
            continue
        try:
            if entry.is_symlink() or (hasattr(entry, "is_junction") and entry.is_junction()):
                continue
            resolved = entry.resolve()
            if resolved.parent != root or not entry.is_dir():
                continue
            mtime = entry.stat().st_mtime
        except OSError:
            continue
        if mtime < cutoff:
            try:
                shutil.rmtree(entry)
            except OSError:
                continue
            purged.append(entry.name)
    return sorted(purged)
