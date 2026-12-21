"""Tests for upload security hardening, temp-dir cleanup, secret redaction, and run retention."""
from __future__ import annotations

import io
import math
import os
import struct
import zlib
from pathlib import Path

import pytest
from PIL import Image

import docdigitize.security as security
from docdigitize.errors import InputError
from docdigitize.security import (
    UploadLimits,
    detect_file_type,
    neutralize_csv_cell,
    purge_expired_runs,
    redact_secrets,
    safe_temp_dir,
    sanitize_filename,
    validate_pdf_dimensions,
    validate_upload,
)


def _synthetic_png(width: int, height: int) -> bytes:
    """Build a minimal PNG containing only a valid IHDR and IEND chunk (no pixel payload)."""
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr_chunk = (
        struct.pack(">I", len(ihdr_data))
        + b"IHDR"
        + ihdr_data
        + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr_data) & 0xFFFFFFFF)
    )
    iend_chunk = b"\x00\x00\x00\x00IEND\xaeB`\x82"
    return sig + ihdr_chunk + iend_chunk


def _tiny_real_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color=(255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


def _minimal_bmp_bytes() -> bytes:
    # 14-byte file header + 12-byte OS/2 BITMAPCOREHEADER = 26 bytes.
    return b"BM" + struct.pack("<IHHI", 26, 0, 0, 26) + struct.pack("<IHHHH", 12, 1, 1, 1, 24)


def _synthetic_bmp(width: int, height: int) -> bytes:
    # 14-byte file header + 40-byte BITMAPINFOHEADER = 54 bytes (no pixel payload).
    return (
        b"BM"
        + struct.pack("<IHHI", 54, 0, 0, 54)
        + struct.pack("<IIIHHIIIIII", 40, width, height, 1, 24, 0, 0, 0, 0, 0, 0)
    )


def _synthetic_tiff(width: int, height: int) -> bytes:
    # Little-endian TIFF with 6 sorted IFD tags and no pixel payload.
    header = b"II" + struct.pack("<HI", 42, 8)
    entries = (
        struct.pack("<HHII", 256, 4, 1, width)  # ImageWidth
        + struct.pack("<HHII", 257, 4, 1, height)  # ImageLength
        + struct.pack("<HHII", 258, 3, 1, 8)  # BitsPerSample
        + struct.pack("<HHII", 259, 3, 1, 1)  # Compression = none
        + struct.pack("<HHII", 262, 3, 1, 1)  # PhotometricInterpretation = BlackIsZero
        + struct.pack("<HHII", 277, 3, 1, 1)  # SamplesPerPixel = 1
    )
    return header + struct.pack("<H", 6) + entries + struct.pack("<I", 0)


def _tiny_real_image(fmt: str, size: tuple[int, int] = (4, 4)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=(255, 255, 255)).save(buf, format=fmt)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# detect_file_type
# ---------------------------------------------------------------------------


def test_detect_file_type_accepts_supported_formats() -> None:
    assert detect_file_type(_tiny_real_png()) == "png"
    assert detect_file_type(b"\xff\xd8\xff\xe0\x00\x10JFIF") == "jpeg"
    assert detect_file_type(b"RIFF\x24\x00\x00\x00WEBPVP8 ") == "webp"
    assert detect_file_type(b"II*\x00\x08\x00\x00\x00") == "tiff"
    assert detect_file_type(b"MM\x00*\x00\x00\x00\x08") == "tiff"
    assert detect_file_type(_minimal_bmp_bytes()) == "bmp"
    assert detect_file_type(b"%PDF-1.7\n%test") == "pdf"


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"random junk bytes",
        b"<!doctype html><html><body>hi</body></html>",
        b"<svg xmlns='http://www.w3.org/2000/svg'></svg>",
        b"PK\x03\x04\x14\x00\x00\x00",  # ZIP
        b"\x7fELF\x02\x01\x01\x00",  # ELF binary
        b"MZ\x90\x00\x03\x00\x00\x00",  # PE executable
        b"BM",  # bare 2-byte BMP prefix
        b"BM" + b"\x00" * 30,  # invalid DIB size / pixel offset
        b"RIFF\x10\x00\x00\x00WAVEfmt ",  # WAV, not WEBP
    ],
)
def test_detect_file_type_rejects_unsupported_payloads(payload: bytes) -> None:
    assert detect_file_type(payload) is None


# ---------------------------------------------------------------------------
# sanitize_filename
# ---------------------------------------------------------------------------


def test_sanitize_filename_strips_paths_controls_and_specials() -> None:
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename(r"..\..\secret.png") == "secret.png"
    assert sanitize_filename(r"C:\Windows\System32\foo.png") == "foo.png"
    assert sanitize_filename("foo\x00bar\x07\x1f.png") == "foobar.png"
    assert sanitize_filename("..") == "document"
    assert sanitize_filename(".") == "document"
    assert sanitize_filename("") == "document"
    assert sanitize_filename(None) == "document"
    assert sanitize_filename("  ...  ") == "document"
    assert sanitize_filename("dir/") == "document"
    assert sanitize_filename(r"dir\.") == "document"


def test_sanitize_filename_truncates_long_names_preserving_extension() -> None:
    long_name = "a" * 180 + ".png"
    result = sanitize_filename(long_name)
    assert len(result) == 120
    assert result.endswith(".png")

    no_ext = "b" * 180
    result_no_ext = sanitize_filename(no_ext)
    assert len(result_no_ext) == 120

    # Trailing dots/spaces after stem truncation are removed.
    spaced_stem = "c" * 114 + " . " + ".png"
    trimmed = sanitize_filename(spaced_stem)
    assert trimmed == "c" * 114 + ".png"

    # No-extension truncation strips trailing spaces/dots too.
    spaced_no_ext = "d" * 118 + "   " + "e" * 10
    assert sanitize_filename(spaced_no_ext) == "d" * 118


def test_sanitize_filename_strips_trailing_dots_spaces_quotes_and_bidi() -> None:
    assert sanitize_filename("report.pdf. ") == "report.pdf"
    assert sanitize_filename("  .hidden.png..  ") == "hidden.png"
    assert sanitize_filename('my"quoted"file.png') == "myquotedfile.png"
    assert sanitize_filename("\u202efdp.exe\u202c") == "fdp.exe"
    assert sanitize_filename("\u2066scan\u2069.png") == "scan.png"
    assert sanitize_filename('". . ."') == "document"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, ""),
        ("", ""),
        ("hello", "hello"),
        ("=SUM(A1)", "'=SUM(A1)"),
        ("+1", "'+1"),
        ("-1", "'-1"),
        ("@foo", "'@foo"),
        ("\n=1", "'\n=1"),
        (" =1+1", "' =1+1"),
        ("\t@foo", "'\t@foo"),
        ("\r-1", "'\r-1"),
    ],
)
def test_neutralize_csv_cell(raw: object, expected: str) -> None:
    assert neutralize_csv_cell(raw) == expected


# ---------------------------------------------------------------------------
# validate_upload
# ---------------------------------------------------------------------------


def test_validate_upload_valid_png_and_pdf() -> None:
    name, kind = validate_upload(_tiny_real_png(), r"C:\scans\page_1.png")
    assert (name, kind) == ("page_1.png", "png")

    pdf_name, pdf_kind = validate_upload(b"%PDF-1.4\n%%EOF\n", "../doc.pdf")
    assert (pdf_name, pdf_kind) == ("doc.pdf", "pdf")


def test_validate_upload_rejects_empty_and_oversize() -> None:
    with pytest.raises(InputError, match="empty"):
        validate_upload(b"", "empty.png")

    limits = UploadLimits(max_upload_bytes=16)
    with pytest.raises(InputError, match="over"):
        validate_upload(b"%PDF-1.7\n" + b"x" * 32, "big.pdf", limits=limits)


def test_validate_upload_unrecognized_contains_couldnt_read() -> None:
    with pytest.raises(InputError, match="Couldn't read"):
        validate_upload(b"not an image", "x.png")


def test_validate_upload_rejects_decompression_bomb_header() -> None:
    bomb = _synthetic_png(20_000, 20_000)
    with pytest.raises(InputError, match="Couldn't read"):
        validate_upload(bomb, "bomb.png")


def test_validate_upload_rejects_bmp_tiff_webp_oversized_headers() -> None:
    with pytest.raises(InputError, match="Couldn't read"):
        validate_upload(_synthetic_bmp(20_000, 20_000), "bomb.bmp")
    with pytest.raises(InputError, match="Couldn't read"):
        validate_upload(_synthetic_tiff(20_000, 20_000), "bomb.tiff")

    # Enforce tight dimension/pixel limits against real BMP, TIFF, and WEBP headers.
    dim_limits = UploadLimits(max_image_dimension=2, max_image_pixels=100)
    px_limits = UploadLimits(max_image_dimension=16, max_image_pixels=10)
    for fmt, ext in (("BMP", "bmp"), ("TIFF", "tiff"), ("WEBP", "webp")):
        payload = _tiny_real_image(fmt, (4, 4))
        with pytest.raises(InputError, match="2px limit"):
            validate_upload(payload, f"big.{ext}", limits=dim_limits)
        with pytest.raises(InputError, match="pixel limit"):
            validate_upload(payload, f"area.{ext}", limits=px_limits)


def test_validate_upload_rejects_pixel_area_limit_with_sides_within_max_dim() -> None:
    # Both sides <= 16_000, but 8_000 * 8_000 = 64_000_000 > 40_000_000.
    huge_area = _synthetic_png(8_000, 8_000)
    limits = UploadLimits(max_image_pixels=40_000_000, max_image_dimension=16_000)
    with pytest.raises(InputError, match="pixel limit"):
        validate_upload(huge_area, "huge_area.png", limits=limits)


def test_validate_upload_rejects_malformed_truncated_png() -> None:
    truncated = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR\x00"
    with pytest.raises(InputError, match="Couldn't read"):
        validate_upload(truncated, "broken.png")


# ---------------------------------------------------------------------------
# validate_pdf_dimensions
# ---------------------------------------------------------------------------


def test_validate_pdf_dimensions_accepts_letter_page_at_200dpi() -> None:
    validate_pdf_dimensions(612.0, 792.0, 200 / 72)


@pytest.mark.parametrize(
    ("width_pt", "height_pt", "scale"),
    [
        (10_000.0, 10_000.0, 200 / 72),  # exceeds max_dim
        (3_000.0, 3_000.0, 3.0),  # 9000x9000 = 81M > 40M pixels
        (math.nan, 792.0, 2.0),
        (612.0, math.inf, 2.0),
        (612.0, 792.0, math.nan),
        (0.0, 792.0, 2.0),
        (-612.0, 792.0, 2.0),
        (612.0, 792.0, 0.0),
    ],
)
def test_validate_pdf_dimensions_rejects_invalid_or_oversized(
    width_pt: float, height_pt: float, scale: float
) -> None:
    with pytest.raises(InputError):
        validate_pdf_dimensions(width_pt, height_pt, scale)


# ---------------------------------------------------------------------------
# safe_temp_dir
# ---------------------------------------------------------------------------


def test_safe_temp_dir_cleans_up_on_normal_exit() -> None:
    with safe_temp_dir(prefix="docdig-test-") as tmp:
        assert tmp.exists() and tmp.is_dir()
        marker = tmp / "sample.txt"
        marker.write_text("temp", encoding="utf-8")
    assert not tmp.exists()


def test_safe_temp_dir_cleans_up_on_exception() -> None:
    captured: Path | None = None
    with pytest.raises(RuntimeError, match="boom"):
        with safe_temp_dir(prefix="docdig-err-") as tmp:
            captured = tmp
            (tmp / "part.bin").write_bytes(b"123")
            raise RuntimeError("boom")
    assert captured is not None
    assert not captured.exists()


# ---------------------------------------------------------------------------
# redact_secrets
# ---------------------------------------------------------------------------


def test_redact_secrets_masks_tokens_and_preserves_normal_text() -> None:
    g_key = "AIza" + "AbCdEf0123456789_xyz1234"
    o_key = "sk-" + "ProjKey0123456789abcd"
    bearer = "eyJhbGciOiJIUzI1NiJ9.payload.sig"
    hdr_val = "custom-header-secret-999"
    extra = "super-secret-value"

    raw = (
        f"normal line; google={g_key} openai={o_key} "
        f"Authorization: Bearer {bearer} "
        f"x-goog-api-key: {hdr_val} extra={extra}"
    )
    redacted = redact_secrets(raw, extra_secrets=[extra, "ab", ""])

    assert "normal line;" in redacted
    for secret in (g_key, o_key, bearer, hdr_val, extra):
        assert secret not in redacted
    assert redacted.count("[REDACTED]") >= 5
    # Short secrets (< 4 chars) must not clobber normal words.
    assert redact_secrets("about a cab", extra_secrets=["ab"]) == "about a cab"


# ---------------------------------------------------------------------------
# purge_expired_runs
# ---------------------------------------------------------------------------


def test_purge_expired_runs_lifecycle(tmp_path: Path) -> None:
    now = 1_700_000_000.0
    expired_id = "0123456789ab"
    recent_id = "abcdef012345"
    non_hex_id = "not_a_run_id"
    file_id = "111111111111"

    expired_dir = tmp_path / expired_id
    recent_dir = tmp_path / recent_id
    non_hex_dir = tmp_path / non_hex_id
    regular_file = tmp_path / file_id

    for d in (expired_dir, recent_dir, non_hex_dir):
        d.mkdir()
        (d / "run.json").write_text("{}", encoding="utf-8")
    regular_file.write_text("file", encoding="utf-8")

    old_ts = now - 10 * 86_400.0
    fresh_ts = now - 1 * 86_400.0
    os.utime(expired_dir, (old_ts, old_ts))
    os.utime(recent_dir, (fresh_ts, fresh_ts))
    os.utime(non_hex_dir, (old_ts, old_ts))
    os.utime(regular_file, (old_ts, old_ts))

    # Optional symlink check (may fail without privilege on Windows).
    outside_target = tmp_path.parent / f"{tmp_path.name}_outside_target"
    outside_target.mkdir(exist_ok=True)
    symlink_path = tmp_path / "222222222222"
    symlink_created = False
    try:
        symlink_path.symlink_to(outside_target, target_is_directory=True)
        symlink_created = True
    except OSError:
        symlink_created = False

    # No-op when max_age_days <= 0.
    assert purge_expired_runs(tmp_path, 0, now=now) == []
    assert purge_expired_runs(tmp_path, -5, now=now) == []
    assert expired_dir.exists()

    purged = purge_expired_runs(tmp_path, 7, now=now)
    assert purged == [expired_id]
    assert not expired_dir.exists()
    assert recent_dir.exists()
    assert non_hex_dir.exists()
    assert regular_file.exists()
    if symlink_created:
        assert symlink_path.is_symlink()
        assert outside_target.exists()
        symlink_path.unlink()
    outside_target.rmdir()


def test_purge_expired_runs_rejects_trailing_newline_and_continues_on_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 1_700_000_000.0
    old_ts = now - 10 * 86_400.0

    # Strict regex rejects trailing newline even though `$` would match it.
    assert security._RUN_ID_RE.match("0123456789ab\n") is None

    locked_id = "aaaaaaaaaaaa"
    removable_id = "bbbbbbbbbbbb"
    locked_dir = tmp_path / locked_id
    removable_dir = tmp_path / removable_id
    for d in (locked_dir, removable_dir):
        d.mkdir()
        (d / "run.json").write_text("{}", encoding="utf-8")
        os.utime(d, (old_ts, old_ts))

    real_rmtree = security.shutil.rmtree

    def flaky_rmtree(path: Path) -> None:
        if Path(path).name == locked_id:
            raise PermissionError("file in use")
        real_rmtree(path)

    monkeypatch.setattr(security.shutil, "rmtree", flaky_rmtree)

    # Also verify an iterdir entry whose name has a trailing newline is ignored.
    class _FakeNewlineEntry:
        name = "0123456789ab\n"

        def is_symlink(self) -> bool:
            return False

        def is_junction(self) -> bool:
            return False

        def resolve(self) -> Path:
            raise AssertionError("Should not inspect entry with trailing newline")

    real_iterdir = Path.iterdir

    def patched_iterdir(self: Path):
        if self == tmp_path:
            yield _FakeNewlineEntry()
            yield from real_iterdir(self)
        else:
            yield from real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", patched_iterdir)

    purged = purge_expired_runs(tmp_path, 7, now=now)
    assert purged == [removable_id]
    assert locked_dir.exists()
    assert not removable_dir.exists()
