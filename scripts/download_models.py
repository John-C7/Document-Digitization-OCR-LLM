"""Download verified OCR model weights into models/ and check their SHA-256 checksums.

Default (no flags or `--crnn`) fetches the legacy HTRPipeline weights (`detector.onnx`,
`reader.onnx`). Pass `--det` to download `PP-OCRv6_small_det` ONNX (`models/pp_ocrv6_small_det.onnx`),
or `--all` for both. PP-OCRv6 recognition and EasyOCR download their own models on first use.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

URL = "https://www.dropbox.com/s/j1hl6bppecug0sz/models.zip?dl=1"
SHA256 = {
    "detector.onnx": "3267e2377619309b0c253c953a929738792cdc6713a6547a6acafb4f0b350c0e",
    "reader.onnx": "01ba81a5130ae1d473092bd923709f81f7ba88e0638cbf2d366e6038084e0815",
}
DET_MODELS: dict[str, dict[str, str]] = {
    "small": {
        "filename": "pp_ocrv6_small_det.onnx",
        "url": "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx/resolve/main/inference.onnx",
        "sha256": "d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e",
    },
}
MODELS = Path(__file__).resolve().parents[1] / "models"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ok(path: Path, expected_sha256: str | None = None) -> bool:
    expected = expected_sha256 if expected_sha256 is not None else SHA256.get(path.name)
    return bool(expected) and path.exists() and _file_sha256(path) == expected


def download_crnn(models_dir: Path = MODELS) -> int:
    models_dir.mkdir(parents=True, exist_ok=True)
    if all(ok(models_dir / n, SHA256[n]) for n in SHA256):
        print("models/ already has the CRNN weights.")
        return 0
    print(f"Downloading {URL} …", file=sys.stderr)
    with urllib.request.urlopen(URL, timeout=300) as r:
        data = r.read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            name = Path(info.filename).name
            if name in SHA256:
                (models_dir / name).write_bytes(z.read(info))
    bad = [n for n in SHA256 if not ok(models_dir / n, SHA256[n])]
    if bad:
        print(f"Checksum mismatch for {', '.join(bad)}: the download changed. Not using it.", file=sys.stderr)
        for n in bad:
            (models_dir / n).unlink(missing_ok=True)
        return 1
    print("CRNN weights ready in models/.")
    return 0


def download_det(tier: str = "small", models_dir: Path = MODELS) -> int:
    if tier not in DET_MODELS:
        print(f"Unknown detector tier {tier!r}. Available: {', '.join(sorted(DET_MODELS))}", file=sys.stderr)
        return 1
    spec = DET_MODELS[tier]
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / spec["filename"]
    if ok(target, spec["sha256"]):
        print(f"{target.name} already present and verified.")
        return 0
    print(f"Downloading {spec['url']} …", file=sys.stderr)
    with urllib.request.urlopen(spec["url"], timeout=300) as r:
        data = r.read()
    target.write_bytes(data)
    if not ok(target, spec["sha256"]):
        print(f"Checksum mismatch for {target.name}: the download changed. Not using it.", file=sys.stderr)
        target.unlink(missing_ok=True)
        return 1
    print(f"{target.name} ready in models/.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download verified OCR model weights into models/.")
    parser.add_argument("--crnn", action="store_true", help="Download legacy CRNN-CTC weights (default if no flag given).")
    parser.add_argument("--det", action="store_true", help="Download PP-OCRv6_small_det ONNX detector weights.")
    parser.add_argument("--all", action="store_true", help="Download both CRNN and ONNX detector weights.")
    args = parser.parse_args(argv)

    want_crnn = args.all or args.crnn or (not args.det)
    want_det = args.all or args.det

    rc = 0
    if want_crnn:
        rc = download_crnn()
        if rc != 0:
            return rc
    if want_det:
        rc = download_det("small")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
