"""Download the CRNN-CTC weights (detector.onnx, reader.onnx) into models/ and check them.

They are the upstream HTRPipeline weights (github.com/githubharald/HTRPipeline), published as a
Dropbox zip. PP-OCRv6 and EasyOCR download their own models on first use (into ~/.paddlex and
~/.EasyOCR).
"""
from __future__ import annotations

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
MODELS = Path(__file__).resolve().parents[1] / "models"


def ok(path: Path) -> bool:
    return path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == SHA256[path.name]


def main() -> int:
    if all(ok(MODELS / n) for n in SHA256):
        print("models/ already has the CRNN weights.")
        return 0
    print(f"Downloading {URL} …", file=sys.stderr)
    with urllib.request.urlopen(URL, timeout=300) as r:
        data = r.read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            name = Path(info.filename).name
            if name in SHA256:
                (MODELS / name).write_bytes(z.read(info))
    bad = [n for n in SHA256 if not ok(MODELS / n)]
    if bad:
        print(f"Checksum mismatch for {', '.join(bad)}: the download changed. Not using it.", file=sys.stderr)
        for n in bad:
            (MODELS / n).unlink(missing_ok=True)
        return 1
    print("CRNN weights ready in models/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
