"""Time and size of ONNX line readers (spec 023).

    uv --directory backend run python ../eval/profile_reader.py --model name=reader.onnx [--model ...]

Inputs are noise of a fixed seed, one line per run: ``ms`` is model inference only, without preprocessing or
decoding. Timings depend on the machine and its load, so only rows of one run (``run_id``) are compared. The result goes to eval/cache/profile/ (gitignored) unless --out says otherwise.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Collection, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "HTRPipeline")]

import numpy as np  # noqa: E402

DEFAULT_WIDTHS = (600, 1200, 1800)
DEFAULT_HEIGHT = 64


def _session(path: Path, threads: int | None):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.inter_op_num_threads = 1
    if threads:
        options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def _height(path: Path) -> int:
    meta = path.parent / "reader.json"
    if not meta.is_file():
        return DEFAULT_HEIGHT
    return int(json.loads(meta.read_text(encoding="utf-8")).get("input_height") or DEFAULT_HEIGHT)


def cpu_name() -> str:
    """The CPU model as its maker names it; ``platform.processor()`` gives only family and model numbers."""
    try:
        if sys.platform == "win32":
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                  check=True).stdout.strip()
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return platform.processor() or platform.machine() or "unknown"


# The message-typed fields on the way from ModelProto to every TensorProto (onnx.proto).
_CHILDREN = {
    "model": {7: "graph", 25: "function"},
    "function": {7: "node"},
    "graph": {1: "node", 5: "tensor", 15: "sparse"},
    "node": {5: "attribute"},
    "attribute": {5: "tensor", 6: "graph", 10: "tensor", 11: "graph", 22: "sparse", 23: "sparse"},
    "sparse": {1: "tensor", 2: "tensor"},
    "tensor": {13: "entry"},
    "entry": {},
}


def _fields(data: memoryview):
    """(field number, payload or None) of one protobuf message."""
    pos = 0

    def varint() -> int:
        nonlocal pos
        value = shift = 0
        while True:
            byte = data[pos]
            pos += 1
            value |= (byte & 127) << shift
            shift += 7
            if byte < 128:
                return value

    while pos < len(data):
        tag = varint()
        field, wire, payload = tag >> 3, tag & 7, None
        if wire == 0:
            varint()
        elif wire == 2:
            size = varint()
            payload = data[pos:pos + size]
            pos += size
        elif wire in (1, 5):
            pos += 8 if wire == 1 else 4
        else:
            raise ValueError("unknown wire type")
        if not field or pos > len(data):
            raise ValueError("truncated message")
        yield field, payload


def external_files(path: Path) -> list[Path]:
    """The other files that hold weights of this model, as the model itself names them."""
    names: set[str] = set()

    def walk(data: memoryview, kind: str) -> None:
        if kind == "entry":
            entry = {f: bytes(v).decode("utf-8") for f, v in _fields(data) if v is not None}
            if entry.get(1) == "location":
                names.add(entry.get(2, ""))
            return
        for field, payload in _fields(data):
            if payload is not None and field in _CHILDREN[kind]:
                walk(payload, _CHILDREN[kind][field])

    try:
        walk(memoryview(path.read_bytes()), "model")
    except (ValueError, IndexError) as err:
        raise ValueError(f"{path.name}: not a readable ONNX model ({err})") from err
    return [path.parent / n for n in sorted(names)]


def _says_random(session) -> bool:
    meta = getattr(session, "get_modelmeta", None)
    return bool(meta) and str(meta().custom_metadata_map.get("random_weights", "")).lower() == "true"


def profile(models: dict[str, Path], widths: Sequence[int], repeats: int, threads: int | None, *,
            warmup: int = 3, random_weights: Collection[str] = (), session_factory: Callable = _session,
            clock: Callable[[], float] = time.perf_counter) -> list[dict]:
    """One row per (model, width). The models take turns in every round, in a rotating order."""
    import onnxruntime as ort

    from htr_pipeline.reader import run_model

    unknown = sorted(set(random_weights) - set(models))
    if unknown:
        raise ValueError(f"unknown model names marked as random: {unknown}")
    if not models or repeats < 1 or warmup < 0 or any(w < 4 or w % 4 for w in widths):
        raise ValueError("need a model, at least one repeat, and widths that are multiples of 4")
    names = list(models)
    paths = {n: Path(models[n]) for n in names}
    external = {n: external_files(paths[n]) for n in names}
    sessions = {n: session_factory(paths[n], threads) for n in names}
    cpu, run_id = cpu_name(), uuid.uuid4().hex
    rng = np.random.default_rng(0)
    rows = []
    for width in widths:
        inputs = {n: rng.random((1, 1, _height(paths[n]), width), dtype=np.float32) for n in names}
        times: dict[str, list[float]] = {n: [] for n in names}
        for turn in range(warmup + repeats):
            shift = turn % len(names)
            for n in names[shift:] + names[:shift]:
                start = clock()
                run_model(sessions[n], inputs[n])
                if turn >= warmup:
                    times[n].append((clock() - start) * 1000)
        for n in names:
            p10, median, p90 = (round(float(v), 3) for v in np.percentile(times[n], (10, 50, 90)))
            rows.append({
                "model": n, "file": paths[n].name, "sha256": hashlib.sha256(paths[n].read_bytes()).hexdigest(),
                "mib": round(sum(f.stat().st_size for f in (paths[n], *external[n])) / 2**20, 3),
                "external_data": bool(external[n]), "run_id": run_id, "width": width, "height": inputs[n].shape[2], "ms": median, "ms_p10": p10,
                "ms_p90": p90, "repeats": repeats, "warmup": warmup, "threads": threads,
                "ort_version": ort.__version__, "cpu": cpu,
                "random_weights": n in random_weights or _says_random(sessions[n]),
            })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", action="append", required=True, metavar="NAME=PATH")
    ap.add_argument("--random", action="append", default=[], metavar="NAME", help="this model has random weights")
    ap.add_argument("--widths", default=",".join(map(str, DEFAULT_WIDTHS)))
    ap.add_argument("--repeats", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "cache" / "profile" / "profile.json")
    args = ap.parse_args()

    models: dict[str, Path] = {}
    for spec in args.model:
        name, sep, path = spec.partition("=")
        if not sep or not name or name in models or not Path(path).is_file():
            ap.error(f"--model {spec!r}: want a new NAME=PATH of an existing file")
        models[name] = Path(path)
    rows = profile(models, [int(w) for w in args.widths.split(",")], args.repeats, args.threads,
                   warmup=args.warmup, random_weights=args.random)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(json.dumps(rows, indent=1))
    print(f"rows: {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
