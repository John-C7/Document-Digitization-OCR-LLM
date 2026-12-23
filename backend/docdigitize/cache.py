"""3-Tier Persistent Local Scan Cache + Ephemeral Session Lexicon Collector.

Architecture (strictly local SQLite in WAL mode at ``<cache_dir>/ocr_cache.db``):
  - Tier 1: Exact SHA-256 keyed cache for detection outputs and engine hypotheses.
  - Tier 2: Strictly verified static-template / boilerplate region cache with a mandatory
            two-stage gate (dHash Hamming <= 2 AND deterministic pixel checks: SSIM >= 0.96,
            aspect-ratio diff <= 2%, normalized position bucket match, ink-density parity).
            Never used for global page-level matching or loose word-crop similarity.
  - Tier 3: Exact decision cache for coherence rescoring and constrained/free LLM correction.
            Refuses to persist metadata or decision objects containing secret-like keys.

SessionLexiconCollector is strictly in-memory and scoped to a single multi-page job lifecycle.
It is never written to SQLite or shared across jobs or users.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import threading
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import config
from .model import ConsensusLine, Hypothesis, Line, Token

log = logging.getLogger("docdigitize.cache")

DB_FILENAME = "ocr_cache.db"
_SECONDS_PER_DAY = 86400.0

_EDGES_RE = re.compile(r"^(\W*)(.*?)(\W*)$", re.S)
_DATE_RE = re.compile(
    r"^(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})$"
)
_REF_CODE_RE = re.compile(
    r"^(?=[A-Za-z0-9_\-/]*\d)(?=[A-Za-z0-9_\-/]*[A-Za-z\-_/])[A-Za-z0-9_\-/]{4,}$"
)
_FILL_PLACEHOLDER_RE = re.compile(r"^[_\-.=\s]{2,}$")

# Explicit key names/substrings forbidden in Tier 3 metadata or cached decision payloads.
_FORBIDDEN_EXACT_KEYS = frozenset({
    "api_key",
    "apikey",
    "x_api_key",
    "authorization",
    "cookie",
    "set_cookie",
    "token",
    "access_token",
    "refresh_token",
    "auth_token",
    "bearer_token",
    "secret",
    "password",
    "bearer",
    "x_goog_api_key",
    "x_gemini_key",
})
_FORBIDDEN_KEY_SUBSTRINGS = (
    "api_key",
    "apikey",
    "x_api_key",
    "authorization",
    "set_cookie",
    "secret",
    "password",
    "auth_token",
    "access_token",
    "refresh_token",
    "bearer_token",
    "x_goog_api_key",
    "x_gemini_key",
)
_SECRET_VALUE_RE = re.compile(
    r"(?:(?i:\bbearer\s+\S+)|\bsk-[A-Za-z0-9_\-]{4,}|\bAIza[0-9A-Za-z_\-]{4,}|(?i:\bcookie\s*:))"
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS tier1_entries (
    cache_key TEXT PRIMARY KEY,
    payload TEXT NOT NULL,
    compute_ms REAL NOT NULL DEFAULT 0.0,
    size_bytes INTEGER NOT NULL,
    created_at REAL NOT NULL,
    last_accessed_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS tier2_regions (
    cache_key TEXT PRIMARY KEY,
    scope_key TEXT NOT NULL,
    bucket TEXT NOT NULL,
    dhash TEXT NOT NULL,
    aspect_ratio REAL NOT NULL,
    ink_density REAL NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    gray_png BLOB NOT NULL,
    payload TEXT NOT NULL,
    compute_ms REAL NOT NULL DEFAULT 0.0,
    size_bytes INTEGER NOT NULL,
    created_at REAL NOT NULL,
    last_accessed_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tier2_scope ON tier2_regions(scope_key);
CREATE INDEX IF NOT EXISTS idx_tier1_lru ON tier1_entries(last_accessed_at);
CREATE INDEX IF NOT EXISTS idx_tier2_lru ON tier2_regions(last_accessed_at);

CREATE TABLE IF NOT EXISTS tier3_entries (
    cache_key TEXT PRIMARY KEY,
    payload TEXT NOT NULL,
    metadata TEXT,
    compute_ms REAL NOT NULL DEFAULT 0.0,
    size_bytes INTEGER NOT NULL,
    created_at REAL NOT NULL,
    last_accessed_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tier3_lru ON tier3_entries(last_accessed_at);

CREATE TABLE IF NOT EXISTS cache_meta (
    key TEXT PRIMARY KEY,
    value REAL NOT NULL DEFAULT 0.0
);
"""

_STAT_KEYS = (
    "tier1_hits",
    "tier1_misses",
    "tier2_hits",
    "tier2_rejects",
    "tier3_hits",
    "tier3_misses",
    "saved_ms",
)


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _normalize_key(key: str) -> str:
    return re.sub(r"[-_]+", "_", key.strip().casefold())


def _contains_secret(obj: Any) -> bool:
    """Recursively return True if any dict key or string value looks like credentials."""
    if isinstance(obj, str):
        return bool(_SECRET_VALUE_RE.search(obj))
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                norm_k = _normalize_key(k)
                if norm_k in _FORBIDDEN_EXACT_KEYS or norm_k.endswith("_token"):
                    return True
                if any(sub in norm_k for sub in _FORBIDDEN_KEY_SUBSTRINGS):
                    return True
            if _contains_secret(v):
                return True
        return False
    if isinstance(obj, (list, tuple)):
        return any(_contains_secret(item) for item in obj)
    return False


@dataclass
class CacheStats:
    """Thread-safe per-page or aggregated cache telemetry matching the HTTP contract."""

    tier1_hits: int = 0
    tier1_misses: int = 0
    tier2_hits: int = 0
    tier2_rejects: int = 0
    tier3_hits: int = 0
    tier3_misses: int = 0
    saved_ms: float = 0.0
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)

    def add(
        self,
        *,
        tier1_hits: int = 0,
        tier1_misses: int = 0,
        tier2_hits: int = 0,
        tier2_rejects: int = 0,
        tier3_hits: int = 0,
        tier3_misses: int = 0,
        saved_ms: float = 0.0,
    ) -> None:
        with self._lock:
            self.tier1_hits += tier1_hits
            self.tier1_misses += tier1_misses
            self.tier2_hits += tier2_hits
            self.tier2_rejects += tier2_rejects
            self.tier3_hits += tier3_hits
            self.tier3_misses += tier3_misses
            self.saved_ms += float(saved_ms)

    def merge(self, other: CacheStats) -> None:
        snap = other.snapshot()
        self.add(
            tier1_hits=snap.tier1_hits,
            tier1_misses=snap.tier1_misses,
            tier2_hits=snap.tier2_hits,
            tier2_rejects=snap.tier2_rejects,
            tier3_hits=snap.tier3_hits,
            tier3_misses=snap.tier3_misses,
            saved_ms=snap.saved_ms,
        )

    def snapshot(self) -> CacheStats:
        with self._lock:
            return CacheStats(
                tier1_hits=self.tier1_hits,
                tier1_misses=self.tier1_misses,
                tier2_hits=self.tier2_hits,
                tier2_rejects=self.tier2_rejects,
                tier3_hits=self.tier3_hits,
                tier3_misses=self.tier3_misses,
                saved_ms=self.saved_ms,
            )

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "tier1_hits": int(self.tier1_hits),
                "tier1_misses": int(self.tier1_misses),
                "tier2_hits": int(self.tier2_hits),
                "tier2_rejects": int(self.tier2_rejects),
                "tier3_hits": int(self.tier3_hits),
                "tier3_misses": int(self.tier3_misses),
                "saved_ms": round(float(self.saved_ms), 3),
            }


def _extract_core_token(text: str) -> str:
    m = _EDGES_RE.match(text.replace("\u2019", "'"))
    return m.group(2) if m is not None else text


def _is_lexicon_candidate_token(core: str) -> bool:
    """True for proper nouns, domain terms, reference codes, and dates."""
    if not core:
        return False
    if _DATE_RE.match(core):
        return True
    if _REF_CODE_RE.match(core):
        return True
    # Proper nouns / acronyms (capitalized, length >= 2, alphabetic)
    if len(core) >= 2 and core.isalpha() and (core[0].isupper() or core.isupper()):
        return True
    # Domain terms (alphabetic, length >= 4)
    if len(core) >= 4 and core.isalpha():
        return True
    return False


class SessionLexiconCollector:
    """Ephemeral in-memory collector scoped strictly to one multi-page job lifecycle.

    Collects high-confidence (``conf >= min_conf``) recurring (``count >= min_count``)
    proper nouns, domain terms, reference formats, and dates. Never persisted to disk
    and never shared across jobs or users.
    """

    def __init__(self, *, min_conf: float = 0.90, min_count: int = 2) -> None:
        self.min_conf = float(min_conf)
        self.min_count = max(1, int(min_count))
        self._counts: Counter[str] = Counter()
        self._lock = threading.Lock()

    def observe_lines(self, lines: Sequence[ConsensusLine]) -> None:
        local_hits: list[str] = []
        for line in lines:
            for w in line.words:
                if w.flagged or w.conf < self.min_conf:
                    continue
                core = _extract_core_token(w.text)
                if not _is_lexicon_candidate_token(core):
                    continue
                local_hits.append(core.casefold())
        if local_hits:
            with self._lock:
                self._counts.update(local_hits)

    def lexicon(self) -> frozenset[str]:
        with self._lock:
            return frozenset(tok for tok, cnt in self._counts.items() if cnt >= self.min_count)

    def counts(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counts)


# -- Deterministic key & serialization helpers --

def make_tier1_key(
    payload_bytes: bytes,
    preprocess_opts: dict[str, Any] | None = None,
    engine_name: str = "",
    model_artifact_sha256: str = "",
    decode_opts: dict[str, Any] | None = None,
) -> str:
    """Deterministic SHA-256 hex digest for Tier 1 exact OCR/detection caching."""
    meta = _canonical_json({
        "v": 1,
        "engine": engine_name,
        "model_sha256": model_artifact_sha256,
        "preprocess": preprocess_opts or {},
        "decode": decode_opts or {},
    }).encode("utf-8")
    digest = hashlib.sha256()
    digest.update(len(payload_bytes).to_bytes(8, "big"))
    digest.update(payload_bytes)
    digest.update(b"\x00")
    digest.update(len(meta).to_bytes(8, "big"))
    digest.update(meta)
    return digest.hexdigest()


def make_tier3_key(
    marked_line_signature: str,
    candidates_json: Any,
    model_id: str = "",
    preset: str = "",
    mode: str = "",
    prompt_version: str = "v1",
) -> str:
    """Deterministic SHA-256 hex digest for Tier 3 coherence/LLM decision caching."""
    cand_str = candidates_json if isinstance(candidates_json, str) else _canonical_json(candidates_json)
    digest = hashlib.sha256()
    for part in (marked_line_signature, cand_str, model_id, preset, mode, prompt_version):
        b = str(part).encode("utf-8")
        digest.update(len(b).to_bytes(8, "big"))
        digest.update(b)
        digest.update(b"||")
    return digest.hexdigest()


def serialize_hypotheses(hyps: Sequence[Hypothesis]) -> str:
    """Serialize Hypothesis objects Losslessly for zero-drift Tier 1/2 round-tripping."""
    rows = []
    for h in hyps:
        rows.append({
            "engine": h.engine,
            "text": h.text,
            "conf": h.conf,
            "ms": h.ms,
            "tokens": [
                {
                    "text": t.text,
                    "conf": t.conf,
                    "box": list(t.box) if t.box is not None else None,
                }
                for t in h.tokens
            ],
            "alternatives": [[str(alt_text), float(alt_score)] for alt_text, alt_score in h.alternatives],
        })
    return _canonical_json(rows)


def deserialize_hypotheses(raw: str) -> list[Hypothesis]:
    """Restore Hypothesis objects exactly as serialized by ``serialize_hypotheses``."""
    data = json.loads(raw)
    out: list[Hypothesis] = []
    for item in data:
        tokens = [
            Token(
                text=t["text"],
                conf=t.get("conf"),
                box=tuple(t["box"]) if t.get("box") is not None else None,  # type: ignore[arg-type]
            )
            for t in (item.get("tokens") or [])
        ]
        alternatives = [
            (str(alt[0]), float(alt[1]))
            for alt in (item.get("alternatives") or [])
        ]
        out.append(
            Hypothesis(
                engine=item["engine"],
                text=item["text"],
                conf=item.get("conf"),
                tokens=tokens,
                ms=float(item.get("ms", 0.0)),
                alternatives=alternatives,
            )
        )
    return out


def _restore_segment(seg: dict[str, Any]) -> dict[str, Any]:
    out = dict(seg)
    if isinstance(out.get("box"), list) and len(out["box"]) == 4:
        out["box"] = tuple(int(v) for v in out["box"])
    if isinstance(out.get("words"), list):
        restored_words = []
        for entry in out["words"]:
            if isinstance(entry, (list, tuple)) and len(entry) == 2:
                txt, wbox = entry
                if isinstance(wbox, list) and len(wbox) == 4:
                    wbox = tuple(int(v) for v in wbox)
                restored_words.append((txt, wbox))
            else:
                restored_words.append(entry)
        out["words"] = restored_words
    return out


def serialize_lines(lines: Sequence[Line], detector: str) -> str:
    rows = []
    for line in lines:
        rows.append({
            "id": line.id,
            "box": list(line.box),
            "quad": line.quad,
            "segments": line.segments,
            "crop_box": list(line.crop_box) if line.crop_box is not None else None,
            "flags": list(line.flags),
            "region_id": line.region_id,
            "reading_order": line.reading_order,
        })
    return _canonical_json({"detector": detector, "lines": rows})


def deserialize_lines(raw: str) -> tuple[list[Line], str]:
    data = json.loads(raw)
    detector = str(data.get("detector", ""))
    lines: list[Line] = []
    for item in data.get("lines") or []:
        box_raw = item["box"]
        crop_raw = item.get("crop_box")
        lines.append(
            Line(
                id=int(item["id"]),
                box=(int(box_raw[0]), int(box_raw[1]), int(box_raw[2]), int(box_raw[3])),
                quad=item["quad"],
                segments=[_restore_segment(s) for s in (item.get("segments") or [])],
                crop_box=(
                    (int(crop_raw[0]), int(crop_raw[1]), int(crop_raw[2]), int(crop_raw[3]))
                    if crop_raw is not None
                    else None
                ),
                flags=list(item.get("flags") or []),
                region_id=item.get("region_id"),
                reading_order=item.get("reading_order"),
            )
        )
    return lines, detector


# -- Tier 2 static-region image verification helpers --

def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img.astype(np.uint8, copy=False)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def compute_dhash(img: np.ndarray, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) for a region image."""
    gray = _to_gray(img)
    if gray.size == 0:
        return 0
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bool(bit))
    return value


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def compute_ink_density(img: np.ndarray, threshold: int = 200) -> float:
    gray = _to_gray(img)
    if gray.size == 0:
        return 0.0
    return float(np.count_nonzero(gray < threshold)) / float(gray.size)


def compute_ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Deterministic Gaussian-windowed SSIM in ``[-1.0, 1.0]`` using numpy/cv2 only."""
    ga = _to_gray(a).astype(np.float64)
    gb = _to_gray(b).astype(np.float64)
    if ga.size == 0 or gb.size == 0:
        return 0.0
    if ga.shape != gb.shape:
        gb = cv2.resize(gb, (ga.shape[1], ga.shape[0]), interpolation=cv2.INTER_AREA)

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    min_dim = min(ga.shape[0], ga.shape[1])
    ksize = min(11, min_dim if min_dim % 2 == 1 else max(1, min_dim - 1))
    if ksize < 3:
        mu_a = float(ga.mean())
        mu_b = float(gb.mean())
        var_a = float(ga.var())
        var_b = float(gb.var())
        cov = float(((ga - mu_a) * (gb - mu_b)).mean())
        num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)
        den = (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
        return float(num / den) if den > 0 else 1.0

    sigma = 1.5
    mu_a = cv2.GaussianBlur(ga, (ksize, ksize), sigma)
    mu_b = cv2.GaussianBlur(gb, (ksize, ksize), sigma)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sigma_a2 = np.maximum(0.0, cv2.GaussianBlur(ga * ga, (ksize, ksize), sigma) - mu_a2)
    sigma_b2 = np.maximum(0.0, cv2.GaussianBlur(gb * gb, (ksize, ksize), sigma) - mu_b2)
    sigma_ab = cv2.GaussianBlur(ga * gb, (ksize, ksize), sigma) - mu_ab

    num = (2.0 * mu_ab + c1) * (2.0 * sigma_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sigma_a2 + sigma_b2 + c2)
    ssim_map = num / den
    return float(np.mean(ssim_map))


def position_bucket(
    box: tuple[int, int, int, int],
    page_w: int,
    page_h: int,
    *,
    grid: int = 20,
) -> str:
    """Quantized normalized top-left and center page position bucket."""
    pw = max(1, int(page_w))
    ph = max(1, int(page_h))
    x0, y0, x1, y1 = box
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    x0_b = min(grid - 1, max(0, int((x0 / pw) * grid)))
    y0_b = min(grid - 1, max(0, int((y0 / ph) * grid)))
    cx_b = min(grid - 1, max(0, int((cx / pw) * grid)))
    cy_b = min(grid - 1, max(0, int((cy / ph) * grid)))
    return f"{x0_b}:{y0_b}:{cx_b}:{cy_b}"


def _make_tier2_scope_key(
    bucket: str,
    engine_name: str,
    model_artifact_sha256: str,
    decode_opts: dict[str, Any] | None,
) -> str:
    raw = _canonical_json({
        "v": 2,
        "bucket": bucket,
        "engine": engine_name,
        "model_sha256": model_artifact_sha256,
        "decode": decode_opts or {},
    }).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def is_static_region_candidate(
    region_img: np.ndarray | None,
    text_hint: str = "",
    *,
    is_handwritten: bool = False,
) -> bool:
    """Heuristic gate determining whether a region crop is eligible for Tier 2 caching.

    Explicitly excludes handwritten fill-in areas, blank boxes, tiny crops, and
    placeholder lines (e.g. ``____``).
    """
    if is_handwritten or region_img is None or region_img.size == 0:
        return False
    gray = _to_gray(region_img)
    h, w = gray.shape[:2]
    if h < 8 or w < 16:
        return False
    ink = compute_ink_density(gray)
    if ink < 0.005 or ink > 0.85:
        return False
    hint = (text_hint or "").strip()
    if hint and _FILL_PLACEHOLDER_RE.match(hint):
        return False
    return True


def _encode_gray_png(gray: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", gray)
    if not ok:
        raise ValueError("Failed to encode grayscale region crop as PNG")
    return buf.tobytes()


def _decode_gray_png(raw: bytes) -> np.ndarray | None:
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    return img


class LocalScanCache:
    """Thread-safe 3-tier persistent SQLite scan cache in WAL mode.

    When ``enabled=False``, acts as a strict zero-disk no-op (never creates the cache
    directory or database file and performs zero reads or writes).
    """

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        enabled: bool = True,
        max_mb: float = 512,
        ttl_days: int = 30,
        max_bytes: int | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.db_path = self.cache_dir / DB_FILENAME
        self.enabled = bool(enabled)
        self.max_mb: int | float = int(max_mb) if float(max_mb).is_integer() else float(max_mb)
        self.max_bytes = (
            max(0, int(max_bytes))
            if max_bytes is not None
            else max(0, int(float(max_mb) * 1024 * 1024))
        )
        self.ttl_days = max(0, int(ttl_days))
        self._lock = threading.RLock()
        self._local = threading.local()
        self._connections: list[sqlite3.Connection] = []
        self._initialized = False

    def _ensure_initialized(self) -> None:
        if not self.enabled or self._initialized:
            return
        with self._lock:
            if self._initialized:
                return
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            conn = self._get_conn_locked()
            conn.executescript(_SCHEMA_SQL)
            for key in _STAT_KEYS:
                conn.execute(
                    "INSERT OR IGNORE INTO cache_meta (key, value) VALUES (?, 0.0)",
                    (key,),
                )
            conn.commit()
            self._initialized = True

    def _get_conn_locked(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is not None:
            return conn
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=5.0,
            isolation_level=None,  # explicit transaction control for atomic WAL upserts
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        self._local.conn = conn
        self._connections.append(conn)
        return conn

    def _conn(self) -> sqlite3.Connection:
        self._ensure_initialized()
        with self._lock:
            return self._get_conn_locked()

    def _incr_meta_locked(self, conn: sqlite3.Connection, updates: dict[str, float]) -> None:
        for key, delta in updates.items():
            if delta:
                conn.execute(
                    "INSERT INTO cache_meta (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = value + excluded.value",
                    (key, float(delta)),
                )

    def _prune_expired_locked(self, conn: sqlite3.Connection, now: float) -> int:
        if self.ttl_days <= 0:
            return 0
        cutoff = now - (self.ttl_days * _SECONDS_PER_DAY)
        removed = 0
        for table in ("tier1_entries", "tier2_regions", "tier3_entries"):
            cur = conn.execute(f"DELETE FROM {table} WHERE created_at < ?", (cutoff,))
            removed += max(0, cur.rowcount)
        return removed

    def _total_size_locked(self, conn: sqlite3.Connection) -> tuple[int, int]:
        entries = 0
        total_bytes = 0
        for table in ("tier1_entries", "tier2_regions", "tier3_entries"):
            row = conn.execute(
                f"SELECT COUNT(*) AS cnt, COALESCE(SUM(size_bytes), 0) AS sz FROM {table}"
            ).fetchone()
            entries += int(row["cnt"])
            total_bytes += int(row["sz"])
        return entries, total_bytes

    def _enforce_budget_locked(self, conn: sqlite3.Connection, now: float) -> None:
        self._prune_expired_locked(conn, now)
        _, total_bytes = self._total_size_locked(conn)
        if total_bytes <= self.max_bytes:
            return
        while total_bytes > self.max_bytes:
            row = conn.execute(
                """
                SELECT tbl, cache_key, size_bytes, last_accessed_at FROM (
                    SELECT 'tier1_entries' AS tbl, cache_key, size_bytes, last_accessed_at
                    FROM tier1_entries
                    UNION ALL
                    SELECT 'tier2_regions' AS tbl, cache_key, size_bytes, last_accessed_at
                    FROM tier2_regions
                    UNION ALL
                    SELECT 'tier3_entries' AS tbl, cache_key, size_bytes, last_accessed_at
                    FROM tier3_entries
                )
                ORDER BY last_accessed_at ASC
                LIMIT 1
                """
            ).fetchone()
            if row is None:
                break
            conn.execute(f"DELETE FROM {row['tbl']} WHERE cache_key = ?", (row["cache_key"],))
            total_bytes -= int(row["size_bytes"])

    # -- Tier 1: exact SHA-256 cache --

    def get_tier1(self, key: str, *, stats: CacheStats | None = None) -> tuple[str, float] | None:
        if not self.enabled:
            return None
        now = time.time()
        cutoff = now - (self.ttl_days * _SECONDS_PER_DAY) if self.ttl_days > 0 else 0.0
        with self._lock:
            conn = self._conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT payload, compute_ms, created_at FROM tier1_entries WHERE cache_key = ?",
                    (key,),
                ).fetchone()
                if row is None or (cutoff > 0.0 and float(row["created_at"]) < cutoff):
                    if row is not None:
                        conn.execute("DELETE FROM tier1_entries WHERE cache_key = ?", (key,))
                    self._incr_meta_locked(conn, {"tier1_misses": 1.0})
                    conn.execute("COMMIT")
                    if stats is not None:
                        stats.add(tier1_misses=1)
                    return None
                compute_ms = float(row["compute_ms"])
                conn.execute(
                    "UPDATE tier1_entries SET last_accessed_at = ? WHERE cache_key = ?",
                    (now, key),
                )
                self._incr_meta_locked(conn, {"tier1_hits": 1.0, "saved_ms": compute_ms})
                conn.execute("COMMIT")
                if stats is not None:
                    stats.add(tier1_hits=1, saved_ms=compute_ms)
                return str(row["payload"]), compute_ms
            except BaseException:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

    def put_tier1(self, key: str, payload_json: str, *, compute_ms: float = 0.0) -> bool:
        if not self.enabled:
            return False
        size_bytes = len(payload_json.encode("utf-8"))
        if size_bytes > self.max_bytes:
            return False
        now = time.time()
        with self._lock:
            conn = self._conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT INTO tier1_entries (cache_key, payload, compute_ms, size_bytes, created_at, last_accessed_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        payload = excluded.payload,
                        compute_ms = excluded.compute_ms,
                        size_bytes = excluded.size_bytes,
                        created_at = excluded.created_at,
                        last_accessed_at = excluded.last_accessed_at
                    """,
                    (key, payload_json, max(0.0, float(compute_ms)), size_bytes, now, now),
                )
                self._enforce_budget_locked(conn, now)
                conn.execute("COMMIT")
                return True
            except BaseException:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

    # -- Tier 2: strictly verified static-template / boilerplate region cache --

    def get_tier2(
        self,
        region_img: np.ndarray,
        box: tuple[int, int, int, int],
        page_w: int,
        page_h: int,
        *,
        engine_name: str,
        model_artifact_sha256: str = "",
        decode_opts: dict[str, Any] | None = None,
        is_static: bool = True,
        max_hamming: int = 2,
        min_ssim: float = 0.96,
        max_aspect_diff: float = 0.02,
        max_ink_diff: float = 0.02,
        max_ink_rel_diff: float = 0.25,
        max_ink_xor: float = 0.02,
        tile_width: int = 40,
        max_tile_ink_xor: float = 0.08,
        max_tile_mean_diff: float = 8.0,
        stats: CacheStats | None = None,
    ) -> tuple[str, float] | None:
        if not self.enabled or not is_static:
            return None
        if region_img is None or region_img.size == 0:
            return None
        gray = _to_gray(region_img)
        h, w = gray.shape[:2]
        if h <= 0 or w <= 0:
            return None

        bucket = position_bucket(box, page_w, page_h)
        scope_key = _make_tier2_scope_key(bucket, engine_name, model_artifact_sha256, decode_opts)
        q_dhash = compute_dhash(gray)
        q_aspect = float(w) / float(h)
        q_ink = compute_ink_density(gray)
        now = time.time()
        cutoff = now - (self.ttl_days * _SECONDS_PER_DAY) if self.ttl_days > 0 else 0.0

        rejects = 0
        with self._lock:
            conn = self._conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                rows = conn.execute(
                    """
                    SELECT cache_key, dhash, aspect_ratio, ink_density, gray_png, payload, compute_ms, created_at
                    FROM tier2_regions
                    WHERE scope_key = ?
                    ORDER BY last_accessed_at DESC
                    """,
                    (scope_key,),
                ).fetchall()
                for row in rows:
                    if cutoff > 0.0 and float(row["created_at"]) < cutoff:
                        conn.execute("DELETE FROM tier2_regions WHERE cache_key = ?", (row["cache_key"],))
                        continue
                    # Gate 1: region-level dHash Hamming distance <= max_hamming
                    cand_dhash = int(row["dhash"], 16)
                    if hamming_distance(q_dhash, cand_dhash) > max_hamming:
                        rejects += 1
                        continue
                    # Gate 2: deterministic pixel verification (ALL must pass)
                    cand_aspect = float(row["aspect_ratio"])
                    aspect_rel = abs(q_aspect - cand_aspect) / max(q_aspect, cand_aspect, 1e-6)
                    if aspect_rel > max_aspect_diff:
                        rejects += 1
                        continue
                    cand_ink = float(row["ink_density"])
                    ink_abs = abs(q_ink - cand_ink)
                    ink_max = max(q_ink, cand_ink)
                    ink_rel = ink_abs / ink_max if ink_max > 0.0 else 0.0
                    if ink_abs > max_ink_diff or (ink_max > 0.01 and ink_rel > max_ink_rel_diff):
                        rejects += 1
                        continue
                    cand_gray = _decode_gray_png(bytes(row["gray_png"]))
                    if cand_gray is None or compute_ssim(gray, cand_gray) < min_ssim:
                        rejects += 1
                        continue
                    cmp_gray = (
                        cand_gray
                        if cand_gray.shape == gray.shape
                        else cv2.resize(cand_gray, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_AREA)
                    )
                    mask_q = gray < 200
                    mask_c = cmp_gray < 200
                    ink_union = int(np.count_nonzero(mask_q | mask_c))
                    ink_xor = (
                        float(np.count_nonzero(mask_q ^ mask_c)) / float(ink_union)
                        if ink_union > 0
                        else 0.0
                    )
                    if ink_xor > max_ink_xor:
                        rejects += 1
                        continue
                    # Localized tiled check catches single-digit edits in wide form lines
                    # (e.g. "Ref: 100001" vs "Ref: 100007") that pass global SSIM/ink-XOR.
                    tile_failed = False
                    step = max(8, int(tile_width))
                    for tx0 in range(0, gray.shape[1], step):
                        tx1 = min(gray.shape[1], tx0 + step)
                        t_q = gray[:, tx0:tx1]
                        t_c = cmp_gray[:, tx0:tx1]
                        tm_q = mask_q[:, tx0:tx1]
                        tm_c = mask_c[:, tx0:tx1]
                        t_union = int(np.count_nonzero(tm_q | tm_c))
                        if t_union >= 4:
                            t_xor = float(np.count_nonzero(tm_q ^ tm_c)) / float(t_union)
                            if t_xor > max_tile_ink_xor:
                                tile_failed = True
                                break
                        t_mad = float(np.mean(np.abs(t_q.astype(np.float32) - t_c.astype(np.float32))))
                        if t_mad > max_tile_mean_diff:
                            tile_failed = True
                            break
                    if tile_failed:
                        rejects += 1
                        continue

                    compute_ms = float(row["compute_ms"])
                    conn.execute(
                        "UPDATE tier2_regions SET last_accessed_at = ? WHERE cache_key = ?",
                        (now, row["cache_key"]),
                    )
                    updates: dict[str, float] = {"tier2_hits": 1.0, "saved_ms": compute_ms}
                    if rejects:
                        updates["tier2_rejects"] = float(rejects)
                    self._incr_meta_locked(conn, updates)
                    conn.execute("COMMIT")
                    if stats is not None:
                        stats.add(tier2_hits=1, tier2_rejects=rejects, saved_ms=compute_ms)
                    return str(row["payload"]), compute_ms

                if rejects:
                    self._incr_meta_locked(conn, {"tier2_rejects": float(rejects)})
                conn.execute("COMMIT")
                if stats is not None and rejects:
                    stats.add(tier2_rejects=rejects)
                return None
            except BaseException:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

    def put_tier2(
        self,
        region_img: np.ndarray,
        box: tuple[int, int, int, int],
        page_w: int,
        page_h: int,
        payload_json: str,
        *,
        engine_name: str,
        model_artifact_sha256: str = "",
        decode_opts: dict[str, Any] | None = None,
        compute_ms: float = 0.0,
        is_static: bool = True,
    ) -> bool:
        if not self.enabled or not is_static:
            return False
        if region_img is None or region_img.size == 0:
            return False
        gray = _to_gray(region_img)
        h, w = gray.shape[:2]
        if h <= 0 or w <= 0:
            return False

        bucket = position_bucket(box, page_w, page_h)
        scope_key = _make_tier2_scope_key(bucket, engine_name, model_artifact_sha256, decode_opts)
        dhash_hex = f"{compute_dhash(gray):016x}"
        aspect = float(w) / float(h)
        ink = compute_ink_density(gray)
        gray_png = _encode_gray_png(gray)
        size_bytes = len(payload_json.encode("utf-8")) + len(gray_png)
        if size_bytes > self.max_bytes:
            return False

        img_digest = hashlib.sha256(gray_png).hexdigest()
        cache_key = hashlib.sha256(f"{scope_key}:{dhash_hex}:{w}x{h}:{img_digest}".encode()).hexdigest()
        now = time.time()

        with self._lock:
            conn = self._conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT INTO tier2_regions (
                        cache_key, scope_key, bucket, dhash, aspect_ratio, ink_density,
                        width, height, gray_png, payload, compute_ms, size_bytes, created_at, last_accessed_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        payload = excluded.payload,
                        compute_ms = excluded.compute_ms,
                        size_bytes = excluded.size_bytes,
                        created_at = excluded.created_at,
                        last_accessed_at = excluded.last_accessed_at
                    """,
                    (
                        cache_key,
                        scope_key,
                        bucket,
                        dhash_hex,
                        aspect,
                        ink,
                        w,
                        h,
                        gray_png,
                        payload_json,
                        max(0.0, float(compute_ms)),
                        size_bytes,
                        now,
                        now,
                    ),
                )
                self._enforce_budget_locked(conn, now)
                conn.execute("COMMIT")
                return True
            except BaseException:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

    # -- Tier 3: exact decision cache for coherence / LLM correction --

    def get_tier3(self, key: str, *, stats: CacheStats | None = None) -> tuple[str, float] | None:
        if not self.enabled:
            return None
        now = time.time()
        cutoff = now - (self.ttl_days * _SECONDS_PER_DAY) if self.ttl_days > 0 else 0.0
        with self._lock:
            conn = self._conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT payload, compute_ms, created_at FROM tier3_entries WHERE cache_key = ?",
                    (key,),
                ).fetchone()
                if row is None or (cutoff > 0.0 and float(row["created_at"]) < cutoff):
                    if row is not None:
                        conn.execute("DELETE FROM tier3_entries WHERE cache_key = ?", (key,))
                    self._incr_meta_locked(conn, {"tier3_misses": 1.0})
                    conn.execute("COMMIT")
                    if stats is not None:
                        stats.add(tier3_misses=1)
                    return None
                compute_ms = float(row["compute_ms"])
                conn.execute(
                    "UPDATE tier3_entries SET last_accessed_at = ? WHERE cache_key = ?",
                    (now, key),
                )
                self._incr_meta_locked(conn, {"tier3_hits": 1.0, "saved_ms": compute_ms})
                conn.execute("COMMIT")
                if stats is not None:
                    stats.add(tier3_hits=1, saved_ms=compute_ms)
                return str(row["payload"]), compute_ms
            except BaseException:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

    def put_tier3(
        self,
        key: str,
        payload_json: str,
        *,
        compute_ms: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        if not self.enabled:
            return False
        if metadata is not None and _contains_secret(metadata):
            log.warning("refused to cache tier3 metadata containing forbidden secret/auth data")
            return False
        if _SECRET_VALUE_RE.search(payload_json):
            log.warning("refused to cache tier3 payload containing credential-like string")
            return False
        try:
            parsed_payload = json.loads(payload_json)
        except json.JSONDecodeError:
            parsed_payload = None
        if parsed_payload is not None and _contains_secret(parsed_payload):
            log.warning("refused to cache tier3 payload containing forbidden secret/auth data")
            return False

        meta_json = _canonical_json(metadata) if metadata is not None else None
        size_bytes = len(payload_json.encode("utf-8")) + (len(meta_json.encode("utf-8")) if meta_json else 0)
        if size_bytes > self.max_bytes:
            return False
        now = time.time()
        with self._lock:
            conn = self._conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT INTO tier3_entries (cache_key, payload, metadata, compute_ms, size_bytes, created_at, last_accessed_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        payload = excluded.payload,
                        metadata = excluded.metadata,
                        compute_ms = excluded.compute_ms,
                        size_bytes = excluded.size_bytes,
                        created_at = excluded.created_at,
                        last_accessed_at = excluded.last_accessed_at
                    """,
                    (key, payload_json, meta_json, max(0.0, float(compute_ms)), size_bytes, now, now),
                )
                self._enforce_budget_locked(conn, now)
                conn.execute("COMMIT")
                return True
            except BaseException:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

    # -- Maintenance & observability --

    def prune_expired(self) -> int:
        if not self.enabled:
            return 0
        now = time.time()
        with self._lock:
            conn = self._conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                removed = self._prune_expired_locked(conn, now)
                conn.execute("COMMIT")
                return removed
            except BaseException:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

    def stats(self) -> dict[str, Any]:
        if not self.enabled:
            return {
                "enabled": False,
                "db_path": str(self.db_path),
                "entries": 0,
                "size_bytes": 0,
                "size_mb": 0.0,
                "max_mb": self.max_mb,
                "ttl_days": self.ttl_days,
                "tier1_hits": 0,
                "tier1_misses": 0,
                "tier2_hits": 0,
                "tier2_rejects": 0,
                "tier3_hits": 0,
                "tier3_misses": 0,
                "saved_ms": 0.0,
                "hit_rate": 0.0,
            }
        with self._lock:
            conn = self._conn()
            now = time.time()
            conn.execute("BEGIN IMMEDIATE")
            try:
                self._prune_expired_locked(conn, now)
                entries, size_bytes = self._total_size_locked(conn)
                meta_rows = conn.execute("SELECT key, value FROM cache_meta").fetchall()
                meta = {str(r["key"]): float(r["value"]) for r in meta_rows}
                conn.execute("COMMIT")
            except BaseException:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
        t1_hits = int(meta.get("tier1_hits", 0.0))
        t1_misses = int(meta.get("tier1_misses", 0.0))
        t2_hits = int(meta.get("tier2_hits", 0.0))
        t2_rejects = int(meta.get("tier2_rejects", 0.0))
        t3_hits = int(meta.get("tier3_hits", 0.0))
        t3_misses = int(meta.get("tier3_misses", 0.0))
        saved_ms = round(meta.get("saved_ms", 0.0), 3)
        total_hits = t1_hits + t2_hits + t3_hits
        # Exclude per-candidate tier2_rejects from the denominator so one lookup
        # checked against multiple templates does not distort lookup hit rate.
        total_lookups = total_hits + t1_misses + t3_misses
        hit_rate = round(min(1.0, total_hits / total_lookups), 4) if total_lookups > 0 else 0.0
        return {
            "enabled": True,
            "db_path": str(self.db_path),
            "entries": entries,
            "size_bytes": size_bytes,
            "size_mb": round(size_bytes / (1024.0 * 1024.0), 4),
            "max_mb": self.max_mb,
            "ttl_days": self.ttl_days,
            "tier1_hits": t1_hits,
            "tier1_misses": t1_misses,
            "tier2_hits": t2_hits,
            "tier2_rejects": t2_rejects,
            "tier3_hits": t3_hits,
            "tier3_misses": t3_misses,
            "saved_ms": saved_ms,
            "hit_rate": hit_rate,
        }

    def clear(self) -> dict[str, Any]:
        if not self.enabled:
            return {"cleared": True, "removed_entries": 0, "size_bytes": 0}
        with self._lock:
            conn = self._conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                removed = 0
                for table in ("tier1_entries", "tier2_regions", "tier3_entries"):
                    cur = conn.execute(f"DELETE FROM {table}")
                    removed += max(0, cur.rowcount)
                for key in _STAT_KEYS:
                    conn.execute(
                        "INSERT INTO cache_meta (key, value) VALUES (?, 0.0) "
                        "ON CONFLICT(key) DO UPDATE SET value = 0.0",
                        (key,),
                    )
                conn.execute("COMMIT")
            except BaseException:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            try:
                conn.execute("VACUUM")
            except sqlite3.OperationalError:
                pass
            _, remaining_bytes = self._total_size_locked(conn)
            return {
                "cleared": True,
                "removed_entries": removed,
                "size_bytes": remaining_bytes,
            }

    def close(self) -> None:
        with self._lock:
            for conn in self._connections:
                try:
                    conn.close()
                except Exception:
                    pass
            self._connections.clear()
            self._local = threading.local()
            self._initialized = False


# -- Module-level singleton honoring current settings --

_default_lock = threading.Lock()
_default_cache: LocalScanCache | None = None
_default_sig: tuple[bool, str, int, int] | None = None


def get_cache() -> LocalScanCache:
    """Return the process-wide ``LocalScanCache`` matching current ``config.settings``."""
    global _default_cache, _default_sig
    s = config.settings
    sig = (bool(s.ocr_cache_enabled), str(s.ocr_cache_dir), int(s.ocr_cache_max_mb), int(s.ocr_cache_ttl_days))
    with _default_lock:
        if _default_cache is None or _default_sig != sig:
            if _default_cache is not None:
                _default_cache.close()
            _default_cache = LocalScanCache(
                s.ocr_cache_dir,
                enabled=s.ocr_cache_enabled,
                max_mb=s.ocr_cache_max_mb,
                ttl_days=s.ocr_cache_ttl_days,
            )
            _default_sig = sig
        return _default_cache


def reset_default_cache() -> None:
    """Close and clear the cached singleton (primarily for tests)."""
    global _default_cache, _default_sig
    with _default_lock:
        if _default_cache is not None:
            _default_cache.close()
        _default_cache = None
        _default_sig = None
