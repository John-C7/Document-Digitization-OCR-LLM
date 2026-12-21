"""Persistent searchable document collection index (Section 15).

Stores a compact JSON index at `<runs_dir>/.search_index.json` written atomically so
readers never observe a half-written file. Only valid 12-hex run directories containing
`run.json` are indexed; subdirectories like `batches/` and corrupt files are skipped.

Rule 9 ("One final text"): all indexed text and jump locations derive strictly from
`review.final_words` / `review.final_lines` / `review.final_text`.
"""
from __future__ import annotations

import datetime
import json
import math
import os
import re
import tempfile
import threading
from collections import Counter
from functools import lru_cache
from pathlib import Path

from . import find, review
from .errors import InputError

_INDEX_FILE = ".search_index.json"
_SCHEMA_VERSION = 1
_ID = re.compile(r"\A[0-9a-f]{12}\Z")
_TOKEN_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
_DATE_RE = re.compile(r"\A\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2})?\Z")

VALID_MODES = ("lexical", "semantic", "hybrid")
MAX_LIMIT = 200
MAX_LEXICAL_LOCATIONS = 20
MAX_SEMANTIC_LOCATIONS = 5
_TRIGRAM_MIN_OVERLAP = 0.25
# In-process lock (single-worker assumption); external run.json edits are reconciled via mtime_ns/size.
_LOCK = threading.RLock()
# Parsed index cache keyed by str(index_path) -> (st_mtime_ns, st_size, docs)
_INDEX_CACHE: dict[str, tuple[int, int, dict[str, dict]]] = {}


def _index_path(runs_dir: Path) -> Path:
    return Path(runs_dir) / _INDEX_FILE


def _tokenize(folded_text: str) -> list[str]:
    return [tok for tok in _TOKEN_RE.findall(folded_text) if tok]


@lru_cache(maxsize=4096)
def _char_trigrams(token: str) -> frozenset[str]:
    if len(token) < 3:
        return frozenset({token}) if token else frozenset()
    return frozenset(token[i:i + 3] for i in range(len(token) - 2))


def _dice(a: set[str] | frozenset[str], b: set[str] | frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return (2.0 * len(a & b)) / (len(a) + len(b))


def _union_box(boxes: list[list[float] | tuple[float, ...] | None]) -> list[float] | None:
    valid = [b for b in boxes if isinstance(b, (list, tuple)) and len(b) == 4]
    if not valid:
        return None
    x0 = min(float(b[0]) for b in valid)
    y0 = min(float(b[1]) for b in valid)
    x1 = max(float(b[2]) for b in valid)
    y1 = max(float(b[3]) for b in valid)
    return [x0, y0, x1, y1]


def _validate_date(value: str | None, field: str) -> str | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str) or not _DATE_RE.match(value):
        raise InputError(f"{field} must be ISO format YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS.")
    try:
        if len(value) == 10:
            datetime.date.fromisoformat(value)
        else:
            datetime.datetime.fromisoformat(value)
    except ValueError as exc:
        raise InputError(f"{field} is not a valid calendar date: {value!r}.") from exc
    return value


def extract_document_entry(run: dict) -> dict:
    """Build a compact searchable index entry from a run dictionary."""
    final_txt = review.final_text(run)
    flat = " ".join(final_txt.split())
    folded_text = find.fold(flat)[0]
    tokens = _tokenize(folded_text)
    tf = dict(Counter(tokens))

    pages = run.get("pages") or []
    line_entries: list[dict] = []
    for p in pages:
        p_idx = p.get("index", 0)
        fwords_per_line = review.final_words(run, p)
        flines = review.final_lines(run, p)
        for li, line in enumerate(p.get("lines") or []):
            orig_words = line.get("words") or []
            fwords = fwords_per_line[li] if li < len(fwords_per_line) else []
            kept_words: list[dict] = []
            for wi, (orig_w, w_text) in enumerate(zip(orig_words, fwords)):
                cleaned = " ".join((w_text or "").split())
                if not cleaned:
                    continue
                box = orig_w.get("box")
                kept_words.append({
                    "wi": wi,
                    "text": cleaned,
                    "box": list(box) if isinstance(box, (list, tuple)) and len(box) == 4 else None,
                })
            if kept_words:
                line_text = " ".join(w["text"] for w in kept_words)
            elif li < len(flines):
                line_text = " ".join((flines[li] or "").split())
            else:
                line_text = ""
            if not line_text:
                continue
            line_box = line.get("box")
            line_entries.append({
                "page": p_idx,
                "line_id": line.get("id"),
                "li": li,
                "text": line_text,
                "box": list(line_box) if isinstance(line_box, (list, tuple)) and len(line_box) == 4 else None,
                "words": kept_words,
            })

    rs = review.summary(run) if run.get("review") else None
    first_page = pages[0] if pages else None
    images = (first_page or {}).get("images") or {}
    source = run.get("source") or {}
    summary = run.get("summary") or {}

    return {
        "id": run["id"],
        "name": source.get("name", ""),
        "created_at": run.get("created_at", ""),
        "pages": source.get("pages", len(pages)),
        "lines": summary.get("lines", len(line_entries)),
        "mean_conf": float(summary.get("mean_conf", 0.0)),
        "corrected": bool(run.get("correction")),
        "reviewed": [rs["flagged_decided"], rs["flagged"]] if rs else None,
        "thumb": images.get("original"),
        "engines_used": list(run.get("engines_used") or []),
        "final_text": final_txt,
        "folded_text": folded_text,
        "tf": tf,
        "word_count": sum(tf.values()),
        "line_entries": line_entries,
    }


def _run_stat(run_file: Path) -> tuple[int, int] | None:
    try:
        st = run_file.stat()
        return st.st_mtime_ns, st.st_size
    except OSError:
        return None


def _stamp_entry(entry: dict, st: tuple[int, int] | None) -> dict:
    if st is not None:
        entry["_run_mtime_ns"], entry["_run_size"] = st
    return entry


def _load_index_unlocked(runs_dir: Path) -> dict[str, dict] | None:
    path = _index_path(runs_dir)
    key = str(path)
    try:
        st = path.stat()
    except OSError:
        _INDEX_CACHE.pop(key, None)
        return None
    cached = _INDEX_CACHE.get(key)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2]
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        _INDEX_CACHE.pop(key, None)
        return None
    if not isinstance(raw, dict) or raw.get("version") != _SCHEMA_VERSION:
        _INDEX_CACHE.pop(key, None)
        return None
    docs = raw.get("docs")
    if not isinstance(docs, dict):
        _INDEX_CACHE.pop(key, None)
        return None
    valid: dict[str, dict] = {}
    for k, v in docs.items():
        if isinstance(k, str) and _ID.match(k) and isinstance(v, dict) and v.get("id") == k:
            valid[k] = v
    _INDEX_CACHE[key] = (st.st_mtime_ns, st.st_size, valid)
    return valid


def _save_index_unlocked(runs_dir: Path, docs: dict[str, dict]) -> None:
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    idx_path = _index_path(runs_dir)
    payload = json.dumps({"version": _SCHEMA_VERSION, "docs": docs}, ensure_ascii=False)
    fd, tmp_name = tempfile.mkstemp(dir=runs_dir, prefix=".search_index-", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
        tmp.replace(idx_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    key = str(idx_path)
    try:
        st = idx_path.stat()
        _INDEX_CACHE[key] = (st.st_mtime_ns, st.st_size, docs)
    except OSError:
        _INDEX_CACHE.pop(key, None)


def _disk_run_files(runs_dir: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if not runs_dir.exists():
        return found
    for child in runs_dir.iterdir():
        if not _ID.match(child.name):
            continue
        try:
            if child.is_symlink() or not child.is_dir():
                continue
            run_file = child / "run.json"
            if run_file.is_symlink() or not run_file.is_file():
                continue
            found[child.name] = run_file
        except OSError:
            continue
    return found


def _load_run_file(run_file: Path, expected_id: str) -> dict | None:
    try:
        data = json.loads(run_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("id") != expected_id:
        return None
    if not isinstance(data.get("pages"), list):
        return None
    return data


def _rebuild_unlocked(runs_dir: Path) -> dict[str, dict]:
    docs: dict[str, dict] = {}
    for run_id, run_file in _disk_run_files(runs_dir).items():
        st = _run_stat(run_file)
        run = _load_run_file(run_file, run_id)
        if run is None:
            continue
        try:
            docs[run_id] = _stamp_entry(extract_document_entry(run), st)
        except (KeyError, TypeError, ValueError):
            continue
    if runs_dir.exists():
        _save_index_unlocked(runs_dir, docs)
    else:
        _INDEX_CACHE.pop(str(_index_path(runs_dir)), None)
    return docs


def _reconcile_unlocked(runs_dir: Path) -> dict[str, dict]:
    if not runs_dir.exists():
        _INDEX_CACHE.pop(str(_index_path(runs_dir)), None)
        return {}
    disk = _disk_run_files(runs_dir)
    loaded = _load_index_unlocked(runs_dir)
    if loaded is None:
        return _rebuild_unlocked(runs_dir)
    docs = dict(loaded)
    disk_ids = set(disk.keys())
    idx_ids = set(docs.keys())
    changed = False
    for stale in idx_ids - disk_ids:
        docs.pop(stale, None)
        changed = True
    for run_id in sorted(disk_ids):
        run_file = disk[run_id]
        st = _run_stat(run_file)
        existing = docs.get(run_id)
        if (
            existing is not None
            and st is not None
            and existing.get("_run_mtime_ns") == st[0]
            and existing.get("_run_size") == st[1]
        ):
            continue
        run = _load_run_file(run_file, run_id)
        if run is None:
            if run_id in docs:
                docs.pop(run_id, None)
                changed = True
            continue
        try:
            docs[run_id] = _stamp_entry(extract_document_entry(run), st)
            changed = True
        except (KeyError, TypeError, ValueError):
            continue
    if changed:
        _save_index_unlocked(runs_dir, docs)
    return docs


def index_run(runs_dir: Path, run: dict) -> None:
    """Insert or update a single run in the persistent search index."""
    run_id = run.get("id")
    if not isinstance(run_id, str) or not _ID.match(run_id):
        raise InputError(f"Invalid run id for search index: {run_id!r}.")
    runs_dir = Path(runs_dir)
    run_file = runs_dir / run_id / "run.json"
    st = _run_stat(run_file) if run_file.is_file() and not run_file.is_symlink() else None
    entry = _stamp_entry(extract_document_entry(run), st)
    with _LOCK:
        # Missing/corrupt index loads safely as None; subsequent _reconcile_unlocked() self-heals other runs.
        loaded = _load_index_unlocked(runs_dir)
        docs = dict(loaded) if loaded is not None else {}
        docs[run_id] = entry
        _save_index_unlocked(runs_dir, docs)


def remove_run(runs_dir: Path, run_id: str) -> None:
    """Remove a deleted run from the persistent search index."""
    runs_dir = Path(runs_dir)
    with _LOCK:
        loaded = _load_index_unlocked(runs_dir)
        if loaded is None or run_id not in loaded:
            return
        docs = dict(loaded)
        docs.pop(run_id, None)
        _save_index_unlocked(runs_dir, docs)


def rebuild_index(runs_dir: Path) -> int:
    """Rebuild the entire search index from valid run directories on disk."""
    runs_dir = Path(runs_dir)
    with _LOCK:
        docs = _rebuild_unlocked(runs_dir)
        return len(docs)


def _line_snippet(text: str, start: int, end: int) -> dict[str, str]:
    room = max(0, find.SNIPPET - (end - start)) // 2
    before = text[max(0, start - room):start]
    after = text[end:end + room]
    if start - room > 0:
        before = "…" + before[before.find(" ") + 1:] if " " in before else "…" + before
    if end + room < len(text):
        after = after[:after.rfind(" ")] + "…" if " " in after else after + "…"
    return {"before": before, "hit": text[start:end], "after": after}


def _word_char_spans(words: list[dict]) -> list[tuple[int, int, dict]]:
    spans: list[tuple[int, int, dict]] = []
    pos = 0
    for i, w in enumerate(words):
        if i > 0:
            pos += 1
        end = pos + len(w["text"])
        spans.append((pos, end, w))
        pos = end
    return spans


def _lexical_match(entry: dict, q: str, needle: str) -> tuple[float, int, dict | None, list[dict]]:
    if not needle:
        return 0.0, 0, None, []
    folded_doc = entry.get("folded_text")
    if isinstance(folded_doc, str) and needle not in folded_doc:
        return 0.0, 0, None, []

    locations: list[dict] = []
    total_hits = 0

    for le in entry.get("line_entries") or []:
        line_text = le.get("text", "")
        if not line_text:
            continue
        folded, origin = find.fold(line_text)
        if not folded:
            continue
        words = le.get("words") or []
        spans = _word_char_spans(words) if words else []
        at = folded.find(needle)
        while at >= 0:
            total_hits += 1
            if len(locations) < MAX_LEXICAL_LOCATIONS:
                start = origin[at]
                end = origin[at + len(needle) - 1] + 1
                matched_words = [w for s0, s1, w in spans if s1 > start and s0 < end]
                if matched_words:
                    word_index = matched_words[0]["wi"]
                    last_word = matched_words[-1]["wi"]
                    box = _union_box([w.get("box") for w in matched_words]) or le.get("box")
                else:
                    word_index = None
                    last_word = None
                    box = le.get("box")
                locations.append({
                    "page": le["page"],
                    "line_id": le["line_id"],
                    "li": le["li"],
                    "word_index": word_index,
                    "last_word": last_word,
                    "box": box,
                    "text": line_text,
                    "snippet": _line_snippet(line_text, start, end),
                })
            at = folded.find(needle, at + len(needle))

    doc_hit = find.search(entry.get("final_text", ""), q)
    if doc_hit is None and total_hits == 0:
        return 0.0, 0, None, []

    hits = max(total_hits, doc_hit["hits"] if doc_hit else 0)
    match = doc_hit["match"] if doc_hit else (locations[0]["snippet"] if locations else None)
    wc = max(1, int(entry.get("word_count") or 0))
    score = 1.0 + math.log1p(hits) / math.log1p(wc + 1)
    return score, hits, match, locations


def _semantic_locations(entry: dict, q_tokens: list[str], q_trigrams: list[frozenset[str]]) -> list[dict]:
    scored_lines: list[tuple[float, dict, list[dict], int, int]] = []
    q_set = set(q_tokens)

    for le in entry.get("line_entries") or []:
        line_text = le.get("text", "")
        if not line_text:
            continue
        words = le.get("words") or []
        spans = _word_char_spans(words) if words else []
        matched_words: list[dict] = []
        line_score = 0.0
        best_char_span: tuple[int, int] | None = None

        if words:
            for s0, s1, w in spans:
                w_folded = find.fold(w["text"])[0]
                w_tokens = _tokenize(w_folded)
                if not w_tokens:
                    continue
                w_hit = 0.0
                for wt in w_tokens:
                    if wt in q_set:
                        w_hit = max(w_hit, 1.0)
                    else:
                        wt_tri = _char_trigrams(wt)
                        for qt_tri in q_trigrams:
                            ov = _dice(wt_tri, qt_tri)
                            if ov >= _TRIGRAM_MIN_OVERLAP:
                                w_hit = max(w_hit, ov * 0.8)
                if w_hit > 0.0:
                    line_score += w_hit
                    matched_words.append(w)
                    if best_char_span is None:
                        best_char_span = (s0, s1)
                    else:
                        best_char_span = (min(best_char_span[0], s0), max(best_char_span[1], s1))
        else:
            line_tokens = _tokenize(find.fold(line_text)[0])
            for lt in line_tokens:
                if lt in q_set:
                    line_score += 1.0
                else:
                    lt_tri = _char_trigrams(lt)
                    for qt_tri in q_trigrams:
                        ov = _dice(lt_tri, qt_tri)
                        if ov >= _TRIGRAM_MIN_OVERLAP:
                            line_score += ov * 0.8
                            break

        if line_score <= 0.0:
            continue
        start, end = best_char_span if best_char_span is not None else (0, len(line_text))
        scored_lines.append((line_score, le, matched_words, start, end))

    scored_lines.sort(key=lambda item: (-item[0], item[1]["page"], item[1]["li"]))
    out: list[dict] = []
    for _, le, matched_words, start, end in scored_lines[:MAX_SEMANTIC_LOCATIONS]:
        if matched_words:
            word_index = matched_words[0]["wi"]
            last_word = matched_words[-1]["wi"]
            box = _union_box([w.get("box") for w in matched_words]) or le.get("box")
        else:
            word_index = None
            last_word = None
            box = le.get("box")
        out.append({
            "page": le["page"],
            "line_id": le["line_id"],
            "li": le["li"],
            "word_index": word_index,
            "last_word": last_word,
            "box": box,
            "text": le["text"],
            "snippet": _line_snippet(le["text"], start, end),
        })
    return out


def _build_idf(all_docs: dict[str, dict]) -> dict[str, float]:
    n_docs = len(all_docs)
    df: Counter[str] = Counter()
    for entry in all_docs.values():
        for term in (entry.get("tf") or {}):
            df[term] += 1
    return {term: math.log((n_docs + 1) / (count + 1)) + 1.0 for term, count in df.items()}


def _semantic_score(entry: dict, q_tokens: list[str], q_trigrams: list[frozenset[str]],
                    idf: dict[str, float], n_docs: int) -> float:
    if not q_tokens:
        return 0.0
    doc_tf = entry.get("tf") or {}
    if not doc_tf:
        return 0.0

    default_idf = math.log((n_docs + 1) / 1.0) + 1.0
    q_tf = Counter(q_tokens)

    # TF-IDF cosine similarity
    dot = 0.0
    q_norm_sq = 0.0
    for term, q_count in q_tf.items():
        w_q = q_count * idf.get(term, default_idf)
        q_norm_sq += w_q * w_q
        d_count = doc_tf.get(term, 0)
        if d_count:
            w_d = d_count * idf.get(term, default_idf)
            dot += w_q * w_d

    cosine = 0.0
    if dot > 0.0 and q_norm_sq > 0.0:
        d_norm_sq = sum((c * idf.get(t, default_idf)) ** 2 for t, c in doc_tf.items())
        if d_norm_sq > 0.0:
            cosine = dot / (math.sqrt(q_norm_sq) * math.sqrt(d_norm_sq))

    # Character 3-gram Dice overlap fallback for OCR typos
    doc_tri_list = [_char_trigrams(term) for term in doc_tf]
    best_overlaps: list[float] = []
    for qt_tri in q_trigrams:
        best = max((_dice(qt_tri, dt_tri) for dt_tri in doc_tri_list), default=0.0)
        best_overlaps.append(best if best >= _TRIGRAM_MIN_OVERLAP else 0.0)
    trigram_score = sum(best_overlaps) / len(best_overlaps) if best_overlaps else 0.0

    if cosine == 0.0 and trigram_score == 0.0:
        return 0.0
    return (0.7 * cosine) + (0.3 * trigram_score)


def _merge_locations(primary: list[dict], secondary: list[dict], cap: int) -> list[dict]:
    out: list[dict] = []
    seen: set[tuple] = set()
    for loc in (*primary, *secondary):
        key = (loc.get("page"), loc.get("line_id"), loc.get("word_index"), loc.get("last_word"))
        if key in seen:
            continue
        seen.add(key)
        out.append(loc)
        if len(out) >= cap:
            break
    return out


def _matches_filters(
    entry: dict,
    *,
    doc_id: str | None,
    name_filter: str | None,
    date_from: str | None,
    date_to: str | None,
    corrected: bool | None,
    reviewed: bool | None,
    engine: str | None,
    min_conf: float | None,
) -> bool:
    if doc_id and entry.get("id") != doc_id:
        return False
    if name_filter and name_filter.casefold() not in (entry.get("name") or "").casefold():
        return False
    created = entry.get("created_at") or ""
    if date_from:
        if not created:
            return False
        cmp_val = created[:len(date_from)] if len(date_from) == 10 else created[:19]
        if cmp_val < date_from:
            return False
    if date_to:
        if not created:
            return False
        cmp_val = created[:len(date_to)] if len(date_to) == 10 else created[:19]
        if cmp_val > date_to:
            return False
    if corrected is not None and bool(entry.get("corrected")) is not bool(corrected):
        return False
    if reviewed is not None and (entry.get("reviewed") is not None) is not bool(reviewed):
        return False
    if engine and engine not in (entry.get("engines_used") or []):
        return False
    if min_conf is not None and float(entry.get("mean_conf", 0.0)) < min_conf:
        return False
    return True


def _base_summary(entry: dict) -> dict:
    return {
        "id": entry["id"],
        "name": entry["name"],
        "created_at": entry["created_at"],
        "pages": entry["pages"],
        "lines": entry["lines"],
        "mean_conf": entry["mean_conf"],
        "corrected": entry["corrected"],
        "reviewed": entry["reviewed"],
        "thumb": entry["thumb"],
        "engines_used": entry.get("engines_used") or [],
    }


def search_collection(
    runs_dir: Path,
    query: str = "",
    *,
    mode: str = "hybrid",
    doc_id: str | None = None,
    name_filter: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    corrected: bool | None = None,
    reviewed: bool | None = None,
    engine: str | None = None,
    min_conf: float | None = None,
    limit: int = 30,
) -> dict:
    """Search and filter the indexed document collection."""
    q = find.check_query(query)
    if mode not in VALID_MODES:
        raise InputError(f"Unknown search mode {mode!r}; use lexical, semantic, or hybrid.")
    if isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= MAX_LIMIT):
        raise InputError(f"limit must be an integer between 1 and {MAX_LIMIT}.")
    norm_from = _validate_date(date_from, "date_from")
    norm_to = _validate_date(date_to, "date_to")
    if norm_from and norm_to:
        from_cmp = norm_from if len(norm_from) > 10 else f"{norm_from}T00:00:00"
        to_cmp = norm_to if len(norm_to) > 10 else f"{norm_to}T23:59:59"
        if from_cmp > to_cmp:
            raise InputError("date_from must not be after date_to.")
    if min_conf is not None:
        if isinstance(min_conf, bool) or not isinstance(min_conf, (int, float)) or not math.isfinite(float(min_conf)):
            raise InputError("min_conf must be a finite number between 0.0 and 1.0.")
        min_conf = float(min_conf)
        if not (0.0 <= min_conf <= 1.0):
            raise InputError("min_conf must be between 0.0 and 1.0.")

    runs_dir = Path(runs_dir)
    with _LOCK:
        all_docs = dict(_reconcile_unlocked(runs_dir))

    candidates = [
        entry for entry in all_docs.values()
        if _matches_filters(
            entry,
            doc_id=doc_id,
            name_filter=name_filter,
            date_from=norm_from,
            date_to=norm_to,
            corrected=corrected,
            reviewed=reviewed,
            engine=engine,
            min_conf=min_conf,
        )
    ]

    if not q:
        candidates.sort(key=lambda e: (e.get("created_at") or "", e.get("id") or ""), reverse=True)
        results = [
            _base_summary(e) | {"score": 0.0, "match_mode": mode, "locations": []}
            for e in candidates[:limit]
        ]
        return {"query": q, "mode": mode, "total_indexed": len(all_docs), "results": results}

    needle = find.fold(q)[0]
    if mode in ("semantic", "hybrid"):
        q_tokens = _tokenize(needle)
        q_trigrams = [_char_trigrams(t) for t in q_tokens]
        idf = _build_idf(all_docs)
    else:
        q_tokens = []
        q_trigrams = []
        idf = {}
    n_docs = len(all_docs)

    results: list[dict] = []
    for entry in candidates:
        lex_score = 0.0
        sem_score = 0.0
        hits = 0
        match: dict | None = None
        lex_locs: list[dict] = []
        sem_locs: list[dict] = []

        if mode in ("lexical", "hybrid"):
            lex_score, hits, match, lex_locs = _lexical_match(entry, q, needle)
        if mode in ("semantic", "hybrid"):
            sem_score = _semantic_score(entry, q_tokens, q_trigrams, idf, n_docs)
            if sem_score > 0.0:
                sem_locs = _semantic_locations(entry, q_tokens, q_trigrams)

        if mode == "lexical":
            score = lex_score
            locations = lex_locs
        elif mode == "semantic":
            score = sem_score
            locations = sem_locs
            if match is None and sem_locs:
                match = sem_locs[0]["snippet"]
        else:
            score = lex_score + sem_score
            locations = _merge_locations(lex_locs, sem_locs, MAX_LEXICAL_LOCATIONS)
            if match is None and locations:
                match = locations[0]["snippet"]

        if score <= 0.0:
            continue

        item = _base_summary(entry) | {
            "score": round(score, 4),
            "match_mode": mode,
            "locations": locations,
            "hits": hits,
        }
        if match is not None:
            item["match"] = match
        results.append(item)

    # Sort by score descending, tie-breaking by created_at and id descending (stable sort)
    results.sort(key=lambda r: (r.get("created_at") or "", r.get("id") or ""), reverse=True)
    results.sort(key=lambda r: -r["score"])

    return {
        "query": q,
        "mode": mode,
        "total_indexed": len(all_docs),
        "results": results[:limit],
    }
