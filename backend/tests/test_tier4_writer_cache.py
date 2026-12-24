"""Tests for Spec 013 (Milestone 1.4): Tier-4 writer-adaptive bulk cache."""
from __future__ import annotations

import json
import sqlite3
import time

import numpy as np

from docdigitize.cache import (
    CLASSICAL_EMBEDDING_SPACE,
    CacheStats,
    LocalScanCache,
    WriterProfile,
    classical_word_descriptor,
    get_cache,
    validate_writer_id,
)
from docdigitize.model import ConsensusLine, Word
from htr_pipeline.reader.ctc import ctc_prefix_beam_search_top_k


def _word_crop(seed: int = 0, w: int = 80, h: int = 32) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 255, dtype=np.uint8)
    for x in range(8, w - 8, 12):
        y0 = int(rng.integers(6, 12))
        y1 = int(rng.integers(20, h - 4))
        img[y0:y1, x : x + 4] = 0
    return img


def _make_line(lid: int, tokens: list[tuple[str, float, dict[str, str | None]]]) -> ConsensusLine:
    words = [
        Word(
            text=txt,
            conf=conf,
            votes=votes,
            support=[e for e, v in votes.items() if v == txt],
            flagged=conf < 0.6,
        )
        for txt, conf, votes in tokens
    ]
    return ConsensusLine(
        id=lid,
        box=(0, lid * 40, 400, lid * 40 + 32),
        quad=[[0, lid * 40], [400, lid * 40], [400, lid * 40 + 32], [0, lid * 40 + 32]],
        hypotheses={},
        words=words,
        text=" ".join(w.text for w in words),
        conf=float(np.mean([w.conf for w in words])) if words else 0.0,
    )


def test_SC_013_01_writer_scoping_privacy_cleanup_and_disabled(tmp_path):
    assert validate_writer_id("tolstoy_book-1") == "tolstoy_book-1"
    assert validate_writer_id("bad/path!") is None
    assert validate_writer_id("a" * 65) is None

    # Disabled cache performs zero disk writes even with writer_id
    disabled_dir = tmp_path / "disabled_cache"
    disabled_cache = LocalScanCache(disabled_dir, enabled=False)
    wp_off = WriterProfile(writer_id="author1", cache=disabled_cache)
    wp_off.record_human_edit("missp", "properword")
    assert not disabled_dir.exists()

    # Ephemeral profile does NOT persist to SQLite
    c = LocalScanCache(tmp_path / "db", enabled=True, max_mb=1)
    ephem = WriterProfile(writer_id=None, cache=None)
    ephem.record_human_edit("teh", "specialterm")
    assert c.list_writers() == []

    # Persistent profile persists and respects isolation + delete + clear
    w1 = WriterProfile(writer_id="writer_a", cache=c)
    w2 = WriterProfile(writer_id="writer_b", cache=c)
    w1.record_human_edit("wrd", "Quillworth")
    desc = classical_word_descriptor(_word_crop(1))
    w1.add_prototype("Quillworth", desc, aspect_ratio=2.5, conf=0.98, human_verified=True)
    w1.save()

    assert "writer_a" in [w["writer_id"] for w in c.list_writers()]
    # Cross-writer isolation
    assert "quillworth" not in w2.lexicon()
    assert w2.lookup_prototype(desc, aspect_ratio=2.5, embedding_space_id=CLASSICAL_EMBEDDING_SPACE, word_len=10, crop_w=80) is None

    # Reload from SQLite preserves state
    w1_reloaded = WriterProfile.load("writer_a", cache=c)
    assert "quillworth" in w1_reloaded.lexicon()

    # Stats include Tier-4 tables in entries/size_bytes
    st = c.stats()
    assert st["entries"] >= 2
    assert st["size_bytes"] > 0

    # Secret key guard refuses secret-like writer profiles
    assert c.delete_writer("writer_a") is True
    assert c.list_writers() == []

    # clear() removes Tier-4 tables too
    w2.record_human_edit("foo", "barword")
    w2.save()
    res = c.clear()
    assert res["cleared"] is True
    assert c.list_writers() == []


def test_SC_013_02_writer_lexicon_bigrams_confusions_and_ctc_bonus():
    wp = WriterProfile()
    ln1 = _make_line(0, [
        ("Bella", 0.96, {"crnn": "Bella", "paddle": "Bella"}),
        ("wrote", 0.96, {"crnn": "wrote", "paddle": "wrote"}),
        ("1862", 0.99, {"crnn": "1862", "paddle": "1862"}),
        ("INV-1234", 0.99, {"crnn": "INV-1234", "paddle": "INV-1234"}),
        ("01/02/2025", 0.99, {"crnn": "01/02/2025", "paddle": "01/02/2025"}),
    ])
    wp.observe_lines([ln1, ln1])
    lex = wp.lexicon()
    assert "bella" in lex and "wrote" in lex
    # Numeric/date/ref-code tokens MUST be excluded from WriterLexicon beam bonus
    assert "1862" not in lex
    assert "inv-1234" not in lex
    assert "01/02/2025" not in lex
    assert ("bella", "wrote") in wp.bigrams()

    # Human review edit enters immediately (count >= 1) and records confusion
    wp.record_human_edit("Belia", "Bella")
    assert wp.confusions()["belia"] == "bella"

    # CTC prefix beam search soft bonus prefers writer lexicon word when acoustic probabilities are close
    chars = list("ab ")
    probs = np.zeros((2, 1, 4), dtype=np.float32)
    probs[0, 0] = [0.05, 0.46, 0.45, 0.04]  # 'a' slightly ahead of 'b'
    probs[1, 0] = [0.90, 0.05, 0.03, 0.02]
    plain = ctc_prefix_beam_search_top_k(probs, chars, beam_width=4, top_k=2)[0]
    assert plain[0][0] == "a"
    boosted = ctc_prefix_beam_search_top_k(
        probs, chars, beam_width=4, top_k=2, writer_lexicon=frozenset({"b"}), writer_bonus=0.2
    )[0]
    assert boosted[0][0] == "b"


def test_SC_013_03_bounded_prototypes_and_fast_numpy_lookup():
    wp = WriterProfile(max_prototypes=1000)
    rng = np.random.default_rng(42)
    mat = rng.normal(size=(1000, 96)).astype(np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    for i in range(1000):
        # Pure alphabetic synthetic word (numeric tokens are intentionally blocked by SC-013-04)
        suf = "".join(chr(97 + ((i // (26**k)) % 26)) for k in range(3))
        wp.add_prototype(f"word{suf}", mat[i], aspect_ratio=2.5, conf=0.98)
    assert wp.prototype_count() == 1000

    # Overflow evicts to stay bounded <= 1000
    extra = rng.normal(size=(96,)).astype(np.float32)
    extra /= np.linalg.norm(extra)
    wp.add_prototype("overflowword", extra, aspect_ratio=2.5, conf=0.98)
    assert wp.prototype_count() == 1000

    # Drift guard rejects update if incoming cosine < 0.70 (check "wordbaa" since "wordaaa" was LRU-evicted)
    q = mat[1].copy()
    ortho = rng.normal(size=(96,)).astype(np.float32)
    ortho -= np.dot(ortho, q) * q
    ortho /= np.linalg.norm(ortho)
    assert wp.add_prototype("wordbaa", ortho, aspect_ratio=2.5, conf=0.98) is False

    # Vectorized NumPy cosine lookup stays fast (< 2 ms even in busy Python, target < 0.2 ms warm)
    t0 = time.perf_counter()
    for _ in range(20):
        hit = wp.lookup_prototype(
            extra, aspect_ratio=2.5, embedding_space_id=CLASSICAL_EMBEDDING_SPACE, word_len=12, crop_w=80
        )
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / 20.0
    assert hit is not None and hit[0] == "overflowword"
    assert avg_ms < 2.0


def test_SC_013_04_anti_poisoning_gates():
    wp = WriterProfile()
    crop = _word_crop(7, w=80, h=32)
    desc = classical_word_descriptor(crop)
    wp.add_prototype("Quillworth", desc, aspect_ratio=2.5, conf=0.97)
    wp.add_prototype("then", desc, aspect_ratio=2.5, conf=0.97)
    wp.add_prototype("1862", desc, aspect_ratio=2.5, conf=0.97)

    # Protected numeric tokens NEVER cached as prototypes
    assert "1862" not in {p.word_text for p in wp._prototypes}

    # Short classical word / narrow box rejected (len >= 4 and w >= 20 guard, plus < 4 rejected)
    assert wp.lookup_prototype(desc, aspect_ratio=2.5, embedding_space_id=CLASSICAL_EMBEDDING_SPACE, word_len=3, crop_w=80) is None
    assert wp.lookup_prototype(desc, aspect_ratio=2.5, embedding_space_id=CLASSICAL_EMBEDDING_SPACE, word_len=10, crop_w=16) is None

    # Mismatched embedding space NEVER compared
    assert wp.lookup_prototype(desc, aspect_ratio=2.5, embedding_space_id="htr-v4-emb64:deadbeef", word_len=10, crop_w=80) is None

    # Rescue gate: allowed only when candidate is in CTC top-K OR Levenshtein <= 2
    stats = CacheStats()
    assert wp.can_rescue("Quillworth", "Quilworth", ctc_beams=[], stats=stats) is True
    assert wp.can_rescue("Quillworth", "completelydifferent", ctc_beams=[], stats=stats) is False
    assert stats.tier4_proto_rejects == 1
    # Numeric token never rescued
    assert wp.can_rescue("1860", "1862", ctc_beams=["1860"], stats=stats) is False


def test_SC_013_05_writer_adaptive_cascade_hysteresis_and_cooldown():
    wp = WriterProfile()
    # Warm-up pages 1..3 never tighten
    for _ in range(3):
        wp.record_page_agreement(total_lines=10, agreed_lines=10)
    assert wp.cascade_tightened() is False

    # Page 4+: rolling agreement >= 95% over >= 20 lines tightens
    wp.record_page_agreement(total_lines=10, agreed_lines=10)
    assert wp.cascade_tightened() is True

    # Single-page abrupt drop < 80% immediately reverts & triggers 2-page cooldown
    wp.record_page_agreement(total_lines=10, agreed_lines=7)
    assert wp.cascade_tightened() is False

    # Cooldown pages: even 100% agreement does not immediately re-tighten
    wp.record_page_agreement(total_lines=10, agreed_lines=10)
    assert wp.cascade_tightened() is False
    wp.record_page_agreement(total_lines=10, agreed_lines=10)
    assert wp.cascade_tightened() is False


def test_SC_013_06_tier4_observability_counters():
    st = CacheStats()
    st.add(
        tier4_lexicon_boosts=3,
        tier4_proto_hits=2,
        tier4_proto_rejects=1,
        tier4_cascade_skips=5,
        tier4_saved_ms=420.5,
        writer_profile_words=18,
    )
    d = st.to_dict()
    assert d["tier4_lexicon_boosts"] == 3
    assert d["tier4_proto_hits"] == 2
    assert d["tier4_proto_rejects"] == 1
    assert d["tier4_cascade_skips"] == 5
    assert d["tier4_saved_ms"] == 420.5
    assert d["writer_profile_words"] == 18


def test_SC_013_01_profile_saves_merge_instead_of_overwriting(tmp_path):
    c = LocalScanCache(tmp_path / "db", enabled=True)
    WriterProfile(writer_id="w", cache=c).save()
    run = WriterProfile.load("w", c)
    review = WriterProfile.load("w", c)
    review.record_human_edit("teh", "Quillworth")
    review.save()
    line = [("house", 0.99, {"crnn": "house", "paddle": "house"})]
    run.observe_lines([_make_line(0, line), _make_line(1, line)])
    run.record_page_agreement(total_lines=5, agreed_lines=5)
    run.save()

    stored = WriterProfile.load("w", c)
    assert {"quillworth", "house"} <= stored.lexicon()
    assert stored.confusions()["teh"] == "quillworth"
    assert "quillworth" in run.lexicon()          # the run also picks up the edit
    run.save()                                    # nothing new: counts must not grow
    assert WriterProfile.load("w", c)._lex_counts == stored._lex_counts
    assert WriterProfile.load("w", c)._pages_seen == 1


def test_SC_013_01_prototypes_from_two_holders_are_both_kept(tmp_path):
    c = LocalScanCache(tmp_path / "db", enabled=True)
    WriterProfile(writer_id="w", cache=c).save()
    a, b = WriterProfile.load("w", c), WriterProfile.load("w", c)
    for prof, word, seed in ((a, "Quillworth", 1), (b, "Haversham", 2)):
        desc = classical_word_descriptor(_word_crop(seed))
        assert prof.add_prototype(word, desc, aspect_ratio=2.5, conf=1.0, human_verified=True)
        prof.save()
    assert {p.word_text for p in WriterProfile.load("w", c)._prototypes} == {"Quillworth", "Haversham"}


def test_SC_013_01_deleted_writer_stays_deleted(tmp_path):
    c = LocalScanCache(tmp_path / "db", enabled=True)
    fresh = WriterProfile.load("new", c)          # first page of a new writer creates the profile
    fresh.record_human_edit("a", "alpha")
    fresh.save()
    assert c.delete_writer("new") is True
    fresh.record_human_edit("b", "bravo")
    fresh.save()                                  # next page of the same run
    assert c.list_writers() == []
    assert "bravo" in fresh.lexicon()             # the run itself keeps working

    # Deleted between load and the first save.
    early = WriterProfile.load("early", c)
    c.delete_writer("early")
    early.record_human_edit("e", "echo")
    early.save()
    assert c.list_writers() == []

    # Deleted and started again: the old holder must not pour its words into the new profile.
    old = WriterProfile(writer_id="again", cache=c)
    old.record_human_edit("c", "charlie")
    old.save()
    c.delete_writer("again")
    WriterProfile(writer_id="again", cache=c).save()
    old.save()
    assert WriterProfile.load("again", c).lexicon() == frozenset()


def test_SC_013_01_profiles_expire_by_last_use(tmp_path):
    c = LocalScanCache(tmp_path / "db", enabled=True, ttl_days=30)
    desc = classical_word_descriptor(_word_crop(1))
    for wid in ("active", "idle"):
        wp = WriterProfile(writer_id=wid, cache=c)
        wp.record_human_edit("x", "Quillworth")
        wp.add_prototype("Quillworth", desc, aspect_ratio=2.5, conf=1.0, human_verified=True)
        wp.save()
    old = time.time() - 31 * 86400
    conn = c._conn()
    conn.execute("UPDATE tier4_writer_profiles SET created_at = ?", (old,))
    conn.execute("UPDATE tier4_word_prototypes SET created_at = ?, last_accessed_at = ?", (old, old))
    conn.execute("UPDATE tier4_writer_profiles SET last_accessed_at = ? WHERE writer_id = 'idle'", (old,))
    c.prune_expired()
    assert [w["writer_id"] for w in c.list_writers()] == ["active"]
    assert WriterProfile.load("active", c).prototype_count() == 1
    assert WriterProfile.load("idle", c).lexicon() == frozenset()

    # Loading counts as use.
    conn.execute("UPDATE tier4_writer_profiles SET last_accessed_at = ?", (time.time() - 29 * 86400,))
    WriterProfile.load("active", c)
    assert c.list_writers()[0]["last_accessed_at"] > time.time() - 60


def _run_with_writer(client):
    opts = json.dumps({"writer_id": "anna", "weights": {"tesseract": 0, "crnn": 0}})
    run = client.post("/api/runs", data={"sample_id": "sample_2_line", "options": opts}).json()
    line = run["pages"][0]["lines"][0]
    return run, {"ops": [{"page": 0, "line": line["id"], "word": 0, "action": "edit", "text": "Quillworth"}]}


def test_SC_013_02_review_edit_teaches_the_writer_profile(client):
    run, body = _run_with_writer(client)
    r = client.post(f"/api/runs/{run['id']}/review", json=body)
    assert r.status_code == 200, r.text
    assert "quillworth" in WriterProfile.load("anna", get_cache()).lexicon()


def test_SC_013_02_review_is_saved_even_if_the_profile_is_not(client, monkeypatch):
    run, body = _run_with_writer(client)

    def broken(self):
        raise OSError("disk full")

    monkeypatch.setattr(WriterProfile, "save", broken)
    r = client.post(f"/api/runs/{run['id']}/review", json=body)
    assert r.status_code == 200, r.text
    assert client.get(f"/api/runs/{run['id']}").json()["review"] is not None


def test_SC_013_01_evicted_profile_is_written_again_in_full(tmp_path):
    c = LocalScanCache(tmp_path / "db", enabled=True)
    wp = WriterProfile(writer_id="w", cache=c)
    wp.record_human_edit("a", "alpha")
    wp.add_prototype("alpha", classical_word_descriptor(_word_crop(1)), aspect_ratio=2.5, conf=1.0, human_verified=True)
    wp.record_page_agreement(total_lines=5, agreed_lines=5)
    wp.save()
    c._conn().execute("DELETE FROM tier4_writer_profiles")   # what LRU eviction does
    c._conn().execute("DELETE FROM tier4_word_prototypes")
    wp.record_human_edit("b", "bravo")
    wp.save()
    stored = WriterProfile.load("w", c)
    assert stored.lexicon() == {"alpha", "bravo"}
    assert stored.prototype_count() == 1 and stored._pages_seen == 1


def test_SC_013_01_unreadable_profile_does_not_stop_the_run(tmp_path, monkeypatch):
    c = LocalScanCache(tmp_path / "db", enabled=True)

    def locked():
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(c, "_conn", locked)
    assert WriterProfile.load("w", c).lexicon() == frozenset()
