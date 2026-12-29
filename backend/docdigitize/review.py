"""Proofreading (spec 008): a human's word-level decisions on top of the consensus.

A word is addressed by (page index, line id, word index) in the consensus. Its *final* text is the
reviewer's decision if there is one, else the LLM correction's reading of that word, else the
consensus word. The correction is stored as line strings, so `word_map` maps each corrected line
back onto the consensus words with the same word diff that constrained correction uses (difflib),
chosen so that joining the mapped words gives the corrected line back exactly. A line nobody
reviewed therefore reads exactly as before; reviewing never changes what correction did elsewhere.

Every reader of "the text of a run" (exports, scores, history search) goes through `final_lines`,
`final_text` or `run["final"]`, so there is one answer to "what does this page say now".
"""
from __future__ import annotations

import difflib
import time

from . import tables
from .errors import InputError
from .rover import align

ACTIONS = ("accept", "edit", "clear")
MAX_WORD = 100


def word_map(consensus: list[str], corrected: str) -> list[str]:
    """The corrected line spread over the consensus words: one string per consensus word ("" = gone).

    Invariant: " ".join(w for w in result if w) == " ".join(corrected.split()).
    """
    new = corrected.split()
    out = [""] * len(consensus)
    pending: list[str] = []          # words inserted before any consensus word
    last = -1                        # index of the last consensus word that received text
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, consensus, new, autojunk=False).get_opcodes():
        if tag in ("equal", "replace") and i2 - i1 == j2 - j1:
            for k in range(i2 - i1):
                out[i1 + k] = new[j1 + k]
            last = i2 - 1
        elif tag == "replace":       # n:m: pair words by spelling (ROVER's aligner)
            carry: list[str] = []    # unpaired new words join the next paired word ("red" + "eyed")
            for i, j in align(consensus[i1:i2], new[j1:j2]):
                if j is None:
                    continue
                if i is None:
                    carry.append(new[j1 + j])
                    continue
                out[i1 + i] = " ".join([*carry, new[j1 + j]])
                carry, last = [], i1 + i
            if carry:                # nothing paired after them: join the word before
                if last >= 0:
                    out[last] = " ".join(x for x in (out[last], *carry) if x)
                else:
                    pending += carry
        elif tag == "delete":
            pass
        else:                        # insert: join the word before, or wait for the first one
            if last >= 0:
                out[last] = " ".join(x for x in (out[last], *new[j1:j2]) if x)
            else:
                pending += new[j1:j2]
    if pending:
        if consensus:
            first = next((i for i, w in enumerate(out) if w), 0)
            out[first] = " ".join([*pending, out[first]]).strip()
        else:                        # nothing to hang it on: keep the text rather than lose it
            out = [" ".join(pending)]
    return out


def _key(page: int, line: int, word: int) -> str:
    return f"{page}:{line}:{word}"


def _decisions(run: dict) -> dict:
    return (run.get("review") or {}).get("decisions") or {}


def suggested_words(run: dict, page: dict) -> list[list[str]]:
    """Per line: the correction's reading of each consensus word, or the consensus word itself."""
    corr = (run.get("correction") or {}).get("pages", {}).get(str(page["index"]))
    out = []
    for li, line in enumerate(page["lines"]):
        words = [w["text"] for w in line["words"]]
        if corr is not None and li < len(corr):
            out.append(word_map(words, corr[li]))
        else:
            out.append(words)
    return out


def final_words(run: dict, page: dict) -> list[list[str]]:
    decided = _decisions(run)
    out = suggested_words(run, page)
    for li, line in enumerate(page["lines"]):
        for wi in range(len(line["words"])):
            d = decided.get(_key(page["index"], line["id"], wi))
            if d is not None and wi < len(out[li]):
                out[li][wi] = d["text"]
    return out


def final_lines(run: dict, page: dict) -> list[str]:
    corr = (run.get("correction") or {}).get("pages", {}).get(str(page["index"]))
    decided = _decisions(run)
    prefix = f"{page['index']}:"
    if not any(k.startswith(prefix) for k in decided):
        # nothing reviewed on this page: the stored lines, untouched (keeps a free-mode correction's spacing)
        if corr:
            return list(corr)
        return [line["text"] for line in page["lines"]]
    return [" ".join(w for w in words if w) for words in final_words(run, page)]


def final_text(run: dict) -> str:
    return "\n\n".join("\n".join(x for x in final_lines(run, p) if x) for p in run["pages"])


def summary(run: dict) -> dict:
    decided = _decisions(run)
    flagged = flagged_decided = changed = 0
    for p in run["pages"]:
        for line in p["lines"]:
            for wi, w in enumerate(line["words"]):
                d = decided.get(_key(p["index"], line["id"], wi))
                flagged += w["flagged"]
                if d is not None:
                    flagged_decided += w["flagged"]
                    changed += d["text"] != w["text"]
    return {"decided": len(decided), "changed": changed, "flagged": flagged, "flagged_decided": flagged_decided}


def refresh(run: dict) -> dict:
    """Recompute what derives from the decisions: `final` (per page, per line, per word) and the summary."""
    run.setdefault("review", None)
    corr = run.get("correction")
    if corr:  # the LLM's reading of each consensus word, which the studio offers as an option
        corr["words"] = {str(p["index"]): suggested_words(run, p) for p in run["pages"]
                         if str(p["index"]) in corr.get("pages", {})}
    run["final"] = {str(p["index"]): final_words(run, p) for p in run["pages"]}
    for p in run["pages"]:
        if p.get("tables"):
            tables.sync_cells_with_lines(p["tables"], p["lines"], final_lines(run, p))
    if run.get("review"):
        run["review"]["summary"] = summary(run)
    return run


def apply(run: dict, ops: list[dict]) -> dict:
    """Validate every op first, then apply them in order. One bad op changes nothing."""
    words = {(p["index"], line["id"]): line["words"] for p in run["pages"] for line in p["lines"]}
    for op in ops:
        addr = (op.get("page"), op.get("line"), op.get("word"))
        action = op.get("action")
        if action not in ACTIONS:
            raise InputError(f"Unknown review action {action!r}; use accept, edit or clear.")
        line = words.get((addr[0], addr[1]))
        if line is None or not isinstance(addr[2], int) or not 0 <= addr[2] < len(line):
            raise InputError(f"There is no word {addr[2]} in line {addr[1]} of page {addr[0]}.")
        if action == "edit":
            text = op.get("text")
            if not isinstance(text, str):
                raise InputError("An edit needs text (an empty string removes the word).")
            if len(text) > MAX_WORD or "\n" in text or "\r" in text:
                raise InputError(f"A word is at most {MAX_WORD} characters, on one line.")
    review = run.get("review") or {"decisions": {}}
    decided = dict(review.get("decisions") or {})
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    pages = {p["index"]: p for p in run["pages"]}
    for op in ops:
        k = _key(op["page"], op["line"], op["word"])
        if op["action"] == "clear":
            decided.pop(k, None)
            continue
        if op["action"] == "accept":
            page = pages[op["page"]]
            li = next(i for i, line in enumerate(page["lines"]) if line["id"] == op["line"])
            text = suggested_words(run, page)[li][op["word"]] if k not in decided else decided[k]["text"]
        else:
            text = " ".join(op["text"].split())
        decided[k] = {"action": op["action"], "text": text, "at": now}
    run["review"] = {"decisions": decided, "updated_at": now} if decided else None
    return refresh(run)
