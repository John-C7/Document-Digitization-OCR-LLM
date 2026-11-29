# ADR-0005: Proofreading is a word-level layer over the consensus

Status: accepted (v3.1, `specs/008`)

**Context.** The flagged words hold 85% of the word errors on IAM (`docs/findings.md`), so a person
who checks only those words fixes most of the page. The studio needs to save that work.

There were three ways to store it:
1. an edited copy of the transcript;
2. edits to the correction's line strings;
3. decisions keyed to consensus words.

The first two lose the link between a word and its ink and its votes. They also clash with the
correction: re-running the LLM would overwrite the human, or the human would overwrite the LLM.

**Decision.**
- A decision (`accept`, or `edit` with text, where an empty text removes the word) is stored per
  consensus word, as `"<page>:<line id>:<word index>"`, in `run["review"]`.
- A word's final text is the decision, else the correction's reading of that word, else the
  consensus word.
- `review.word_map` maps a corrected line back onto the consensus words. It uses difflib, and
  ROVER's aligner inside n:m blocks. It is tested so that joining the mapped words gives the
  corrected line back exactly. A line nobody reviewed therefore reads exactly as before.
- `run["final"]` (per page, line and word) is recomputed whenever a run is loaded or saved. The
  studio, every export, scoring (`metrics.reviewed`) and history search read it, so "what the page
  says now" has a single answer.

**Consequences.**
- Re-running or discarding the correction never loses a human decision. An `accept` keeps the text
  the person saw, even if a later correction reads the word differently.
- A reviewer can't split one consensus word into two lines, or add a line. Typing "red eyed" into
  one word is allowed. Line-level edits would need a new kind of decision.
- The review is measurable effort: `summary.changed` / `flagged_decided` per page. That gives a
  future evaluation a "human minutes per page" number next to CER.

**Revisit when** documents need line-level restructuring (tables, marginalia) or several reviewers
work on the same run.
