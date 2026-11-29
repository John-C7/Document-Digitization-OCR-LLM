# ADR-0003: The LLM may only change low-confidence words

Status: accepted (v3); still to be evaluated with a key (`specs/003` [HAND])

**Context.** A free LLM rewrite is fluent, but it may stop matching the page: it modernises spellings,
"fixes" grammar the writer used and invents missing words. Archival transcription values faithfulness.

**Decision.**
- The default mode marks flagged words (conf < 0.6) with the alternatives the other engines read.
- The model must return the same number of lines as JSON.
- Edits to unflagged words, and insertions, are reverted and counted.
- Free mode stays for comparison.

**Consequences.**
- The LLM can't fix an error the vote was confident about. On IAM, 15% of word errors are in
  unflagged words.
- That trade-off is deliberate, and the eval with `--llm` measures it.
