import type { CoherenceEdit } from '../api/types';

/** Stable key matching `${line_id}:${word_idx}` for coherence edit lookup on a page. */
export function coherenceKey(lineId: number, wordIdx: number): string {
  return `${lineId}:${wordIdx}`;
}

/** Index a page's coherence edits by `${line_id}:${word_idx}` for O(1) lookup while rendering. */
export function indexCoherenceEdits(edits?: CoherenceEdit[] | null): Map<string, CoherenceEdit> {
  const map = new Map<string, CoherenceEdit>();
  if (!edits) return map;
  for (const edit of edits) {
    map.set(coherenceKey(edit.line_id, edit.word_idx), edit);
  }
  return map;
}

/** Return true when a coherence edit still applies to the displayed word text. */
export function isCoherenceEditActive(
  edit: CoherenceEdit | undefined,
  displayedText: string,
  showFinal: boolean,
): edit is CoherenceEdit {
  if (!edit) return false;
  return !showFinal || displayedText === edit.replacement;
}

/** Format a concise human-readable provenance tooltip for a coherence-rescored word. */
export function formatCoherenceTooltip(edit: CoherenceEdit): string {
  const sign = edit.margin >= 0 ? '+' : '';
  const margin = Number.isFinite(edit.margin) ? `${sign}${edit.margin.toFixed(2)}` : '–';
  const base = `Coherence (${edit.backend}): ${edit.original} → ${edit.replacement} · margin ${margin}`;
  return edit.reason ? `${base} · ${edit.reason}` : base;
}
