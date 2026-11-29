// Proofreading (spec 008): which words to check, in what order, and what to offer for each.
// The server owns the final text (run.final) and the decisions; this file only reads them.
import type { Decision, Run } from '../api/types';

export interface WordAddr {
  page: number; // page index
  line: number; // line id
  li: number; // line index on the page
  word: number; // word index in the consensus line
}

export const addrKey = (a: { page: number; line: number; word: number }) => `${a.page}:${a.line}:${a.word}`;

/** Flagged words in reading order (page, line, word), or every word with `all`. */
export function reviewQueue(run: Run, all = false): WordAddr[] {
  const out: WordAddr[] = [];
  for (const p of run.pages)
    p.lines.forEach((line, li) =>
      line.words.forEach((w, word) => {
        if (all || w.flagged) out.push({ page: p.index, line: line.id, li, word });
      }),
    );
  return out;
}

/** The index of the next word without a decision after `from` (wrapping around once), or -1. */
export function nextUndecided(queue: WordAddr[], decisions: Record<string, Decision>, from: number, dir: 1 | -1 = 1): number {
  const n = queue.length;
  for (let k = 1; k <= n; k++) {
    const i = (((from + dir * k) % n) + n) % n;
    if (!decisions[addrKey(queue[i])]) return i;
  }
  return -1;
}

export function finalWord(run: Run, a: WordAddr): string {
  return run.final?.[String(a.page)]?.[a.li]?.[a.word] ?? run.pages[a.page]?.lines[a.li]?.words[a.word]?.text ?? '';
}

/** The LLM correction's reading of this word ('' = it dropped the word), or null without a correction. */
export function llmWord(run: Run, a: WordAddr): string | null {
  const w = run.correction?.words?.[String(a.page)]?.[a.li]?.[a.word];
  return w === undefined ? null : w;
}

export interface ReviewOption {
  text: string; // '' = "no word here"
  sources: string[]; // engine names, 'llm', 'you'
  current: boolean;
}

/** Distinct readings (case-insensitive): the current final text, the LLM's, then each engine's by weight. */
export function optionsFor(run: Run, a: WordAddr, weights: Record<string, number>): ReviewOption[] {
  const w = run.pages[a.page]?.lines[a.li]?.words[a.word];
  if (!w) return [];
  const decided = run.review?.decisions[addrKey(a)];
  const current = finalWord(run, a);
  const out: ReviewOption[] = [];
  const add = (text: string, source: string | null, isCurrent = false) => {
    const t = text.trim();
    const found = out.find((o) => o.text.toLocaleLowerCase() === t.toLocaleLowerCase());
    if (found) {
      if (source && !found.sources.includes(source)) found.sources.push(source);
      found.current ||= isCurrent;
      return;
    }
    out.push({ text: t, sources: source ? [source] : [], current: isCurrent });
  };
  add(current, decided?.action === 'edit' ? 'you' : null, true);
  const llm = llmWord(run, a);
  if (llm !== null) add(llm, 'llm');
  const engines = Object.keys(w.votes).sort((x, y) => (weights[y] ?? 1) - (weights[x] ?? 1) || x.localeCompare(y));
  for (const e of engines) add(w.votes[e] ?? '', e);
  return out;
}

export interface ReviewProgress {
  flagged: number;
  checked: number; // flagged words with a decision
  decided: number; // all decisions, flagged or not
  changed: number;
}

export function progress(run: Run): ReviewProgress {
  const s = run.review?.summary;
  if (s) return { flagged: s.flagged, checked: s.flagged_decided, decided: s.decided, changed: s.changed };
  return { flagged: run.summary.flagged, checked: 0, decided: 0, changed: 0 };
}

/** How a decision reads in the panel. */
export function describe(run: Run, a: WordAddr): string {
  const d = run.review?.decisions[addrKey(a)];
  if (!d) return 'Not checked yet';
  const original = run.pages[a.page]?.lines[a.li]?.words[a.word]?.text ?? '';
  if (d.text === '') return 'Removed';
  if (d.action === 'accept') return d.text === original ? 'Confirmed' : `Confirmed “${d.text}”`;
  return `Changed to “${d.text}”`;
}
