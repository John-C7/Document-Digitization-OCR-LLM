// Find in a run (spec 010): every match of a query in the run's final words, in reading order.
// Matching ignores case and accents and treats curly quotes as straight ones, like the server's
// history search (backend/docdigitize/find.py).
import type { Run } from '../api/types';

export interface Match {
  page: number; // page index
  line: number; // line id
  li: number; // line index on the page
  word: number; // first word of the match
  last: number; // last word of the match (a query can span words)
}

const QUOTES: Record<string, string> = { '‘': "'", '’': "'", '‚': "'", '“': '"', '”': '"', '„': '"', '–': '-', '—': '-' };

/** The folded text and, for each folded character, the index of the original one. */
export function fold(text: string): { text: string; origin: number[] } {
  let out = '';
  const origin: number[] = [];
  for (let i = 0; i < text.length; i++) {
    const c = QUOTES[text[i]] ?? text[i];
    // toLowerCase doesn't casefold ß as Python does; do it by hand so both sides agree
    for (const f of c.normalize('NFKD').replace(/\p{M}/gu, '').toLocaleLowerCase().replace(/ß/g, 'ss')) {
      out += f;
      origin.push(i);
    }
  }
  return { text: out, origin };
}

export const MIN_QUERY = 2;

export function findInRun(run: Run, query: string): Match[] {
  const needle = fold(query.trim().replace(/\s+/g, ' ')).text;
  if (needle.length < MIN_QUERY) return [];
  const out: Match[] = [];
  for (const p of run.pages) {
    const finals = run.final?.[String(p.index)];
    p.lines.forEach((line, li) => {
      const words = finals?.[li] ?? line.words.map((w) => w.text);
      // the line as it reads, remembering where each word starts and ends
      let text = '';
      const spans: { word: number; start: number; end: number }[] = [];
      words.forEach((w, wi) => {
        if (!w) return;
        if (text) text += ' ';
        spans.push({ word: wi, start: text.length, end: text.length + w.length });
        text += w;
      });
      const f = fold(text);
      let at = f.text.indexOf(needle);
      while (at >= 0) {
        const start = f.origin[at];
        const end = f.origin[at + needle.length - 1];
        const hit = spans.filter((s) => s.end > start && s.start <= end);
        if (hit.length) out.push({ page: p.index, line: line.id, li, word: hit[0].word, last: hit[hit.length - 1].word });
        at = f.text.indexOf(needle, at + needle.length);
      }
    });
  }
  return out;
}

/** Word keys "<page>:<line>:<word>" covered by matches, for highlighting. */
export function matchKeys(matches: Match[], page: number): Set<string> {
  const keys = new Set<string>();
  for (const m of matches) if (m.page === page) for (let w = m.word; w <= m.last; w++) keys.add(`${m.page}:${m.line}:${w}`);
  return keys;
}
