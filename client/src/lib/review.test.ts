import { describe, expect, it } from 'vitest';
import { addrKey, describe as describeDecision, nextUndecided, optionsFor, progress, reviewQueue } from './review';
import { makeRun } from './testRun';

const SCENARIO = 'SC-008-05';

const run = () =>
  makeRun([
    [
      [['The', 0.9], ['doorman', 0.4, { paddle: 'doorman', crnn: 'DOORMEN', tesseract: null }], ['turned', 0.9]],
      [['his', 0.5, { paddle: 'his', crnn: 'HIS', tesseract: 'bis' }], ['attention', 0.95]],
    ],
    [[['to', 0.3, { paddle: 'te', crnn: 'TO', tesseract: 'to' }]]],
  ]);

describe(`review queue and options (${SCENARIO})`, () => {
  it('orders flagged words by page, line and word, or every word with "all"', () => {
    const r = run();
    expect(reviewQueue(r).map(addrKey)).toEqual(['0:0:1', '0:10:0', '1:0:0']);
    expect(reviewQueue(r, true)).toHaveLength(6);
    expect(reviewQueue(r)[1]).toEqual({ page: 0, line: 10, li: 1, word: 0 });
  });

  it('finds the next undecided word, wrapping around once, in either direction', () => {
    const r = run();
    const q = reviewQueue(r);
    const d = { '0:10:0': { action: 'accept' as const, text: 'his', at: '' } };
    expect(nextUndecided(q, d, 0)).toBe(2);
    expect(nextUndecided(q, d, 2)).toBe(0);
    expect(nextUndecided(q, d, 0, -1)).toBe(2);
    const all = Object.fromEntries(q.map((a) => [addrKey(a), { action: 'accept' as const, text: '', at: '' }]));
    expect(nextUndecided(q, all, 0)).toBe(-1);
  });

  it('offers the current text first, then the LLM, then each engine by weight, merging case', () => {
    const r = run();
    const [doorman, his] = reviewQueue(r);
    const w = { paddle: 1, crnn: 0.9, tesseract: 0.7 };
    expect(optionsFor(r, doorman, w)).toEqual([
      { text: 'doorman', sources: ['paddle'], current: true },
      { text: 'DOORMEN', sources: ['crnn'], current: false },
      { text: '', sources: ['tesseract'], current: false },
    ]);
    r.correction = { words: { '0': [['The', 'doormen', 'turned'], ['his', 'attention']] } } as never;
    r.final['0'][0][1] = 'doormen';
    expect(optionsFor(r, doorman, w).map((o) => [o.text, o.sources])).toEqual([
      ['doormen', ['llm', 'crnn']],
      ['doorman', ['paddle']],
      ['', ['tesseract']],
    ]);
    expect(optionsFor(r, his, w).map((o) => o.text)).toEqual(['his', 'bis']);
  });

  it('counts progress from the review summary and describes each decision', () => {
    const r = run();
    expect(progress(r)).toEqual({ flagged: 3, checked: 0, decided: 0, changed: 0 });
    const [doorman, his, to] = reviewQueue(r);
    r.review = {
      decisions: {
        [addrKey(doorman)]: { action: 'edit', text: '', at: '' },
        [addrKey(his)]: { action: 'accept', text: 'his', at: '' },
        [addrKey(to)]: { action: 'edit', text: 'to', at: '' },
      },
      summary: { decided: 3, changed: 2, flagged: 3, flagged_decided: 3 },
      updated_at: '',
    };
    expect(progress(r)).toMatchObject({ checked: 3, changed: 2 });
    expect([doorman, his, to].map((a) => describeDecision(r, a))).toEqual(['Removed', 'Confirmed', 'Changed to “to”']);
  });
});
