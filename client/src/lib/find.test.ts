import { describe, expect, it } from 'vitest';
import { findInRun, fold, matchKeys } from './find';
import { makeRun } from './testRun';

const SCENARIO = 'SC-010-02';

describe(`find in a run (${SCENARIO})`, () => {
  const run = makeRun([
    [
      [['The', 0.9], ['doorman', 0.9], ['turned', 0.9]],
      [['to', 0.9], ['the', 0.9], ['Statión’s', 0.9], ['bench', 0.9]],
    ],
    [[['the', 0.9], ['station', 0.9]]],
  ]);

  it('finds every match in reading order, across words, ignoring case, accents and quotes', () => {
    expect(findInRun(run, "station's")).toEqual([{ page: 0, line: 10, li: 1, word: 2, last: 2 }]);
    expect(findInRun(run, 'THE STATION').map((m) => [m.page, m.word, m.last])).toEqual([
      [0, 1, 2],
      [1, 0, 1],
    ]);
    expect(findInRun(run, 'the').map((m) => `${m.page}:${m.li}:${m.word}`)).toEqual(['0:0:0', '0:1:1', '1:0:0']);
    expect(findInRun(run, 'n t').map((m) => [m.word, m.last])).toEqual([[1, 2]]); // "doorman turned"
  });

  it('matches the final words (a removed word is skipped) and ignores 1-character queries', () => {
    const r = structuredClone(run);
    r.final['0'][0] = ['The', '', 'turned'];
    expect(findInRun(r, 'the turned')).toEqual([{ page: 0, line: 0, li: 0, word: 0, last: 2 }]);
    expect(findInRun(r, 't')).toEqual([]);
    expect(matchKeys(findInRun(r, 'the turned'), 0)).toEqual(new Set(['0:0:0', '0:0:1', '0:0:2']));
    expect(fold('Straße’').text).toBe("strasse'");
  });
});
